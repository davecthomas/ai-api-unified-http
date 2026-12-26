# tests/test_cost_rollup.py

"""
Cost rollups: request cost events become per-day counters in Redis, and
GET /v1/costs/summary reads them back by user, team, project, key, or model.
Redis is fakeredis, held on the app's state.
"""

import asyncio
import logging
from datetime import date
from decimal import Decimal
from typing import Any

import fakeredis
import pytest
from ai_api_unified.middleware.observability_runtime import get_observability_context
from fastapi import FastAPI
from fastapi.testclient import TestClient
from redis.asyncio.client import Pipeline
from redis.exceptions import ConnectionError as RedisConnectionError
from starlette.requests import Request

from ai_api_unified_http import auth
from ai_api_unified_http.app import create_app
from ai_api_unified_http.caller_context import CallerContextMiddleware
from ai_api_unified_http.cost_rollup import (
    CostRollupStore,
    CostRollupWriter,
    entry_from_fields,
    summarize,
)

TEST_API_KEY: str = "test-suite-key"
ADMIN_KEY: str = "admin-suite-key"


def _request_event(
    caller: str,
    team: str | None,
    usd: str,
    *,
    model: str = "claude:claude-sonnet-5-5",
    started: str = "2026-12-01T10:00:00+00:00",
    status: str = "ok",
    project: str | None = None,
    unpriced: int = 0,
) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "request_id": "r",
        "operation": "send_prompt",
        "status": status,
        "started_at_utc": started,
        "caller_id": caller,
        "served_by": model,
        "total_usd": usd,
        "unpriced_calls": unpriced,
        "calls": [{"input_tokens": 100, "output_tokens": 20}],
    }
    if team is not None:
        fields["tag_team"] = team
    if project is not None:
        fields["tag_project"] = project
    return fields


def _log(topic: logging.Logger, event: str, fields: dict[str, Any]) -> None:
    """Log as the library does: `"%s %s"` with (event name, payload)."""
    topic.info("%s %s", event, fields)


@pytest.fixture
def store() -> CostRollupStore:
    return CostRollupStore(fakeredis.FakeAsyncRedis(decode_responses=True), "test:")


async def _seed(store: CostRollupStore) -> None:
    topic = logging.getLogger("test.cost_rollup.seed")
    topic.setLevel(logging.INFO)
    writer = CostRollupWriter(store)
    topic.addHandler(writer.handler)
    try:
        _log(
            topic,
            "ai_api_request_cost",
            _request_event("tests:alice", "search", "1.50"),
        )
        _log(
            topic, "ai_api_request_cost", _request_event("tests:bob", "search", "0.25")
        )
        _log(
            topic,
            "ai_api_request_cost",
            _request_event(
                "tests:alice",
                "ads",
                "2",
                model="openai:gpt-6.1",
                status="error",
                project="launch",
                unpriced=1,
            ),
        )
        _log(topic, "ai_api_request_cost", _request_event("other:carol", None, "9"))
        # A call event is part of a request already counted.
        _log(topic, "ai_api_call_cost", {"caller_id": "tests:alice", "usd_cost": "100"})
        assert await writer.flush() == 4
    finally:
        topic.removeHandler(writer.handler)


class TestEntries:
    def test_dimensions_from_a_request_event(self) -> None:
        entry = entry_from_fields(
            {
                "event": "ai_api_request_cost",
                **_request_event("tests:alice", "search", "1.5"),
            }
        )
        assert entry is not None
        assert (entry.key, entry.user, entry.team, entry.project, entry.model) == (
            "tests",
            "alice",
            "search",
            "none",
            "claude:claude-sonnet-5-5",
        )
        assert entry.usd_pico == 1_500_000_000_000
        assert (entry.input_tokens, entry.output_tokens) == (100, 20)

    def test_team_falls_back_to_the_key_and_user_to_none(self) -> None:
        entry = entry_from_fields(
            {"event": "ai_api_request_cost", **_request_event("tests", None, "1")}
        )
        assert entry is not None and (entry.team, entry.user) == ("tests", "none")

    def test_day_is_utc(self) -> None:
        entry = entry_from_fields(
            {
                "event": "ai_api_request_cost",
                **_request_event(
                    "tests", None, "1", started="2026-12-02T01:00:00+02:00"
                ),
            }
        )
        assert entry is not None and entry.day == "2026-12-01"

    def test_an_estimated_request_is_flagged(self) -> None:
        # Library 4.17.0: a stream left early is priced from estimated tokens.
        entry = entry_from_fields(
            {
                "event": "ai_api_request_cost",
                **_request_event("tests", None, "1"),
                "estimated_calls": 1,
            }
        )
        assert entry is not None and entry.estimated

    def test_call_events_are_not_counted(self) -> None:
        assert entry_from_fields({"event": "ai_api_call_cost", "usd_cost": "1"}) is None


class TestStore:
    def test_rollup_by_team_user_and_model(self, store: CostRollupStore) -> None:
        asyncio.run(_seed(store))
        client = TestClient(
            create_app(), headers={"Authorization": f"Bearer {TEST_API_KEY}"}
        )
        client.app.state.cost_rollup_store = store

        def summary(**params: str) -> dict[str, Any]:
            response = client.get(
                "/v1/costs/summary",
                params={"from": "2026-12-01", "to": "2026-12-01", **params},
            )
            assert response.status_code == 200, response.text
            return response.json()

        by_team = summary(group_by="team")
        # The other key's spend is not visible to this key.
        assert by_team["total"]["usd"] == "3.75"
        assert by_team["total"]["requests"] == 3
        assert by_team["total"]["failed"] == 1
        assert by_team["total"]["unpriced_requests"] == 1
        assert [(g["key"], g["usd"]) for g in by_team["groups"]] == [
            ("ads", "2"),
            ("search", "1.75"),
        ]
        by_user = summary(group_by="user", team="search")
        assert [(g["key"], g["usd"]) for g in by_user["groups"]] == [
            ("alice", "1.5"),
            ("bob", "0.25"),
        ]
        by_model = summary(group_by="model", project="launch")
        assert [g["key"] for g in by_model["groups"]] == ["openai:gpt-6.1"]

    def test_keys_expire(self, store: CostRollupStore) -> None:
        asyncio.run(_seed(store))
        redis = store._redis
        keys = asyncio.run(redis.keys("test:cost:*"))
        assert keys
        assert all(asyncio.run(redis.ttl(key)) > 0 for key in keys)

    def test_a_redis_failure_drops_the_batch_and_never_raises(
        self, store: CostRollupStore, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def _fail(*_: Any) -> None:
            raise ConnectionError("redis down")

        writer = CostRollupWriter(store)
        writer.store.add = _fail  # type: ignore[method-assign]
        entry = entry_from_fields(
            {"event": "ai_api_request_cost", **_request_event("tests", None, "1")}
        )
        assert entry is not None
        writer.pending.put_nowait(entry)
        assert asyncio.run(writer.flush()) == 0
        assert "cost_rollup.dropped count=1" in caplog.text


class TestRoute:
    def test_admin_sees_every_key(
        self, store: CostRollupStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(auth.ADMIN_KEYS_ENV, f"ops:{ADMIN_KEY}")
        asyncio.run(_seed(store))
        client = TestClient(
            create_app(), headers={"Authorization": f"Bearer {ADMIN_KEY}"}
        )
        client.app.state.cost_rollup_store = store
        body = client.get(
            "/v1/costs/summary",
            params={"from": "2026-12-01", "to": "2026-12-01", "group_by": "key"},
        ).json()
        assert [(g["key"], g["usd"]) for g in body["groups"]] == [
            ("other", "9"),
            ("tests", "3.75"),
        ]

    def test_admin_key_does_not_open_other_routes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(auth.ADMIN_KEYS_ENV, f"ops:{ADMIN_KEY}")
        client = TestClient(
            create_app(), headers={"Authorization": f"Bearer {ADMIN_KEY}"}
        )
        assert client.post("/v1/tokens/count", json={}).status_code == 401

    def test_no_redis_is_503(self) -> None:
        client = TestClient(
            create_app(), headers={"Authorization": f"Bearer {TEST_API_KEY}"}
        )
        client.app.state.cost_rollup_store = None
        response = client.get(
            "/v1/costs/summary", params={"from": "2026-12-01", "to": "2026-12-01"}
        )
        assert response.status_code == 503
        assert response.json()["error"] == "cost_rollup_unavailable"

    @pytest.mark.parametrize(
        "params",
        [
            {"from": "2026-12-02", "to": "2026-12-01"},
            {"from": "2024-01-01", "to": "2026-12-01"},
        ],
    )
    def test_bad_ranges_are_400(
        self, store: CostRollupStore, params: dict[str, str]
    ) -> None:
        client = TestClient(
            create_app(), headers={"Authorization": f"Bearer {TEST_API_KEY}"}
        )
        client.app.state.cost_rollup_store = store
        assert client.get("/v1/costs/summary", params=params).status_code == 400


def test_team_and_project_headers_become_tags() -> None:
    app = FastAPI()
    app.add_middleware(CallerContextMiddleware)

    @app.get("/tags")
    async def tags(request: Request) -> dict[str, str]:
        return dict(get_observability_context().tags)

    response = TestClient(app).get(
        "/tags", headers={"X-Team-Id": "search", "X-Project-Id": "launch\n"}
    )
    assert response.json() == {"team": "search", "project": "launch"}


def test_writer_start_and_stop_flush_what_was_logged(store: CostRollupStore) -> None:
    topic = logging.getLogger("test.cost_rollup.lifecycle")
    topic.setLevel(logging.INFO)

    async def _run() -> list[dict[str, Any]]:
        writer = CostRollupWriter(store)
        writer.start(topic)
        _log(topic, "ai_api_request_cost", _request_event("tests:alice", "search", "1"))
        await writer.stop(topic)
        assert writer.handler not in topic.handlers
        from datetime import date

        return await store.rows(date(2026, 12, 1), date(2026, 12, 1))

    rows = asyncio.run(_run())
    assert [(row["user"], row["usd_pico"]) for row in rows] == [
        ("alice", 1_000_000_000_000)
    ]


def _batch_event(
    batch_id: str, usd: str = "3", outcome: str = "ok", caller: str = "tests:alice"
) -> dict[str, Any]:
    fields: dict[str, Any] = _request_event(caller, "search", usd)
    fields["event"] = "ai_api_request_cost"
    fields["operation"] = "get_batch_results"
    fields["calls"][0] |= {"batch_id": batch_id, "outcome": outcome}
    return fields


class TestBatchesAreCountedOnce:
    """The library writes a batch's full cost on every fetch of its results."""

    async def _count(self, store: CostRollupStore, *events: dict[str, Any]) -> int:
        return await store.add([entry_from_fields(event) for event in events])

    async def _spent(self, store: CostRollupStore) -> tuple[Decimal, int]:
        day = date(2026, 12, 1)
        total, _ = summarize(await store.rows(day, day), "team", key=None, filters={})
        return Decimal(total["usd"]), total["requests"]

    def test_a_second_fetch_adds_nothing(self, store: CostRollupStore) -> None:
        async def run() -> None:
            # Twice in one flush, then again in a later one.
            assert await self._count(store, _batch_event("b1"), _batch_event("b1")) == 1
            assert await self._count(store, _batch_event("b1")) == 0
            assert await self._count(store, _batch_event("b2")) == 1
            assert await self._spent(store) == (Decimal(6), 2)

        asyncio.run(run())

    def test_other_requests_in_the_flush_still_count(
        self, store: CostRollupStore
    ) -> None:
        async def run() -> None:
            await self._count(store, _batch_event("b1"))
            plain = {
                "event": "ai_api_request_cost",
                **_request_event("tests:bob", "search", "1"),
            }
            assert await self._count(store, _batch_event("b1"), plain, plain) == 2
            assert await self._spent(store) == (Decimal(5), 3)

        asyncio.run(run())

    def test_a_failed_fetch_does_not_stand_for_the_batch(
        self, store: CostRollupStore
    ) -> None:
        async def run() -> None:
            await self._count(store, _batch_event("b1", "0", outcome="error"))
            assert await self._count(store, _batch_event("b1")) == 1
            assert (await self._spent(store))[0] == Decimal(3)

        asyncio.run(run())

    @pytest.mark.parametrize("landed", [True, False], ids=["landed", "never sent"])
    def test_a_connection_lost_while_writing_counts_the_batch_once(
        self, store: CostRollupStore, monkeypatch: pytest.MonkeyPatch, landed: bool
    ) -> None:
        """The spend may be on the server though the reply never came."""
        cuts: list[str] = []

        def cutting(name: str) -> None:
            run = getattr(Pipeline, name)

            async def execute(pipe: Any, conn: Any, commands: Any, *args: Any) -> Any:
                spends = any("HINCRBY" in command[0] for command in commands)
                if not spends or cuts:
                    return await run(pipe, conn, commands, *args)
                cuts.append(name)
                if landed:
                    # The client stops watching when it reads the reply, so
                    # one that never read it is still watching.
                    watching: bool = pipe.watching
                    await run(pipe, conn, commands, *args)
                    pipe.watching = watching
                raise RedisConnectionError("connection lost")

            monkeypatch.setattr(Pipeline, name, execute)

        cutting("_execute_transaction")
        cutting("_execute_pipeline")

        async def run() -> None:
            await self._count(store, _batch_event("b1"))
            assert cuts
            await self._count(store, _batch_event("b1"))
            assert await self._spent(store) == (Decimal(3), 1)

        asyncio.run(run())

    def test_a_batch_redis_never_took_is_counted_by_the_next_fetch(
        self, store: CostRollupStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def run() -> None:
            with monkeypatch.context() as down:

                async def refuse(*args: Any, **kwargs: Any) -> Any:
                    raise RedisConnectionError("redis is down")

                down.setattr(Pipeline, "_execute_transaction", refuse)
                down.setattr(Pipeline, "immediate_execute_command", refuse)
                with pytest.raises(RedisConnectionError):
                    await self._count(store, _batch_event("b1"))
            assert await self._count(store, _batch_event("b1")) == 1
            assert await self._spent(store) == (Decimal(3), 1)

        asyncio.run(run())

    def test_two_instances_fetching_at_once_count_the_batch_once(
        self, store: CostRollupStore
    ) -> None:
        async def run() -> None:
            counted = await asyncio.gather(
                *(self._count(store, _batch_event("b1")) for _ in range(5))
            )
            assert sum(counted) == 1
            assert await self._spent(store) == (Decimal(3), 1)

        asyncio.run(run())

    def test_the_marker_outlives_the_providers_results(self) -> None:
        async def run() -> None:
            redis = fakeredis.FakeAsyncRedis(decode_responses=True)
            store = CostRollupStore(redis, "test:", retention_days=1)
            await self._count(store, _batch_event("claude:msgbatch_1"))
            [key] = [k async for k in redis.scan_iter("test:cost:batch:*")]
            # The key names no provider id.
            assert "msgbatch" not in key
            assert await redis.ttl(key) > 29 * 24 * 60 * 60

        asyncio.run(run())
