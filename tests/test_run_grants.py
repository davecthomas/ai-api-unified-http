# tests/test_run_grants.py

"""
Run grants: a grant key opens one endpoint, on one model, up to a spend limit.

Redis is fakeredis, held on the app's state, so these tests need no server.
The completions client is a fake that charges a fixed price per turn, which
makes the spend arithmetic exact.
"""

import asyncio
from collections.abc import Iterator
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import fakeredis
import pytest
from ai_api_unified import AIFactory, AIFinishReason, AITokenUsage, AITurnResult
from ai_api_unified.middleware import get_observability_context
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_api_unified_http import run_grants
from ai_api_unified_http.app import create_app
from ai_api_unified_http.auth import API_KEYS_ENV, AUTH_DISABLED_ENV
from ai_api_unified_http.rate_limit import RATE_LIMIT_ENV, reset_counter
from ai_api_unified_http.run_grants import (
    RunGrantStore,
    picodollars_to_usd,
    usd_to_picodollars,
)

GRANTS: str = "/v1/run-grants"
TURN: str = "/v1/conversations/turn"
ISSUER_KEY: str = "run-service-key"
OTHER_KEY: str = "other-app-key"
TURN_COST: Decimal = Decimal("0.004")
USAGE = AITokenUsage(
    input_tokens=10, output_tokens=5, cached_input_tokens=0, total_tokens=15
)
TURN_BODY: dict[str, Any] = {
    "system_prompt": "You are terse.",
    "messages": [{"role": "user", "content": "hi"}],
}


@pytest.fixture(autouse=True)
def two_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(API_KEYS_ENV, f"runs:{ISSUER_KEY},other:{OTHER_KEY}")
    reset_counter()


@pytest.fixture
def store() -> RunGrantStore:
    return RunGrantStore(fakeredis.FakeAsyncRedis(decode_responses=True), "test:")


@pytest.fixture
def app(store: RunGrantStore) -> FastAPI:
    built: FastAPI = create_app()
    built.state.run_grant_store = store
    return built


@pytest.fixture
def seen() -> dict[str, Any]:
    """What the fake model call saw: its engine and model, and the cost context."""
    return {}


@pytest.fixture
def fake_client(seen: dict[str, Any]) -> MagicMock:
    client = MagicMock()
    client.model_name = "claude-haiku-4-5"
    client.capabilities.pricing.token_rates = object()
    client.capabilities.pricing.compute_token_cost.return_value = TURN_COST

    async def turn(*args: Any, **kwargs: Any) -> AITurnResult:
        context = get_observability_context()
        seen["caller_id"] = context.caller_id
        seen["session_id"] = context.session_id
        seen["workflow_id"] = context.workflow_id
        seen["tags"] = dict(context.tags or {})
        return AITurnResult(
            text="hello",
            tool_calls=[],
            finish_reason=AIFinishReason.COMPLETE,
            raw_content=[{"type": "text", "text": "hello"}],
            usage=USAGE,
        )

    client.asend_conversation = AsyncMock(side_effect=turn)
    client.extend_messages_with_turn.side_effect = lambda messages, turn: [
        *messages,
        {"role": "assistant", "content": turn.raw_content},
    ]
    return client


@pytest.fixture
def pooled(fake_client: MagicMock) -> Iterator[MagicMock]:
    with (
        patch(
            "ai_api_unified_http.routes_v1.get_completions_client",
            return_value=fake_client,
        ) as getter,
        patch(
            "ai_api_unified_http.routes_run_grants.get_completions_client",
            return_value=fake_client,
        ),
    ):
        yield getter


def _client(app: FastAPI, key: str) -> TestClient:
    return TestClient(app, headers={"Authorization": f"Bearer {key}"})


@pytest.fixture
def issuer(app: FastAPI) -> TestClient:
    return _client(app, ISSUER_KEY)


def _grant(issuer: TestClient, **overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "run_id": "run-task-a:run_harness",
        "engine": "claude",
        "spend_limit_usd": "0.50",
        **overrides,
    }
    response = issuer.post(GRANTS, json=body)
    assert response.status_code == 200, response.text
    return response.json()


class TestIssue:
    def test_issues_a_key_and_pins_the_resolved_model(
        self, issuer: TestClient, pooled: MagicMock
    ) -> None:
        grant = _grant(issuer)
        assert grant["grant_key"].startswith("rg_")
        assert grant["created"] is True
        assert grant["model"] == "claude-haiku-4-5"
        assert grant["spent_usd"] == "0"
        assert grant["spend_limit_usd"] == "0.50"

    def test_redis_keeps_only_a_hash_of_the_key(
        self, issuer: TestClient, store: RunGrantStore, pooled: MagicMock
    ) -> None:
        grant_key: str = _grant(issuer)["grant_key"]

        async def keys() -> list[str]:
            return [key async for key in store._redis.scan_iter("*")]

        dump: str = " ".join(asyncio.run(keys()))
        assert grant_key not in dump

    def test_the_same_terms_again_add_a_key_to_the_same_grant(
        self, app: FastAPI, issuer: TestClient, pooled: MagicMock
    ) -> None:
        first = _grant(issuer)
        second = _grant(issuer)
        assert second["created"] is False
        assert second["grant_key"] != first["grant_key"]
        for key in (first["grant_key"], second["grant_key"]):
            assert _client(app, key).post(TURN, json=TURN_BODY).status_code == 200

    def test_other_terms_for_a_live_run_are_refused(
        self, issuer: TestClient, pooled: MagicMock
    ) -> None:
        _grant(issuer)
        response = issuer.post(
            GRANTS,
            json={
                "run_id": "run-task-a:run_harness",
                "engine": "claude",
                "spend_limit_usd": "9.00",
            },
        )
        assert response.status_code == 409
        assert response.json()["error"] == "run_grant_conflict"

    def test_another_issuer_cannot_take_a_live_run(
        self, app: FastAPI, issuer: TestClient, pooled: MagicMock
    ) -> None:
        _grant(issuer)
        response = _client(app, OTHER_KEY).post(
            GRANTS,
            json={
                "run_id": "run-task-a:run_harness",
                "engine": "claude",
                "spend_limit_usd": "0.50",
            },
        )
        assert response.status_code == 409

    def test_an_unpriced_model_is_refused(
        self, issuer: TestClient, fake_client: MagicMock, pooled: MagicMock
    ) -> None:
        fake_client.capabilities.pricing = None
        response = issuer.post(
            GRANTS,
            json={"run_id": "r1", "engine": "claude", "spend_limit_usd": "1"},
        )
        assert response.status_code == 400
        assert "pricing" in response.json()["detail"]

    @pytest.mark.parametrize("limit", ["0", "-1", "1e3", "abc"])
    def test_a_bad_limit_is_refused(
        self, issuer: TestClient, pooled: MagicMock, limit: str
    ) -> None:
        response = issuer.post(
            GRANTS,
            json={"run_id": "r1", "engine": "claude", "spend_limit_usd": limit},
        )
        assert response.status_code in (400, 422)

    def test_without_redis_the_endpoints_answer_503(self, pooled: MagicMock) -> None:
        bare: FastAPI = create_app()
        response = _client(bare, ISSUER_KEY).post(
            GRANTS, json={"run_id": "r1", "engine": "claude", "spend_limit_usd": "1"}
        )
        assert response.status_code == 503
        assert "HTTP_REDIS_URL" in response.json()["detail"]

    def test_an_unreachable_redis_answers_503(self, pooled: MagicMock) -> None:
        server = fakeredis.FakeServer()
        server.connected = False
        bare: FastAPI = create_app()
        bare.state.run_grant_store = RunGrantStore(
            fakeredis.FakeAsyncRedis(server=server, decode_responses=True), "test:"
        )
        response = _client(bare, ISSUER_KEY).post(
            GRANTS, json={"run_id": "r1", "engine": "claude", "spend_limit_usd": "1"}
        )
        assert response.status_code == 503
        assert response.json()["error"] == "run_grant_store_unavailable"


class TestTurn:
    def test_the_grant_decides_the_engine_and_model(
        self, app: FastAPI, issuer: TestClient, pooled: MagicMock
    ) -> None:
        grant_key: str = _grant(issuer)["grant_key"]
        response = _client(app, grant_key).post(
            TURN, json={**TURN_BODY, "engine": "openai", "model": "gpt-4o"}
        )
        assert response.status_code == 200, response.text
        engine, model = pooled.call_args.args[:2]
        assert (engine, model) == ("claude", "claude-haiku-4-5")

    def test_a_body_without_an_engine_is_fine_with_a_grant_key(
        self, app: FastAPI, issuer: TestClient, pooled: MagicMock
    ) -> None:
        grant_key: str = _grant(issuer)["grant_key"]
        response = _client(app, grant_key).post(TURN, json=TURN_BODY)
        assert response.status_code == 200
        assert response.json()["run_grant"]["spent_usd"] == "0.004"

    def test_an_api_key_turn_still_needs_an_engine(
        self, issuer: TestClient, pooled: MagicMock
    ) -> None:
        response = issuer.post(TURN, json=TURN_BODY)
        assert response.status_code == 400
        assert response.json()["detail"].startswith("engine is required")
        assert (
            issuer.post(TURN, json={**TURN_BODY, "engine": "claude"}).json()[
                "run_grant"
            ]
            is None
        )

    def test_turns_stop_once_the_run_reaches_its_limit(
        self, app: FastAPI, issuer: TestClient, pooled: MagicMock
    ) -> None:
        grant_key: str = _grant(issuer, spend_limit_usd="0.006")["grant_key"]
        sandbox = _client(app, grant_key)
        totals = [
            sandbox.post(TURN, json=TURN_BODY).json()["run_grant"]["spent_usd"]
            for _ in range(2)
        ]
        # The second turn started below the limit, so it ran and crossed it.
        assert totals == ["0.004", "0.008"]
        refused = sandbox.post(TURN, json=TURN_BODY)
        assert refused.status_code == 402
        assert refused.json()["error"] == "run_grant_spend_limit"
        assert pooled.call_count == 2

    def test_a_cache_hit_adds_nothing(
        self,
        app: FastAPI,
        issuer: TestClient,
        fake_client: MagicMock,
        pooled: MagicMock,
    ) -> None:
        grant_key: str = _grant(issuer)["grant_key"]
        hit = AITurnResult(
            text="hello",
            tool_calls=[],
            finish_reason=AIFinishReason.COMPLETE,
            raw_content=[{"type": "text", "text": "hello"}],
            usage=USAGE,
        )
        object.__setattr__(hit, "cache_hit", True)
        fake_client.asend_conversation = AsyncMock(return_value=hit)
        response = _client(app, grant_key).post(TURN, json=TURN_BODY)
        assert response.json()["run_grant"]["spent_usd"] == "0"

    def test_the_grant_attributes_the_cost_not_the_headers(
        self, app: FastAPI, issuer: TestClient, pooled: MagicMock, seen: dict
    ) -> None:
        grant_key: str = _grant(
            issuer,
            caller_id="team-7",
            session_id="session-1",
            workflow_id="run-task-a",
            tags={"profile": "pi-sample"},
        )["grant_key"]
        _client(app, grant_key).post(
            TURN,
            json=TURN_BODY,
            headers={"X-Caller-Id": "forged", "X-Workflow-Id": "forged"},
        )
        assert seen["caller_id"] == "runs:team-7"
        assert seen["workflow_id"] == "run-task-a"
        assert seen["tags"] == {
            "profile": "pi-sample",
            "run_id": "run-task-a:run_harness",
            "session_id": "session-1",
            "workflow_id": "run-task-a",
        }


class TestGrantKeyLimits:
    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("post", "/v1/completions"),
            ("post", GRANTS),
            ("get", f"{GRANTS}/run-task-a:run_harness"),
            ("get", "/v1/models?engine=claude"),
        ],
    )
    def test_a_grant_key_opens_only_the_turn_endpoint(
        self,
        app: FastAPI,
        issuer: TestClient,
        pooled: MagicMock,
        method: str,
        path: str,
    ) -> None:
        grant_key: str = _grant(issuer)["grant_key"]
        response = getattr(_client(app, grant_key), method)(path)
        assert response.status_code == 403

    def test_a_grant_keys_turn_cannot_use_builtin_tools(
        self,
        app: FastAPI,
        issuer: TestClient,
        pooled: MagicMock,
        fake_client: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Web fetch reads any URL the conversation names, which would take a
        # sandboxed run past its sandbox, even on a deployment allowing it.
        grant_key: str = _grant(issuer)["grant_key"]
        response = _client(app, grant_key).post(
            TURN, json={**TURN_BODY, "builtin_tools": ["web_fetch"]}
        )
        assert response.status_code == 403
        assert "sandbox" in response.text
        fake_client.asend_conversation.assert_not_called()

    def test_an_unknown_grant_key_is_401(self, app: FastAPI) -> None:
        response = _client(app, "rg_not-a-real-key").post(TURN, json=TURN_BODY)
        assert response.status_code == 401

    def test_an_expired_grant_key_is_401(
        self,
        app: FastAPI,
        issuer: TestClient,
        pooled: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        grant_key: str = _grant(issuer, ttl_seconds=60)["grant_key"]
        later: float = run_grants.time.time() + 120
        monkeypatch.setattr(run_grants.time, "time", lambda: later)
        assert _client(app, grant_key).post(TURN, json=TURN_BODY).status_code == 401

    def test_a_grant_key_applies_with_authentication_off(
        self,
        app: FastAPI,
        issuer: TestClient,
        pooled: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        grant_key: str = _grant(issuer, spend_limit_usd="0.001")["grant_key"]
        monkeypatch.setenv(AUTH_DISABLED_ENV, "1")
        sandbox = _client(app, grant_key)
        assert sandbox.post(TURN, json=TURN_BODY).status_code == 200
        assert sandbox.post(TURN, json=TURN_BODY).status_code == 402

    def test_each_run_has_its_own_rate_limit(
        self,
        app: FastAPI,
        issuer: TestClient,
        pooled: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        keys = [_grant(issuer, run_id=f"run-{n}")["grant_key"] for n in range(2)]
        monkeypatch.setenv(RATE_LIMIT_ENV, "1")
        reset_counter()
        first, second = (_client(app, key) for key in keys)
        assert first.post(TURN, json=TURN_BODY).status_code == 200
        assert second.post(TURN, json=TURN_BODY).status_code == 200
        assert first.post(TURN, json=TURN_BODY).status_code == 429


class TestReadAndRevoke:
    def test_get_shows_the_spend(
        self, app: FastAPI, issuer: TestClient, pooled: MagicMock
    ) -> None:
        grant_key: str = _grant(issuer)["grant_key"]
        _client(app, grant_key).post(TURN, json=TURN_BODY)
        shown = issuer.get(f"{GRANTS}/run-task-a:run_harness").json()
        assert shown["spent_usd"] == "0.004"
        assert shown["grant_key"] is None

    def test_another_issuer_sees_404(
        self, app: FastAPI, issuer: TestClient, pooled: MagicMock
    ) -> None:
        _grant(issuer)
        other = _client(app, OTHER_KEY)
        assert other.get(f"{GRANTS}/run-task-a:run_harness").status_code == 404
        assert other.delete(f"{GRANTS}/run-task-a:run_harness").status_code == 404

    def test_revoke_ends_every_key_and_reports_the_spend(
        self, app: FastAPI, issuer: TestClient, pooled: MagicMock
    ) -> None:
        keys = [_grant(issuer)["grant_key"] for _ in range(2)]
        _client(app, keys[0]).post(TURN, json=TURN_BODY)
        revoked = issuer.delete(f"{GRANTS}/run-task-a:run_harness").json()
        assert revoked == {
            "run_id": "run-task-a:run_harness",
            "revoked": True,
            "spent_usd": "0.004",
        }
        for key in keys:
            assert _client(app, key).post(TURN, json=TURN_BODY).status_code == 401
        assert issuer.get(f"{GRANTS}/run-task-a:run_harness").status_code == 404

    def test_a_second_revoke_succeeds_with_revoked_false(
        self, issuer: TestClient, pooled: MagicMock
    ) -> None:
        _grant(issuer)
        issuer.delete(f"{GRANTS}/run-task-a:run_harness")
        again = issuer.delete(f"{GRANTS}/run-task-a:run_harness")
        assert again.status_code == 200
        assert again.json()["revoked"] is False

    def test_a_revoked_run_id_can_be_granted_again(
        self, issuer: TestClient, pooled: MagicMock
    ) -> None:
        _grant(issuer)
        issuer.delete(f"{GRANTS}/run-task-a:run_harness")
        again = _grant(issuer, spend_limit_usd="2")
        assert again["created"] is True
        assert again["spent_usd"] == "0"


class TestMoney:
    @pytest.mark.parametrize(
        ("usd", "text"),
        [("0.004", "0.004"), ("0.0000001", "0.0000001"), ("12.5", "12.5")],
    )
    def test_round_trips_exactly(self, usd: str, text: str) -> None:
        assert picodollars_to_usd(usd_to_picodollars(Decimal(usd))) == text

    def test_a_fraction_of_a_picodollar_rounds_up(self) -> None:
        assert usd_to_picodollars(Decimal("0.0000000000001")) == 1


CHAT: str = "/openai/v1/chat/completions"
CHAT_BODY: dict[str, Any] = {"messages": [{"role": "user", "content": "hi"}]}


class TestOpenAICompatibleGrantKey:
    """A grant key on the OpenAI-compatible chat route, as a harness sends it."""

    def test_no_model_runs_the_granted_model_and_records_spend(
        self, app: FastAPI, issuer: TestClient, pooled: MagicMock
    ) -> None:
        grant_key: str = _grant(issuer)["grant_key"]
        response = _client(app, grant_key).post(CHAT, json=CHAT_BODY)
        assert response.status_code == 200, response.text
        assert pooled.call_args.args[:2] == ("claude", "claude-haiku-4-5")
        # Not routed, even though the body named no model: the grant pins it.
        assert response.json()["model"] == "claude:claude-haiku-4-5"
        spent = issuer.get(f"{GRANTS}/run-task-a:run_harness").json()
        assert spent["spent_usd"] == "0.004"

    def test_the_granted_model_by_name_is_accepted(
        self, app: FastAPI, issuer: TestClient, pooled: MagicMock
    ) -> None:
        grant_key: str = _grant(issuer)["grant_key"]
        response = _client(app, grant_key).post(
            CHAT, json={**CHAT_BODY, "model": "claude:claude-haiku-4-5"}
        )
        assert response.status_code == 200, response.text

    @pytest.mark.parametrize("model", ["openai:gpt-4o", "auto", "claude"])
    def test_any_other_model_is_refused(
        self, app: FastAPI, issuer: TestClient, pooled: MagicMock, model: str
    ) -> None:
        grant_key: str = _grant(issuer)["grant_key"]
        response = _client(app, grant_key).post(
            CHAT, json={**CHAT_BODY, "model": model}
        )
        assert response.status_code == 400
        assert response.json()["error"]["param"] == "model"
        assert pooled.call_count == 0

    def test_the_spend_limit_stops_the_run_in_openai_shape(
        self, app: FastAPI, issuer: TestClient, pooled: MagicMock
    ) -> None:
        grant_key: str = _grant(issuer, spend_limit_usd="0.004")["grant_key"]
        sandbox = _client(app, grant_key)
        assert sandbox.post(CHAT, json=CHAT_BODY).status_code == 200
        refused = sandbox.post(CHAT, json=CHAT_BODY)
        assert refused.status_code == 402
        assert refused.json()["error"]["type"] == "insufficient_quota"
        assert pooled.call_count == 1

    def test_a_grant_key_cannot_reach_compatible_embeddings(
        self, app: FastAPI, issuer: TestClient, pooled: MagicMock
    ) -> None:
        grant_key: str = _grant(issuer)["grant_key"]
        response = _client(app, grant_key).post(
            "/openai/v1/embeddings", json={"model": "openai", "input": "x"}
        )
        assert response.status_code == 403

    def test_the_grant_attributes_the_cost_not_the_user_field(
        self, app: FastAPI, issuer: TestClient, pooled: MagicMock, seen: dict
    ) -> None:
        grant_key: str = _grant(issuer, caller_id="team-7")["grant_key"]
        _client(app, grant_key).post(
            CHAT,
            json={**CHAT_BODY, "user": "forged"},
            headers={"X-Caller-Id": "forged"},
        )
        assert seen["caller_id"] == "runs:team-7"


class TestSpendHoldsUnderFailureAndConcurrency:
    def test_a_billed_failure_counts_against_the_limit(
        self,
        app: FastAPI,
        issuer: TestClient,
        fake_client: MagicMock,
        pooled: MagicMock,
    ) -> None:
        from types import SimpleNamespace

        from ai_api_unified import AiProviderRequestError

        async def billed_then_failed(*args: Any, **kwargs: Any) -> Any:
            # The library meters the call, then raises with the report on
            # the exception, as for a Claude turn cut off mid tool call.
            error = AiProviderRequestError("tool call input is incomplete")
            error.cost = SimpleNamespace(total_usd=Decimal("0.003"))
            raise error

        fake_client.asend_conversation = AsyncMock(side_effect=billed_then_failed)
        grant = _grant(issuer, spend_limit_usd="0.005")
        sandbox = _client(app, grant["grant_key"])
        assert sandbox.post(TURN, json=TURN_BODY).status_code == 502
        assert sandbox.post(TURN, json=TURN_BODY).status_code == 502
        # $0.006 charged: the third turn is refused without a provider call.
        assert sandbox.post(TURN, json=TURN_BODY).status_code == 402
        assert fake_client.asend_conversation.await_count == 2
        spent = issuer.get(f"{GRANTS}/{grant['run_id']}").json()["spent_usd"]
        assert Decimal(spent) == Decimal("0.006")

    def test_a_run_takes_one_turn_at_a_time(
        self,
        app: FastAPI,
        issuer: TestClient,
        fake_client: MagicMock,
        pooled: MagicMock,
    ) -> None:
        import httpx

        answered = fake_client.asend_conversation.side_effect

        async def slow(*args: Any, **kwargs: Any) -> Any:
            await asyncio.sleep(0.2)
            return await answered(*args, **kwargs)

        fake_client.asend_conversation = AsyncMock(side_effect=slow)
        grant = _grant(issuer, spend_limit_usd=str(TURN_COST))

        async def burst() -> list[int]:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://t",
                headers={"Authorization": f"Bearer {grant['grant_key']}"},
            ) as client:
                responses = await asyncio.gather(
                    *[client.post(TURN, json=TURN_BODY) for _ in range(10)]
                )
            return [response.status_code for response in responses]

        codes: list[int] = asyncio.run(burst())
        assert codes.count(200) == 1
        assert codes.count(429) == 9
        spent = issuer.get(f"{GRANTS}/{grant['run_id']}").json()["spent_usd"]
        assert Decimal(spent) == TURN_COST
        # The slot is free again once the turn ends; the limit now refuses.
        sandbox = _client(app, grant["grant_key"])
        assert sandbox.post(TURN, json=TURN_BODY).status_code == 402


class TestTurnSlot:
    def test_a_long_turn_keeps_its_slot(
        self,
        app: FastAPI,
        issuer: TestClient,
        fake_client: MagicMock,
        pooled: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import httpx

        from ai_api_unified_http import auth

        # A 1.5 s turn outlives a 1 s slot unless the slot is renewed.
        monkeypatch.setattr(run_grants, "TURN_SLOT_SECONDS", 1)
        monkeypatch.setattr(auth, "TURN_RENEW_SECONDS", 0.3)
        answered = fake_client.asend_conversation.side_effect

        async def slow(*args: Any, **kwargs: Any) -> Any:
            await asyncio.sleep(1.5)
            return await answered(*args, **kwargs)

        fake_client.asend_conversation = AsyncMock(side_effect=slow)
        grant = _grant(issuer, spend_limit_usd=str(TURN_COST))

        async def overlapped() -> list[int]:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://t",
                headers={"Authorization": f"Bearer {grant['grant_key']}"},
            ) as client:

                async def late() -> Any:
                    await asyncio.sleep(1.1)
                    return await client.post(TURN, json=TURN_BODY)

                responses = await asyncio.gather(
                    client.post(TURN, json=TURN_BODY), late()
                )
            return [response.status_code for response in responses]

        assert asyncio.run(overlapped()) == [200, 429]

    def test_a_failed_release_frees_itself(
        self,
        app: FastAPI,
        issuer: TestClient,
        store: RunGrantStore,
        pooled: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import time

        monkeypatch.setattr(run_grants, "TURN_SLOT_SECONDS", 1)

        async def unreachable(*args: Any, **kwargs: Any) -> None:
            raise run_grants.RunGrantStoreUnavailableError("down")

        grant = _grant(issuer)
        sandbox = _client(app, grant["grant_key"])
        with patch.object(store, "end_turn", side_effect=unreachable):
            assert sandbox.post(TURN, json=TURN_BODY).status_code == 200
        assert sandbox.post(TURN, json=TURN_BODY).status_code == 429
        time.sleep(1.2)
        assert sandbox.post(TURN, json=TURN_BODY).status_code == 200

    def test_a_turn_never_frees_another_turns_slot(self, store: RunGrantStore) -> None:
        grant = run_grants.RunGrant(
            run_id="r",
            issuer="runs",
            engine="claude",
            model="m",
            spend_limit_usd=Decimal(1),
            expires_at=int(time_now()) + 600,
        )

        async def scenario() -> tuple[bool, bool]:
            first: str | None = await store.begin_turn(grant)
            assert first is not None
            # The first slot expired and another turn took it.
            await store.redis.delete(store._turn("r"))
            second: str | None = await store.begin_turn(grant)
            await store.end_turn(grant, first)
            renewed: bool = await store.renew_turn(grant, first)
            held: str | None = await store.redis.get(store._turn("r"))
            return held == second, renewed

        still_held, renewed = asyncio.run(scenario())
        assert still_held and renewed is False


def time_now() -> float:
    import time

    return time.time()


class TestBilledTotal:
    def test_a_turn_is_charged_the_requests_billed_total(
        self,
        app: FastAPI,
        issuer: TestClient,
        fake_client: MagicMock,
        pooled: MagicMock,
    ) -> None:
        from types import SimpleNamespace

        answered = fake_client.asend_conversation.side_effect

        async def with_discarded_attempt(*args: Any, **kwargs: Any) -> Any:
            turn = await answered(*args, **kwargs)
            # A billed attempt the library discarded plus the served one.
            object.__setattr__(
                turn, "cost", SimpleNamespace(total_usd=Decimal("0.010"))
            )
            return turn

        fake_client.asend_conversation = AsyncMock(side_effect=with_discarded_attempt)
        grant = _grant(issuer)
        sandbox = _client(app, grant["grant_key"])
        assert sandbox.post(TURN, json=TURN_BODY).status_code == 200
        spent = issuer.get(f"{GRANTS}/{grant['run_id']}").json()["spent_usd"]
        assert Decimal(spent) == Decimal("0.010")


class TestARealEngineFailureIsCharged:
    def test_a_cut_off_claude_tool_call_counts_against_the_limit(
        self,
        app: FastAPI,
        issuer: TestClient,
        pooled: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # No configured-model probe: it would call Anthropic.
        monkeypatch.setenv("AI_MODEL_CHECK", "off")

        # A real Claude engine with a mocked SDK: the provider bills the
        # turn, then the library refuses it as cut off mid tool call.
        def _block(**fields: Any) -> Any:
            block = MagicMock(spec=list(fields))
            for name, value in fields.items():
                setattr(block, name, value)
            return block

        response = MagicMock(
            content=[
                _block(type="text", text="Saving."),
                _block(type="tool_use", id="t1", name="save", input={"a": "p"}),
            ],
            stop_reason="max_tokens",
            usage=MagicMock(
                input_tokens=40000, output_tokens=12000, cache_read_input_tokens=None
            ),
        )
        engine: Any = AIFactory.get_ai_completions_client(
            completions_engine="claude",
            model_name="claude-sonnet-5-5",
            api_keys={"anthropic": "sk-test"},
            credential_id="t",
        )
        sdk = MagicMock()
        sdk.messages.create = AsyncMock(return_value=response)
        sdk.with_options.return_value = sdk
        engine._async_client = sdk
        pooled.return_value = engine
        grant = _grant(issuer, spend_limit_usd="0.20")
        sandbox = _client(app, grant["grant_key"])
        body: dict[str, Any] = {
            **TURN_BODY,
            "tools": [
                {
                    "name": "save",
                    "description": "d",
                    "input_schema": {
                        "type": "object",
                        "properties": {"a": {"type": "string"}},
                    },
                }
            ],
        }
        codes: list[int] = [sandbox.post(TURN, json=body).status_code for _ in range(3)]
        spent = Decimal(issuer.get(f"{GRANTS}/{grant['run_id']}").json()["spent_usd"])
        assert spent > 0
        # Charged turns reach the limit, and the run is then refused.
        assert codes[0] == 502 and 402 in codes


class TestClaude56:
    """The 5.6 models can be granted beside the 5.5 ones (library 4.22.0)."""

    @pytest.fixture(autouse=True)
    def no_model_probe(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The configured-model probe would call Anthropic.
        monkeypatch.setenv("AI_MODEL_CHECK", "off")

    @staticmethod
    def _engine(model: str) -> Any:
        """A real Claude engine, so its own prices and rules apply."""
        return AIFactory.get_ai_completions_client(
            completions_engine="claude",
            model_name=model,
            api_keys={"anthropic": "sk-test"},
            credential_id="t",
        )

    @pytest.mark.parametrize(
        "model",
        [
            "claude-opus-5-5",
            "claude-opus-5-6",
            "claude-sonnet-5-5",
            "claude-sonnet-5-6",
        ],
    )
    def test_each_model_is_listed_and_can_be_granted(
        self, issuer: TestClient, pooled: MagicMock, model: str
    ) -> None:
        engine: Any = self._engine(model)
        assert model in engine.list_model_names
        with patch(
            "ai_api_unified_http.routes_run_grants.get_completions_client",
            return_value=engine,
        ):
            assert _grant(issuer, model=model)["model"] == model

    def test_an_answer_that_missed_its_schema_is_a_charged_502(
        self, app: FastAPI, issuer: TestClient, pooled: MagicMock
    ) -> None:
        response = MagicMock(
            content=[MagicMock(spec=["type", "text"], type="text", text="half an ans")],
            stop_reason="schema_enforcement_failed",
            usage=MagicMock(
                input_tokens=40000, output_tokens=12000, cache_read_input_tokens=None
            ),
        )
        engine: Any = self._engine("claude-opus-5-6")
        sdk = MagicMock()
        sdk.messages.create = AsyncMock(return_value=response)
        sdk.with_options.return_value = sdk
        engine._async_client = sdk
        pooled.return_value = engine
        grant = _grant(issuer)

        answer = _client(app, grant["grant_key"]).post(TURN, json=TURN_BODY)

        assert answer.status_code == 502, answer.text
        assert answer.json()["fallback_reason"] == "invalid_output"
        assert "half an ans" not in answer.text
        spent = issuer.get(f"{GRANTS}/{grant['run_id']}").json()["spent_usd"]
        assert Decimal(spent) > 0
