# tests/test_session_slots.py

"""
The per-key cap on open speech-to-speech sessions, in this worker and in
Redis (fakeredis). The socket's use of it is in test_speech_to_speech.py.
"""

import asyncio
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import fakeredis
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from ai_api_unified_http import session_slots
from ai_api_unified_http.run_grants import RunGrantStore
from ai_api_unified_http.session_slots import (
    SLOT_GRACE_SECONDS,
    SessionSlot,
    acquire_slot,
    max_sessions,
    release_slot,
)


@pytest.fixture(autouse=True)
def clean() -> Iterator[None]:
    session_slots.reset_local_slots()
    yield
    session_slots.reset_local_slots()


def _app(store: RunGrantStore | None = None) -> Any:
    return SimpleNamespace(state=SimpleNamespace(run_grant_store=store))


def _store() -> RunGrantStore:
    return RunGrantStore(fakeredis.FakeAsyncRedis(decode_responses=True), "t:")


async def _fill(app: Any, bucket: str, count: int, limit: int) -> list[SessionSlot]:
    slots: list[SessionSlot] = []
    for _ in range(count):
        slot: SessionSlot | None = await acquire_slot(app, bucket, limit, 60)
        assert slot is not None
        slots.append(slot)
    return slots


@pytest.mark.parametrize("shared", [False, True])
def test_a_key_holds_at_most_its_limit_and_a_release_frees_one(shared: bool) -> None:
    app: Any = _app(_store() if shared else None)

    async def run() -> None:
        slots = await _fill(app, "key-a", 2, limit=2)
        assert all(slot.shared is shared for slot in slots)
        assert await acquire_slot(app, "key-a", 2, 60) is None
        # Another key has its own count.
        assert await acquire_slot(app, "key-b", 2, 60) is not None
        await release_slot(app, slots[0])
        assert await acquire_slot(app, "key-a", 2, 60) is not None

    asyncio.run(run())


@pytest.mark.parametrize("shared", [False, True])
def test_a_slot_nobody_released_expires_after_the_session_could_have_ended(
    shared: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    app: Any = _app(_store() if shared else None)
    now: list[float] = [1_000_000.0]
    monkeypatch.setattr(session_slots.time, "time", lambda: now[0])

    async def run() -> None:
        await _fill(app, "key-a", 1, limit=1)
        now[0] += 60 + SLOT_GRACE_SECONDS - 1
        assert await acquire_slot(app, "key-a", 1, 60) is None
        now[0] += 2
        assert await acquire_slot(app, "key-a", 1, 60) is not None

    asyncio.run(run())


def test_instances_sharing_redis_share_one_count() -> None:
    store: RunGrantStore = _store()
    first, second = _app(store), _app(store)

    async def run() -> None:
        await _fill(first, "key-a", 1, limit=1)
        assert await acquire_slot(second, "key-a", 1, 60) is None

    asyncio.run(run())


def test_the_redis_set_outlives_its_longest_slot() -> None:
    store: RunGrantStore = _store()
    app: Any = _app(store)

    async def run() -> int:
        await acquire_slot(app, "key-a", 5, 600)
        await acquire_slot(app, "key-a", 5, 60)
        return int(await store.redis.ttl("t:s2s-sessions:key-a"))

    assert asyncio.run(run()) > 600


def test_an_unreachable_redis_counts_in_this_worker(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    store: RunGrantStore = _store()

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise RedisConnectionError("down")

    monkeypatch.setattr(store.redis, "pipeline", refuse)
    app: Any = _app(store)

    async def run() -> None:
        [slot] = await _fill(app, "key-a", 1, limit=1)
        assert slot.shared is False
        assert await acquire_slot(app, "key-a", 1, 60) is None
        await release_slot(app, slot)
        assert await acquire_slot(app, "key-a", 1, 60) is not None

    asyncio.run(run())
    assert "counting in this worker only" in caplog.text


@pytest.mark.parametrize(
    ("raw", "expected"), [(None, 20), ("3", 3), ("0", 0), ("-2", 0), ("many", 20)]
)
def test_the_setting(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: int
) -> None:
    if raw is None:
        monkeypatch.delenv(session_slots.MAX_SESSIONS_ENV, raising=False)
    else:
        monkeypatch.setenv(session_slots.MAX_SESSIONS_ENV, raw)
    assert max_sessions() == expected
