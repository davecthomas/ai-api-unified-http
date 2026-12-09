# src/ai_api_unified_http/session_slots.py

"""
Concurrent speech-to-speech sessions per API key.

The rate limiter counts how often a key opens a session. It does not bound
how many stay open, and a speech-to-speech session stays open for minutes.
Amazon Nova Sonic allows 20 concurrent sessions per AWS account per region,
so one key could otherwise hold every session the account has.

With `HTTP_REDIS_URL` set, open sessions are counted in Redis, so every
instance shares one count per key. Each session holds a member of a sorted
set, scored by when it expires: the session's longest life plus a minute. An
instance that dies with sessions open leaves members that expire on their
own, so a crash never locks a key out for longer than that. Without Redis,
or when it cannot be reached, each worker counts its own sessions, as the
rate limiter does.
"""

import logging
import math
import os
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Any, Final

from redis.exceptions import RedisError, WatchError

from .run_grants import RunGrantStore, run_grant_store

# Open sessions allowed per API key. Zero turns the cap off.
MAX_SESSIONS_ENV: Final[str] = "HTTP_SPEECH_TO_SPEECH_MAX_SESSIONS"
DEFAULT_MAX_SESSIONS: Final[int] = 20

# How long past a session's longest life its slot outlives an instance that
# died without releasing it.
SLOT_GRACE_SECONDS: Final[int] = 60

logger: Final[logging.Logger] = logging.getLogger(__name__)


def max_sessions() -> int:
    """Return the configured sessions per key, or 0 when the cap is off."""
    raw: str = os.environ.get(MAX_SESSIONS_ENV, str(DEFAULT_MAX_SESSIONS)).strip()
    try:
        return max(int(raw), 0)
    except ValueError:
        logger.warning(
            "%s=%r is not an integer; falling back to %s",
            MAX_SESSIONS_ENV,
            raw,
            DEFAULT_MAX_SESSIONS,
        )
        return DEFAULT_MAX_SESSIONS


@dataclass(frozen=True)
class SessionSlot:
    """One open session's place in its key's count.

    Attributes:
        bucket: The key the session counts against.
        slot_id: Random id of this session's member.
        shared: True when the slot is held in Redis, False in this worker.
    """

    bucket: str
    slot_id: str
    shared: bool


class _LocalSlots:
    """Open sessions per key in this worker, each with its expiry."""

    def __init__(self) -> None:
        self._lock: threading.Lock = threading.Lock()
        self._held: dict[str, dict[str, float]] = {}

    def acquire(
        self, bucket: str, slot_id: str, limit: int, now: float, expires_at: float
    ) -> bool:
        with self._lock:
            held: dict[str, float] = self._held.setdefault(bucket, {})
            for expired in [slot for slot, until in held.items() if until <= now]:
                del held[expired]
            if len(held) >= limit:
                return False
            held[slot_id] = expires_at
            return True

    def release(self, bucket: str, slot_id: str) -> None:
        with self._lock:
            held: dict[str, float] | None = self._held.get(bucket)
            if held is None:
                return
            held.pop(slot_id, None)
            if not held:
                del self._held[bucket]

    def reset(self) -> None:
        with self._lock:
            self._held.clear()


_local: Final[_LocalSlots] = _LocalSlots()


def reset_local_slots() -> None:
    """Forget every slot this worker holds. For tests."""
    _local.reset()


def _key(store: RunGrantStore, bucket: str) -> str:
    return f"{store.prefix}s2s-sessions:{bucket}"


async def _acquire_shared(
    store: RunGrantStore,
    bucket: str,
    slot_id: str,
    limit: int,
    now: float,
    expires_at: float,
) -> bool:
    """Take a slot in Redis when fewer than `limit` live ones are held.

    Atomic (WATCH, then a transaction): two instances racing for a key's last
    slot cannot both take it. Expired members are counted out by score and
    removed in the same transaction.
    """
    key: str = _key(store, bucket)
    async with store.redis.pipeline(transaction=True) as pipe:
        while True:
            try:
                await pipe.watch(key)
                live: int = await pipe.zcount(key, f"({now}", "+inf")
                if live >= limit:
                    await pipe.unwatch()
                    return False
                latest: list[tuple[Any, float]] = await pipe.zrange(
                    key, -1, -1, withscores=True
                )
                until: float = max([expires_at, *(score for _, score in latest)])
                pipe.multi()
                pipe.zremrangebyscore(key, "-inf", now)
                pipe.zadd(key, {slot_id: expires_at})
                # The set lives as long as its longest-lived member.
                pipe.expire(key, max(math.ceil(until - now), 1))
                await pipe.execute()
                return True
            except WatchError:
                # Another session took or freed a slot; count again.
                continue


async def acquire_slot(
    app: Any, bucket: str, limit: int, hold_seconds: int
) -> SessionSlot | None:
    """Count a session against its key, unless the key is at its cap.

    Args:
        app: The application, whose state holds the Redis store.
        bucket: The key the session counts against.
        limit: Sessions the key may hold open at once.
        hold_seconds: The session's longest life.

    Returns:
        SessionSlot | None: The slot to release when the session ends, or
            None when the key already holds `limit` sessions.
    """
    slot_id: str = secrets.token_hex(8)
    now: float = time.time()
    expires_at: float = now + hold_seconds + SLOT_GRACE_SECONDS
    store: RunGrantStore | None = run_grant_store(app)
    if store is not None:
        try:
            if await _acquire_shared(store, bucket, slot_id, limit, now, expires_at):
                return SessionSlot(bucket=bucket, slot_id=slot_id, shared=True)
            return None
        except (RedisError, OSError, TimeoutError) as error:
            logger.warning(
                "speech-to-speech sessions: Redis unreachable (%s); counting in "
                "this worker only",
                type(error).__name__,
            )
    if _local.acquire(bucket, slot_id, limit, now, expires_at):
        return SessionSlot(bucket=bucket, slot_id=slot_id, shared=False)
    return None


async def release_slot(app: Any, slot: SessionSlot) -> None:
    """Free a session's slot. A slot Redis cannot free expires on its own."""
    if not slot.shared:
        _local.release(slot.bucket, slot.slot_id)
        return
    store: RunGrantStore | None = run_grant_store(app)
    if store is None:
        return
    try:
        await store.redis.zrem(_key(store, slot.bucket), slot.slot_id)
    except (RedisError, OSError, TimeoutError) as error:
        logger.warning(
            "speech-to-speech sessions: could not free a slot (%s); it expires "
            "on its own",
            type(error).__name__,
        )
