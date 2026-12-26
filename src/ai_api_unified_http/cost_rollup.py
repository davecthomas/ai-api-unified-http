# src/ai_api_unified_http/cost_rollup.py

"""
Cost rollups by user, team, project, key, and model.

The JSONL cost sink is the full record, but it is per instance, in memory on
Cloud Run, and nothing reads it back. Rollups are the queryable summary: each
request's cost event is added to a per-day counter in Redis, and
`GET /v1/costs/summary` reads the counters back. Design:
docs/gateway-capability-spec.md, section 3.

Only `ai_api_request_cost` events are counted. A request event already sums
its calls, so counting `ai_api_call_cost` too would double the spend.

The request path never waits on Redis. A logging handler on the cost topic
puts each event on an in-process queue, and a background task writes batches
once a second. If Redis fails, the batch is dropped and the count is logged;
the JSONL record still has the spend.

Storage, per UTC day: one hash per distinct (key, team, project, user, model)
combination, holding money in picodollars and counts, plus a set naming the
day's combinations. A summary reads the days in range and aggregates. Every
key expires after the retention period.

A batch is counted once. The library learns a batch's cost when its results
are fetched, and writes the full cost on every fetch. The first fetch that
succeeds puts a marker for the batch in Redis, which every instance reads,
and a later one finds it and adds nothing.
"""

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import queue
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any, Final

from ai_api_unified.middleware.request_cost import FROZENSET_FREE_OPERATIONS
from redis.asyncio import Redis

from .run_grants import (
    DEFAULT_REDIS_PREFIX,
    REDIS_PREFIX_ENV,
    REDIS_URL_ENV,
    picodollars_to_usd,
    usd_to_picodollars,
)

REQUEST_COST_EVENT: Final[str] = "ai_api_request_cost"
RETENTION_DAYS_ENV: Final[str] = "HTTP_COST_ROLLUP_RETENTION_DAYS"
DEFAULT_RETENTION_DAYS: Final[int] = 400
MAX_RANGE_DAYS: Final[int] = 400
FLUSH_SECONDS: Final[float] = 1.0
NONE_VALUE: Final[str] = "none"
DIMENSIONS: Final[tuple[str, ...]] = ("key", "team", "project", "user", "model")
_COUNTER_FIELDS: Final[tuple[str, ...]] = (
    "usd_pico",
    "requests",
    "failed",
    "unpriced_requests",
    "estimated_requests",
    "input_tokens",
    "output_tokens",
)
# A batch's marker outlives the time its results can be fetched, however short
# the counters' retention: Anthropic keeps them 29 days.
_MIN_BATCH_MARKER_SECONDS: Final[int] = 35 * 24 * 60 * 60
_HANDLER_NAME: Final[str] = "ai_api_unified_http_cost_rollup"
_REDIS_TIMEOUT_SECONDS: Final[float] = 2.0

logger: Final[logging.Logger] = logging.getLogger(__name__)


@dataclass(frozen=True)
class RollupEntry:
    """One request's contribution to a day's counters."""

    day: str
    key: str
    team: str
    project: str
    user: str
    model: str
    usd_pico: int
    failed: bool
    unpriced: bool
    input_tokens: int
    output_tokens: int
    estimated: bool = False
    # The batch whose results the request fetched, else None.
    batch_id: str | None = None

    def combination(self) -> str:
        """The dimension values, as the member stored in the day's set."""
        return json.dumps(
            [self.key, self.team, self.project, self.user, self.model],
            separators=(",", ":"),
        )


def _day_of(fields: dict[str, Any]) -> str:
    """The UTC day a request started, from its event."""
    for name in ("started_at_utc", "event_time_utc"):
        value: Any = fields.get(name)
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value).astimezone(UTC).date().isoformat()
            except ValueError:
                continue
    return datetime.now(UTC).date().isoformat()


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def entry_from_fields(fields: dict[str, Any]) -> RollupEntry | None:
    """Build a rollup entry from a cost event's fields.

    Args:
        fields: The event's fields, as the JSONL sink reads them.

    Returns:
        RollupEntry | None: The entry, or None for any other event.
    """
    if fields.get("event") != REQUEST_COST_EVENT:
        return None
    caller: str = str(fields.get("caller_id") or "unauthenticated")
    key, _, user = caller.partition(":")
    try:
        usd: Decimal = Decimal(str(fields.get("total_usd") or "0"))
    except InvalidOperation:
        usd = Decimal(0)
    calls: Any = fields.get("calls")
    input_tokens: int = 0
    output_tokens: int = 0
    batch_id: str | None = None
    # A token count is a request, and free. Its tokens were measured, not used.
    if fields.get("operation") in FROZENSET_FREE_OPERATIONS:
        calls = []
    for call in calls if isinstance(calls, list) else []:
        if isinstance(call, dict):
            input_tokens += _int(call.get("input_tokens"))
            output_tokens += _int(call.get("output_tokens"))
            # A fetch that failed says nothing of the batch's cost, so it
            # must not stand for the one that will.
            if call.get("batch_id") and call.get("outcome") == "ok":
                batch_id = str(call["batch_id"])
    return RollupEntry(
        day=_day_of(fields),
        key=key or "unauthenticated",
        team=str(fields.get("tag_team") or key or NONE_VALUE),
        project=str(fields.get("tag_project") or NONE_VALUE),
        user=user or NONE_VALUE,
        model=str(fields.get("served_by") or "unknown"),
        usd_pico=usd_to_picodollars(usd),
        failed=fields.get("status") not in (None, "ok"),
        unpriced=_int(fields.get("unpriced_calls")) > 0,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        estimated=_int(fields.get("estimated_calls")) > 0,
        batch_id=batch_id,
    )


class CostRollupStore:
    """Per-day cost counters in Redis."""

    def __init__(
        self,
        redis: Redis,
        prefix: str = DEFAULT_REDIS_PREFIX,
        retention_days: int = DEFAULT_RETENTION_DAYS,
    ) -> None:
        self._redis: Redis = redis
        self._prefix: str = prefix
        self._retention_seconds: int = retention_days * 24 * 60 * 60

    def _set_key(self, day: str) -> str:
        return f"{self._prefix}cost:{day}:combinations"

    def _hash_key(self, day: str, combination: str) -> str:
        digest: str = hashlib.sha256(combination.encode()).hexdigest()[:32]
        return f"{self._prefix}cost:{day}:{digest}"

    def _batch_key(self, batch_id: str) -> str:
        digest: str = hashlib.sha256(batch_id.encode()).hexdigest()[:32]
        return f"{self._prefix}cost:batch:{digest}"

    async def _uncounted(
        self, entries: list[RollupEntry]
    ) -> tuple[list[RollupEntry], list[str]]:
        """Drop the entries of batches already counted, and mark the rest.

        Returns:
            The entries to count, and the markers this call set.
        """
        fetches: list[RollupEntry] = [
            entry for entry in entries if entry.batch_id is not None
        ]
        if not fetches:
            return entries, []
        keys: list[str] = [self._batch_key(str(entry.batch_id)) for entry in fetches]
        expiry: int = max(self._retention_seconds, _MIN_BATCH_MARKER_SECONDS)
        async with self._redis.pipeline(transaction=False) as pipe:
            for key in keys:
                pipe.set(key, "1", nx=True, ex=expiry)
            marked: list[Any] = await pipe.execute()
        first: set[int] = {
            id(entry) for entry, was_set in zip(fetches, marked, strict=True) if was_set
        }
        return (
            [
                entry
                for entry in entries
                if entry.batch_id is None or id(entry) in first
            ],
            [key for key, was_set in zip(keys, marked, strict=True) if was_set],
        )

    async def add(self, entries: Iterable[RollupEntry]) -> int:
        """Add entries to their days' counters, each batch once.

        Returns:
            int: How many entries were counted.
        """
        counted, markers = await self._uncounted(list(entries))
        try:
            await self._count(counted)
        except Exception:
            # Left in place, a marker would hide the batch's cost from the
            # next fetch too.
            if markers:
                with contextlib.suppress(Exception):
                    await self._redis.delete(*markers)
            raise
        return len(counted)

    async def _count(self, entries: list[RollupEntry]) -> None:
        """Add entries to their days' counters in one pipeline."""
        if not entries:
            return
        async with self._redis.pipeline(transaction=False) as pipe:
            for entry in entries:
                combination: str = entry.combination()
                hash_key: str = self._hash_key(entry.day, combination)
                set_key: str = self._set_key(entry.day)
                pipe.sadd(set_key, combination)
                pipe.hincrby(hash_key, "usd_pico", entry.usd_pico)
                pipe.hincrby(hash_key, "requests", 1)
                pipe.hincrby(hash_key, "failed", int(entry.failed))
                pipe.hincrby(hash_key, "unpriced_requests", int(entry.unpriced))
                pipe.hincrby(hash_key, "estimated_requests", int(entry.estimated))
                pipe.hincrby(hash_key, "input_tokens", entry.input_tokens)
                pipe.hincrby(hash_key, "output_tokens", entry.output_tokens)
                pipe.expire(hash_key, self._retention_seconds)
                pipe.expire(set_key, self._retention_seconds)
            await pipe.execute()

    async def rows(self, start: date, end: date) -> list[dict[str, Any]]:
        """Every combination's counters for each day in the range."""
        rows: list[dict[str, Any]] = []
        day: date = start
        while day <= end:
            day_text: str = day.isoformat()
            members: set[Any] = await self._redis.smembers(self._set_key(day_text))
            combinations: list[str] = sorted(str(member) for member in members)
            if combinations:
                async with self._redis.pipeline(transaction=False) as pipe:
                    for combination in combinations:
                        pipe.hgetall(self._hash_key(day_text, combination))
                    counters: list[dict[str, Any]] = await pipe.execute()
                for combination, counter in zip(combinations, counters, strict=True):
                    values: list[Any] = json.loads(combination)
                    row: dict[str, Any] = dict(zip(DIMENSIONS, values, strict=True))
                    for field in _COUNTER_FIELDS:
                        row[field] = int(counter.get(field, 0) or 0)
                    rows.append(row)
            day += timedelta(days=1)
        return rows


def summarize(
    rows: list[dict[str, Any]],
    group_by: str,
    *,
    key: str | None,
    filters: dict[str, str | None],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Aggregate rows into a total and groups, after visibility and filters.

    Args:
        rows: Counters per day and combination.
        group_by: The dimension to group on.
        key: The API key label a non-admin caller may see, or None for all.
        filters: Dimension values every counted row must match.

    Returns:
        The total and the groups, largest spend first.
    """
    total: dict[str, int] = dict.fromkeys(_COUNTER_FIELDS, 0)
    groups: dict[str, dict[str, int]] = {}
    for row in rows:
        if key is not None and row["key"] != key:
            continue
        if any(
            value is not None and row[name] != value for name, value in filters.items()
        ):
            continue
        group: dict[str, int] = groups.setdefault(
            row[group_by], dict.fromkeys(_COUNTER_FIELDS, 0)
        )
        for field in _COUNTER_FIELDS:
            group[field] += row[field]
            total[field] += row[field]

    def _render(counter: dict[str, int]) -> dict[str, Any]:
        rendered: dict[str, Any] = {
            field: counter[field] for field in _COUNTER_FIELDS if field != "usd_pico"
        }
        rendered["usd"] = picodollars_to_usd(counter["usd_pico"])
        return rendered

    ordered: list[tuple[str, dict[str, int]]] = sorted(
        groups.items(), key=lambda item: (-item[1]["usd_pico"], item[0])
    )
    return _render(total), [
        {"key": name, **_render(counter)} for name, counter in ordered
    ]


# --- Capture -----------------------------------------------------------------


class CostRollupHandler(logging.Handler):
    """Queue each request cost event for the background writer.

    Never blocks and never raises into the request that logged the event.
    """

    def __init__(self, pending: "queue.SimpleQueue[RollupEntry]") -> None:
        super().__init__()
        self.name = _HANDLER_NAME
        self._pending: queue.SimpleQueue[RollupEntry] = pending

    def emit(self, record: logging.LogRecord) -> None:
        from .cost import _structured_fields

        try:
            entry: RollupEntry | None = entry_from_fields(_structured_fields(record))
            if entry is not None:
                self._pending.put_nowait(entry)
        except Exception:  # noqa: BLE001 - logging must never raise into callers
            self.handleError(record)


class CostRollupWriter:
    """Owns the queue, the handler, and the task that drains them."""

    def __init__(self, store: CostRollupStore) -> None:
        self.store: CostRollupStore = store
        self.pending: queue.SimpleQueue[RollupEntry] = queue.SimpleQueue()
        self.handler: CostRollupHandler = CostRollupHandler(self.pending)
        self._task: asyncio.Task[None] | None = None

    def _drain(self) -> list[RollupEntry]:
        entries: list[RollupEntry] = []
        while True:
            try:
                entries.append(self.pending.get_nowait())
            except queue.Empty:
                return entries

    async def flush(self) -> int:
        """Write everything queued; drop and log the batch if Redis fails.

        Returns:
            int: How many entries were counted. A second fetch of a batch's
                results is not.
        """
        entries: list[RollupEntry] = self._drain()
        if not entries:
            return 0
        try:
            return await self.store.add(entries)
        except Exception as error:  # noqa: BLE001 - spend stays in the JSONL record
            logger.error(
                "ai_api_unified_http.cost_rollup.dropped count=%s error_type=%s",
                len(entries),
                type(error).__name__,
            )
            return 0

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(FLUSH_SECONDS)
            await self.flush()

    def start(self, topic_logger: logging.Logger) -> None:
        """Attach the handler and start the writer task."""
        if not any(h.name == _HANDLER_NAME for h in topic_logger.handlers):
            topic_logger.addHandler(self.handler)
        self._task = asyncio.get_running_loop().create_task(self._run())

    async def stop(self, topic_logger: logging.Logger) -> None:
        """Stop the task, detach the handler, and write what is left."""
        if self._task is not None:
            self._task.cancel()
        topic_logger.removeHandler(self.handler)
        await self.flush()


def retention_days() -> int:
    """Retention from the environment, falling back on a bad value."""
    raw: str = os.environ.get(RETENTION_DAYS_ENV, "").strip()
    try:
        value: int = int(raw) if raw else DEFAULT_RETENTION_DAYS
    except ValueError:
        logger.warning(
            "%s is not a number; using %s", RETENTION_DAYS_ENV, DEFAULT_RETENTION_DAYS
        )
        return DEFAULT_RETENTION_DAYS
    return max(value, 1)


def store_from_env() -> CostRollupStore | None:
    """A store for HTTP_REDIS_URL, or None when Redis is not configured."""
    url: str = os.environ.get(REDIS_URL_ENV, "").strip()
    if not url:
        return None
    redis: Redis = Redis.from_url(
        url,
        decode_responses=True,
        socket_timeout=_REDIS_TIMEOUT_SECONDS,
        socket_connect_timeout=_REDIS_TIMEOUT_SECONDS,
    )
    return CostRollupStore(
        redis, os.environ.get(REDIS_PREFIX_ENV, DEFAULT_REDIS_PREFIX), retention_days()
    )


_UNSET: Final[object] = object()


def cost_rollup_store(app: Any) -> CostRollupStore | None:
    """The app's store, built from the environment on first use."""
    store: Any = getattr(app.state, "cost_rollup_store", _UNSET)
    if store is _UNSET:
        store = store_from_env()
        app.state.cost_rollup_store = store
    return store
