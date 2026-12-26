# src/ai_api_unified_http/streaming.py

"""
Server-sent events bridge for the library's synchronous stream.

`send_prompt_streaming` returns a sync `Iterator[str]`, so each `next()` call
blocks. Iterating it directly inside an async route would block the event loop
for the whole generation, stalling every other request on the worker.
`iterate_in_one_context` moves each step onto a worker thread instead, which
costs one thread per active stream for the stream's lifetime. Concurrency is
therefore capped at threadpool size times worker count until the library grows
an async streaming surface.

Every step runs in one copied context, not a fresh copy per step as
Starlette's `iterate_in_threadpool` does. The library's router sets a context
variable when a stream starts and resets it when the stream ends, and a reset
in a different context than the set raises, so a routed stream failed at its
last chunk under per-step copies.

Errors are the awkward part of streaming. Once the first byte is written the
status line is already sent, so a mid-stream failure cannot become a 502 the
way a buffered call would. It is delivered as a terminal `error` event instead,
and clients must treat that as a failed call even though the response began
with a 200.
"""

import asyncio
import contextvars
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any, Final, TypeVar

from ai_api_unified import (
    AiGuardrailBlockedError,
    AiProviderRefusalError,
    AiProviderRequestError,
    AiProviderTurnPausedError,
    AIRequestCostReport,
    request_cost_scope,
)
from ai_api_unified.ai_provider_exceptions import AiProviderError
from starlette.concurrency import run_in_threadpool

from .errors import credential_failure_detail, guardrail_block_detail, scrub_secrets
from .fallback import ServedRoute, report_outcome_fields
from .request_record import failed_request_fields

logger: Final[logging.Logger] = logging.getLogger(__name__)

_T = TypeVar("_T")
_EXHAUSTED: Final[object] = object()


async def iterate_in_one_context(iterator: Iterator[_T]) -> AsyncIterator[_T]:
    """Iterate a blocking iterator on worker threads, every step in one context.

    The context is copied when iteration starts, so it carries whatever the
    caller set before then, such as a request cost scope. Closing early, as
    a client disconnect does, closes the iterator in the same context, so a
    generator's cleanup can reset what it set.
    """
    context: contextvars.Context = contextvars.copy_context()

    def step() -> Any:
        try:
            return context.run(next, iterator)
        except StopIteration:
            return _EXHAUSTED

    finished: bool = False
    try:
        while True:
            item: Any = await run_in_threadpool(step)
            if item is _EXHAUSTED:
                finished = True
                return
            yield item
    finally:
        close: Any = getattr(iterator, "close", None)
        if not finished and close is not None:
            await run_in_threadpool(context.run, close)


# SSE event names. `chunk` carries generated text, `done` closes a healthy
# stream, and `error` closes a failed one.
EVENT_CHUNK: Final[str] = "chunk"
EVENT_DONE: Final[str] = "done"
EVENT_ERROR: Final[str] = "error"
# A piece of the model's reasoning on a streamed turn that asked for it.
EVENT_THINKING: Final[str] = "thinking"

SSE_MEDIA_TYPE: Final[str] = "text/event-stream"

# Proxies that buffer responses defeat streaming, and nginx in particular
# needs to be told explicitly.
SSE_HEADERS: Final[dict[str, str]] = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def format_sse(event: str, data: dict[str, Any]) -> str:
    """Render one server-sent event.

    Args:
        event: Event name the client dispatches on.
        data: JSON-serializable payload.

    Returns:
        str: The wire-format event, terminated by the blank line SSE requires.
    """
    payload: str = json.dumps(data, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"


def stream_error_code(error: BaseException) -> str:
    """The code a stream's `error` event carries for a failure after text.

    A refusal or a paused built-in tool run keeps the code its buffered
    call's error body has; anything else is `stream_failed`.
    """
    if isinstance(error, AiProviderRefusalError):
        return "provider_refused"
    if isinstance(error, AiProviderTurnPausedError):
        return "turn_paused"
    return "stream_failed"


def stream_error_detail(error: BaseException, what: str) -> str:
    """The detail of a stream's `error` event.

    A provider failure says what it is, as its buffered error body does. From
    library 4.16.0 every engine streams a turn as the model writes it, so one
    (a stream cut short, a tool call stopped partway) can follow text on any
    of them. Three never carry their message: a guardrail block is described
    from its fields alone, as everywhere; a refused key or exhausted account
    can quote part of the key; and any other failure is the service's own, so
    it names only its type.
    """
    if isinstance(error, AiGuardrailBlockedError):
        return guardrail_block_detail(error)
    if isinstance(error, AiProviderRequestError):
        credential: str | None = credential_failure_detail(error)
        if credential is not None:
            return credential
    if isinstance(error, AiProviderError):
        return scrub_secrets(str(error))
    return f"{what} failed: {type(error).__name__}."


async def sse_from_sync_iterator(
    chunks: Iterator[str],
    engine: str,
    model: str | None,
    route: Callable[[AIRequestCostReport | None], ServedRoute] | None = None,
) -> AsyncIterator[str]:
    """Bridge the library's blocking text iterator onto an SSE byte stream.

    The whole stream runs inside one of the library's request cost scopes.
    A fallback chain joins it, so every provider call made for the stream
    lands on it as a line item, and the report that closes it names the call
    whose answer was returned. That is how the terminal event learns which
    model served when the chain started past a resting primary, which no
    log record announces. The scope travels to the worker thread with the
    one context `iterate_in_one_context` runs every step in.

    Args:
        chunks: The library's synchronous chunk iterator.
        engine: Engine token, echoed in the terminal event for attribution.
        model: Model name, echoed in the terminal event.
        route: Reports which model served the stream, given the request cost
            report once the stream has ended. A fallback chain decides that
            at the first chunk, so the terminal event is the first point it
            is known for certain.

    Yields:
        str: SSE frames — zero or more `chunk` events, then exactly one
            terminal `done` or `error` event.
    """
    chunk_count: int = 0
    report: AIRequestCostReport | None = None
    try:
        with request_cost_scope("send_prompt_streaming") as scope:
            async for chunk in iterate_in_one_context(chunks):
                if not chunk:
                    # Providers emit empty keep-alive chunks; forwarding them
                    # would show as spurious empty updates in a browser client.
                    continue
                chunk_count += 1
                yield format_sse(EVENT_CHUNK, {"text": chunk})
        report = scope.report
    except AiGuardrailBlockedError as blocked:
        # Behind a fallback chain the input check runs at the first chunk,
        # after the 200 went out, so the block travels in-band. It carries
        # the same fields as the 422 a plain engine's block returns, and the
        # detail is built from them, never from text the check read.
        logger.info(
            "guardrail blocked a stream: check=%s direction=%s",
            blocked.check,
            blocked.direction,
        )
        yield format_sse(
            EVENT_ERROR,
            {
                "error": "guardrail_blocked",
                "detail": guardrail_block_detail(blocked),
                "guardrail_check": blocked.check,
                "guardrail_direction": blocked.direction,
                "guardrail_source": blocked.source,
                "guardrail_tool_call_ids": list(blocked.tool_call_ids),
                "engine": engine,
                "chunks_delivered": chunk_count,
                **failed_request_fields(blocked),
            },
        )
        return
    except Exception as error:  # noqa: BLE001 - the status line is already sent
        # A buffered call would map this to a 502. Here the 200 is committed,
        # so the failure has to travel in-band as the stream's last event.
        logger.warning(
            "stream failed after %s chunks: %s: %s",
            chunk_count,
            type(error).__name__,
            error,
        )
        yield format_sse(
            EVENT_ERROR,
            {
                "error": stream_error_code(error),
                "detail": stream_error_detail(error, "The completion"),
                "engine": engine,
                "chunks_delivered": chunk_count,
                **failed_request_fields(error),
            },
        )
        return

    served: ServedRoute = route(report) if route else ServedRoute(engine, model)
    yield format_sse(
        EVENT_DONE,
        {
            "engine": served.engine,
            "model": served.model,
            "served_by_fallback": served.served_by_fallback,
            "chunks": chunk_count,
            # The tier and cost are known only once the stream has ended.
            **report_outcome_fields(report),
        },
    )


# --- Job progress ------------------------------------------------------------

EVENT_PROGRESS: Final[str] = "progress"

# Gap between reads of a job record while streaming its progress.
PROGRESS_POLL_SECONDS: Final[float] = 1.0

# Ceiling on how long one progress stream is held open. Each stream holds a
# connection for its lifetime, and Cloud Run counts connections against an
# instance's concurrency, so a job that stopped updating would otherwise
# occupy a slot indefinitely. A caller following a longer job polls
# GET /v1/videos/{id} and reconnects.
PROGRESS_MAX_SECONDS: Final[float] = 600.0


async def sse_job_progress(caller: str, job_id: str) -> AsyncIterator[str]:
    """Emit a job's progress as it changes, then a terminal event.

    Only changes are sent. A job sitting at the same percent for a minute
    produces one event, not sixty, so a client re-renders when there is
    something to re-render.

    Args:
        caller: API key label the job belongs to.
        job_id: The job to follow.

    Yields:
        str: Server-sent event frames.
    """
    # Imported here because artifacts imports nothing from this module and the
    # reverse import at module scope would be circular.
    from .artifacts import ArtifactNotFoundError, job_is_finished, read_job

    started: float = time.monotonic()
    last: tuple[str, float] | None = None

    while True:
        try:
            record = await run_in_threadpool(read_job, caller, job_id)
        except ArtifactNotFoundError:
            yield _frame(EVENT_ERROR, {"error": "job_not_found"})
            return

        current: tuple[str, float] = (record.status, record.percent)
        if current != last:
            yield _frame(
                EVENT_PROGRESS,
                {
                    "job_id": record.job_id,
                    "status": record.status,
                    "percent": record.percent,
                    "estimated": record.estimated,
                },
            )
            last = current

        if job_is_finished(record):
            if record.status == "failed":
                yield _frame(
                    EVENT_ERROR,
                    {"error": scrub_secrets(record.error or "generation failed")},
                )
            else:
                yield _frame(
                    EVENT_DONE,
                    {"job_id": record.job_id, "artifact_ids": record.artifact_ids},
                )
            return

        if time.monotonic() - started > PROGRESS_MAX_SECONDS:
            yield _frame(EVENT_ERROR, {"error": "progress stream timed out"})
            return

        await asyncio.sleep(PROGRESS_POLL_SECONDS)


def _frame(event: str, payload: dict[str, Any]) -> str:
    """Format one server-sent event."""
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"
