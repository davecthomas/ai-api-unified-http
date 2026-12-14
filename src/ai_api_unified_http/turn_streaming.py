# src/ai_api_unified_http/turn_streaming.py

"""
Streamed conversation turns (library 4.0.0's asend_conversation_streaming).

Three things a streamed turn needs that a buffered one does not:

- **Keepalives.** From library 4.16.0 every engine streams as the model
  writes, but a model can still go quiet (thinking, a tool running). A long
  silence would leave the connection idle, and a proxy with an idle timeout
  would drop it. `with_keepalive`
  yields a marker every HEARTBEAT_SECONDS while it waits, which the routes
  send as an SSE comment.
- **Closing on disconnect.** When the client goes away, Starlette cancels the
  response. The pending read is cancelled with it, which closes the library's
  stream, and the library shuts the provider's connection down (4.0.0), so a
  stalled provider is not left holding a socket and a worker thread.
  OpenAI and Bedrock report a turn's tokens only at its end. From library
  4.17.0 a turn closed before then is metered from estimated tokens and
  marked `estimated`; `log_closed_early` names its caller as well.
- **What cannot stream.** The library runs no output guardrail checks on a
  stream, so a deployment that checks output answers stream requests on the
  buffered path, checked, and sends the result as one piece. A run grant's
  spend is recorded per turn, so grant-key requests do the same.
"""

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from typing import Any, Final

from ai_api_unified.middleware.guardrails import get_guardrails_settings
from ai_api_unified.middleware.middleware_config import (
    DIRECTION_INPUT_OUTPUT,
    DIRECTION_OUTPUT_ONLY,
)
from ai_api_unified.middleware.observability_runtime import get_observability_context

# Longest silence on a streamed turn before a keepalive goes out. Below the
# common 30 to 60 second proxy idle timeouts.
HEARTBEAT_SECONDS: Final[float] = 15.0
# An SSE comment: clients ignore it, proxies see traffic.
SSE_KEEPALIVE: Final[str] = ": keepalive\n\n"

logger: Final[logging.Logger] = logging.getLogger(__name__)


def log_closed_early(what: str, engine: str | None, chunks: int) -> None:
    """Record a stream the client closed before its final event.

    OpenAI and Bedrock report a stream's tokens only at its end. From library
    4.17.0 such a call is metered from tokens estimated from the text sent
    and received, and its cost event says `estimated: true`. This line names
    the caller so an estimate can be traced to who caused it.
    """
    caller: Any = getattr(get_observability_context(), "caller_id", None)
    logger.warning(
        "%s stopped before its final event, most likely closed by the client: "
        "caller=%s engine=%s chunks=%s; on OpenAI and Bedrock its cost is "
        "estimated",
        what,
        caller,
        engine,
        chunks,
    )


# How long a route waits for a stream's first event before it commits to a
# 200: an error before any output (a refused request, a blocked input) then
# gets the same 4xx the buffered call would. A first piece usually arrives
# well within it; a model that is slow to start streams once it passes, and
# an error after that travels in-band.
PEEK_SECONDS: Final[float] = 10.0

_OUTPUT_DIRECTIONS: Final[frozenset[str]] = frozenset(
    {DIRECTION_INPUT_OUTPUT, DIRECTION_OUTPUT_ONLY}
)


def output_checks_configured() -> bool:
    """True when an enabled guardrail check reads model output.

    A stream skips output checks, so such a deployment serves stream
    requests on the buffered path instead.
    """
    settings: Any = get_guardrails_settings()
    if settings is None:
        return False
    checks: list[Any] = [
        settings.prompt_injection,
        settings.harmful_content,
        *settings.custom,
    ]
    return any(
        getattr(check, "enabled", True)
        and getattr(check, "direction", None) in _OUTPUT_DIRECTIONS
        for check in checks
    )


async def peek_first_event(
    events: AsyncIterator[Any], seconds: float = PEEK_SECONDS
) -> AsyncIterator[Any]:
    """The stream, after waiting up to `seconds` for its first event.

    Call it in the route, before returning the StreamingResponse: an
    exception the stream raises before its first event is raised here, so
    the route maps it as the buffered call would. The returned stream
    yields every event, the first included; if the first had not arrived in
    time, its read continues inside the returned stream.

    Raises:
        Whatever the stream raised before its first event.
    """
    iterator: AsyncIterator[Any] = events.__aiter__()
    task: asyncio.Future[Any] = asyncio.ensure_future(iterator.__anext__())
    try:
        done, _ = await asyncio.wait({task}, timeout=seconds)
    except BaseException:
        # The client went away while the route waited.
        task.cancel()
        raise
    if done:
        try:
            first: Any = task.result()
        except StopAsyncIteration:
            return _no_events()
        return _resumed(iterator, first=first)
    return _resumed(iterator, pending=task)


async def _no_events() -> AsyncIterator[Any]:
    """An empty stream."""
    return
    yield


async def _resumed(
    iterator: AsyncIterator[Any],
    *,
    first: Any = None,
    pending: asyncio.Future[Any] | None = None,
) -> AsyncIterator[Any]:
    """The stream with its first event (or its pending first read) restored."""
    try:
        if pending is not None:
            try:
                first = await pending
            except StopAsyncIteration:
                return
        yield first
        async for event in iterator:
            yield event
    finally:
        if pending is not None and not pending.done():
            pending.cancel()
        aclose: Any = getattr(iterator, "aclose", None)
        if aclose is not None:
            with contextlib.suppress(Exception):
                await aclose()


async def with_keepalive(
    events: AsyncIterator[Any], heartbeat_seconds: float = HEARTBEAT_SECONDS
) -> AsyncIterator[Any | None]:
    """The stream's events, with None whenever it is silent for a heartbeat.

    The pending read runs as its own task, so a heartbeat does not cancel it.
    When the consumer stops (a client disconnect cancels it), the pending
    read is cancelled, which runs the library stream's own cleanup: the
    provider connection is shut down and its worker thread released.

    Yields:
        Each event in order, or None after each silent heartbeat.
    """
    iterator: AsyncIterator[Any] = events.__aiter__()
    pending: asyncio.Future[Any] | None = None
    try:
        while True:
            if pending is None:
                pending = asyncio.ensure_future(iterator.__anext__())
            done, _ = await asyncio.wait({pending}, timeout=heartbeat_seconds)
            if not done:
                yield None
                continue
            task: asyncio.Future[Any] = pending
            pending = None
            try:
                event: Any = task.result()
            except StopAsyncIteration:
                return
            yield event
    finally:
        if pending is not None and not pending.done():
            pending.cancel()
            with contextlib.suppress(BaseException):
                await pending
        aclose: Any = getattr(iterator, "aclose", None)
        if aclose is not None:
            with contextlib.suppress(Exception):
                await aclose()
