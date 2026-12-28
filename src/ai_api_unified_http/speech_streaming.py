# src/ai_api_unified_http/speech_streaming.py

"""
Speech sent to the caller as the engine makes it (library 4.31.0).

`/v1/speech` stores a finished clip, so a caller waits for all of it. The two
stream routes send the audio as server-sent events instead: one `start` with
the audio's format, an `audio` event for each piece, then `done` with the
request's record and cost, or `error`. The pieces joined in order are the
whole audio.

**The record.** The library writes a stream's record when the stream ends,
and hands it only to a collector that is still open then, in the stream's own
context. An async generator behind a response runs its steps in more than one
context, so the collector is opened inside the blocking iterator
(`recorded`), which the library reads from start to end in one context on one
worker thread. That is why the routes read the library's blocking stream
through its `aiter_in_thread`, which is all its `astream_` twins do.

**Memory.** The library's worker reads the provider as fast as it sends and
queues what the caller has not taken yet, so a caller who reads slowly can
leave a whole raw clip waiting here. That is one copy, where a stored clip
takes several, so a stream holds a share of the worker's speech budget
(speech_budget.py) from before its request until it ends.

**A caller who leaves.** Closing the stream ends the provider's request and
gives the budget back. The audio already made is still billed.
"""

import base64
import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import AbstractAsyncContextManager, aclosing, closing
from typing import Any, Final

from ai_api_unified import collect_request_cost_reports

from .request_record import (
    CollectedRecords,
    failed_request_fields,
    media_outcome_fields,
)
from .streaming import (
    EVENT_DONE,
    EVENT_ERROR,
    format_sse,
    stream_error_code,
    stream_error_detail,
)
from .turn_streaming import SSE_KEEPALIVE, log_closed_early, with_keepalive

EVENT_START: Final[str] = "start"
EVENT_AUDIO: Final[str] = "audio"

# A stored clip at the character limit peaks at about 245 MB and its raw audio
# is 64 MB (speech_budget.py). A stream holds that raw audio at most once, so
# it is charged a third of its characters, which leaves room to spare.
STREAM_BUDGET_DIVISOR: Final[int] = 3

logger: Final[logging.Logger] = logging.getLogger(__name__)


def stream_budget_chars(chars: int) -> int:
    """What a stream of `chars` characters holds of the speech budget."""
    return -(-chars // STREAM_BUDGET_DIVISOR)


def recorded(stream: Iterator[bytes], collected: CollectedRecords) -> Iterator[bytes]:
    """The stream's pieces, with its record in `collected` once it has ended.

    Args:
        stream: The library's blocking stream, not read yet.
        collected: Filled when the stream ends, fails or is closed.
    """
    # Closed before the collector is: the library writes the record then.
    with collect_request_cost_reports() as reports, closing(stream):
        collected.reports = reports
        yield from stream


async def in_its_turn(
    turn: AbstractAsyncContextManager[None], pieces: AsyncIterator[bytes]
) -> AsyncIterator[bytes]:
    """The pieces, read while the request holds its share of the budget.

    The first item is empty and comes once the turn has: the route takes it
    before it reads any audio, so a refused turn is raised there, and the
    time spent waiting for the turn is not counted as a silent stream. The
    provider's request is sent when the second item is read.
    """
    async with turn, aclosing(pieces):
        yield b""
        async for piece in pieces:
            yield piece


async def speech_events(
    pieces: AsyncIterator[bytes],
    *,
    start: dict[str, Any],
    engine: str,
    model: str | None,
    collected: CollectedRecords,
) -> AsyncIterator[str]:
    """Speech as server-sent events.

    The status line is already sent when the engine fails partway, so the
    failure travels as one `error` event, as on the other streams. The audio
    sent before it is real and incomplete.

    Args:
        pieces: The audio, in order.
        start: The `start` event: what speaks, and the audio's format.
        engine: The voice engine, repeated in the last event.
        model: The speech model, repeated in the last event.
        collected: Holds the request's record once `pieces` has ended.

    Yields:
        str: `start`, the `audio` events, then one `done` or `error`. A
            silent stretch sends an SSE keepalive comment.
    """
    chunks: int = 0
    size: int = 0
    # False until the audio is over: the caller left if it stays that way.
    finished: bool = False
    try:
        yield format_sse(EVENT_START, start)
        async with aclosing(with_keepalive(pieces)) as events:
            async for piece in events:
                if piece is None:
                    yield SSE_KEEPALIVE
                    continue
                chunks += 1
                size += len(piece)
                yield format_sse(
                    EVENT_AUDIO, {"audio": base64.b64encode(piece).decode("ascii")}
                )
        finished = True
        yield format_sse(
            EVENT_DONE,
            {
                "engine": engine,
                "model": model,
                "chunks": chunks,
                "size_bytes": size,
                **media_outcome_fields(collected),
            },
        )
    except Exception as error:  # noqa: BLE001 - the status line is already sent
        finished = True
        logger.warning(
            "streamed speech failed after %s chunks: %s", chunks, type(error).__name__
        )
        yield format_sse(
            EVENT_ERROR,
            {
                "error": stream_error_code(error),
                "detail": stream_error_detail(error, "The speech"),
                "engine": engine,
                "chunks_delivered": chunks,
                **failed_request_fields(error),
            },
        )
    finally:
        if not finished:
            log_closed_early("Streamed speech", engine, chunks)
