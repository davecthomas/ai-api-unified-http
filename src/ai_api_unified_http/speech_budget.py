# src/ai_api_unified_http/speech_budget.py

"""
How much text one worker synthesizes at once.

Synthesis holds a whole clip in memory, several times over. On the OpenAI
Realtime models the audio arrives raw (24 kHz 16-bit mono, about 48 KB a
second), and the library joins its pieces, copies them, and wraps them into
a WAV file or hands them to ffmpeg. Measured through the speech route, one
request at MAX_SPEECH_CHARS peaks at about 245 MB over the worker's baseline
for WAV. MP3 and Opus peak lower in the worker (about 190 MB), and ffmpeg
then adds its own process (about 20 MB) and two temporary files, the raw
clip and its encoding (about 85 MB), which Cloud Run keeps in memory
(speech_tmp.py removes them with the request). The service runs on a 512 MiB
instance that takes many requests at once.

So a worker synthesizes at most SPEECH_CHAR_BUDGET characters at a time.
The budget is the worker's own: the deployment runs one worker per 512 MiB
instance (WEB_CONCURRENCY=1), and an image run with more workers needs that
many times the memory. A
request that would go over waits its turn, first come first served, rather
than risk the memory every in-flight request on the instance depends on. A
request at the limit runs alone; short ones run side by side.

A wait is bounded. A request leaves the line when its caller disconnects,
and after MAX_WAIT_SECONDS it is answered 503 with Retry-After, so neither a
caller who gave up nor one stuck behind long texts is synthesized and billed
long after it stopped waiting.

The wait polls rather than using an asyncio primitive: a lock or condition
binds to the event loop it first waits on, and each test client request can
run on its own loop. One event loop runs the route, so the check and the
reservation between two awaits cannot race.
"""

import asyncio
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Final

from .schemas import MAX_SPEECH_CHARS

# The characters a worker synthesizes at once: one request at the limit.
SPEECH_CHAR_BUDGET: Final[int] = MAX_SPEECH_CHARS
# How often a waiting request checks again.
POLL_SECONDS: Final[float] = 0.1
# The longest a request waits for its turn before it is asked to come back.
# Cloud Run ends a request at 900 seconds; one that waited this long still has
# 300 for its own synthesis, about twice what a text at the limit takes.
MAX_WAIT_SECONDS: Final[float] = 600.0
# What a request that waited too long is told: try again after this long.
RETRY_AFTER_SECONDS: Final[int] = 60


class BudgetWaitTimeout(Exception):
    """A request waited MAX_WAIT_SECONDS and its turn has not come."""


class CallerLeft(Exception):
    """The caller disconnected while its request waited for its turn."""


class CharBudget:
    """Admits work weighted by its characters, up to a total at once."""

    def __init__(self, capacity: int) -> None:
        self.capacity: int = capacity
        self.in_use: int = 0
        self._waiting: deque[object] = deque()

    @asynccontextmanager
    async def hold(
        self,
        chars: int,
        *,
        left: Callable[[], Awaitable[bool]] | None = None,
        max_wait: float | None = None,
    ) -> AsyncIterator[None]:
        """Hold `chars` of the budget for the block, waiting until they fit.

        Waiters are served in arrival order, so a long text is not passed
        over by a run of short ones. A waiter that leaves the line, for any
        reason, holds nothing.

        Args:
            chars: The request's weight, in characters.
            left: Answers whether the caller has disconnected.
            max_wait: The most seconds to wait; None waits as long as it takes.

        Raises:
            BudgetWaitTimeout: The wait reached `max_wait`.
            CallerLeft: `left` answered True while the request waited.
        """
        weight: int = min(max(chars, 1), self.capacity)
        deadline: float | None = (
            time.monotonic() + max_wait if max_wait is not None else None
        )
        ticket: object = object()
        self._waiting.append(ticket)
        try:
            while (
                self._waiting[0] is not ticket or self.in_use + weight > self.capacity
            ):
                if deadline is not None and time.monotonic() >= deadline:
                    raise BudgetWaitTimeout()
                if left is not None and await left():
                    raise CallerLeft()
                await asyncio.sleep(POLL_SECONDS)
            self.in_use += weight
        finally:
            self._waiting.remove(ticket)
        try:
            yield
        finally:
            self.in_use -= weight


# The worker's budget for every speech route.
SPEECH_BUDGET: Final[CharBudget] = CharBudget(SPEECH_CHAR_BUDGET)
