# src/ai_api_unified_http/speech_budget.py

"""
How much text one worker synthesizes at once.

Synthesis holds a whole clip in memory, several times over. On the OpenAI
Realtime models the audio arrives raw (24 kHz 16-bit mono, about 48 KB a
second), and the library joins its pieces, copies them, and wraps them into
a WAV file or hands them to ffmpeg. Measured through the speech route, one
request at MAX_SPEECH_CHARS adds about 240 MB at its peak, and the service
runs on a 512 MiB instance that takes many requests at once.

So a worker synthesizes at most SPEECH_CHAR_BUDGET characters at a time. A
request that would go over waits its turn, first come first served, rather
than risk the memory every in-flight request on the instance depends on. A
request at the limit runs alone; short ones run side by side.

The wait polls rather than using an asyncio primitive: a lock or condition
binds to the event loop it first waits on, and each test client request can
run on its own loop. One event loop runs the route, so the check and the
reservation between two awaits cannot race.
"""

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Final

from .schemas import MAX_SPEECH_CHARS

# The characters a worker synthesizes at once: one request at the limit.
SPEECH_CHAR_BUDGET: Final[int] = MAX_SPEECH_CHARS
# How often a waiting request checks again.
POLL_SECONDS: Final[float] = 0.1


class CharBudget:
    """Admits work weighted by its characters, up to a total at once."""

    def __init__(self, capacity: int) -> None:
        self.capacity: int = capacity
        self.in_use: int = 0
        self._waiting: deque[object] = deque()

    @asynccontextmanager
    async def hold(self, chars: int) -> AsyncIterator[None]:
        """Hold `chars` of the budget for the block, waiting until they fit.

        Waiters are served in arrival order, so a long text is not passed
        over by a run of short ones. A waiter that is cancelled, as when the
        caller disconnects, leaves the line and holds nothing.
        """
        weight: int = min(max(chars, 1), self.capacity)
        ticket: object = object()
        self._waiting.append(ticket)
        try:
            while (
                self._waiting[0] is not ticket or self.in_use + weight > self.capacity
            ):
                await asyncio.sleep(POLL_SECONDS)
            self.in_use += weight
        finally:
            self._waiting.remove(ticket)
        try:
            yield
        finally:
            self.in_use -= weight


# The worker's budget for /v1/speech.
SPEECH_BUDGET: Final[CharBudget] = CharBudget(SPEECH_CHAR_BUDGET)
