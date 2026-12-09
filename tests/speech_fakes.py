# tests/speech_fakes.py

"""
A speech-to-speech engine that makes no network call.

The client and session subclass the library's own bases, so the socket runs
against the real public API: config validation, event bookkeeping, and the
close-time cost report that becomes the session's cost event. Only the five
provider hooks are fake. They behave as the Nova engine is specified to:

- Input audio is answered with audio: each chunk comes back reversed, which
  is enough to prove the reply crossed the bridge.
- Closing ends the input side, reports a final usage event, ends the stream,
  and waits for the reader to take both before the cost is recorded. A
  gateway that stops reading at close loses the final usage, and the session
  then records less than it cost.

Events beyond the echo come from a `SpeechScript`, keyed to what the client
sends.
"""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any, ClassVar

from ai_api_unified.pricing.model_pricing import (
    AIModelPricing,
    AIPricingTier,
    AITokenRates,
    PricingUnit,
)
from ai_api_unified.speech_to_speech import (
    AIBaseSpeechToSpeech,
    AISpeechAudioOutputEvent,
    AISpeechSessionConfig,
    AISpeechToSpeechCapabilities,
    AISpeechToSpeechSession,
    AISpeechUsage,
    AISpeechUsageEvent,
    AISpeechVoice,
)

MODEL: str = "amazon.nova-2-5-sonic"
ENGINE: str = "nova-sonic"
FINAL_USAGE: AISpeechUsage = AISpeechUsage(
    input_speech_tokens=1000,
    input_text_tokens=100,
    output_speech_tokens=2000,
    output_text_tokens=50,
)
PRICING: AIModelPricing = AIModelPricing(
    unit=PricingUnit.TOKEN,
    effective_date=date(2026, 12, 1),
    source="test rates",
    token_rates=AITokenRates(input_per_1m=Decimal(4), output_per_1m=Decimal(16)),
    tiers=[
        AIPricingTier(
            label="text",
            token_rates=AITokenRates(input_per_1m=Decimal(1), output_per_1m=Decimal(4)),
        )
    ],
)
CAPABILITIES: AISpeechToSpeechCapabilities = AISpeechToSpeechCapabilities(
    model=MODEL,
    context_window_length=300_000,
    max_output_tokens=10_000,
    input_sample_rates=[8000, 16000, 24000],
    output_sample_rates=[8000, 16000, 24000],
    voices=[
        AISpeechVoice(voice_id="tiffany", locale="en-US", gender="female"),
        AISpeechVoice(voice_id="matthew", locale="en-US", gender="male"),
        AISpeechVoice(
            voice_id="kiara", locale="en-IN", gender="female", other_locales=["hi-IN"]
        ),
    ],
    default_voice_id="matthew",
    languages=["en-US"],
    supports_text_input=True,
    supports_tool_use=True,
    supports_async_tool_calls=True,
    supports_interruption=True,
    supports_transcripts=True,
    supports_turn_detection_sensitivity=True,
    supports_sampling_parameters=True,
    supports_history=True,
    max_session_seconds=480,
    max_concurrent_sessions=20,
    regions=["us-east-1"],
    pricing=PRICING,
)

# Ends the fake provider's stream.
_END: object = object()
# How long close waits for the reader to drain; short, so a gateway that
# stops reading fails its test quickly instead of hanging it.
_DRAIN_WAIT_SECONDS: float = 2.0


@dataclass
class SpeechScript:
    """Events the fake provider sends, and when.

    Each list holds library events, exceptions to raise from the stream, or
    `END` to end it.
    """

    on_open: list[Any] = field(default_factory=list)
    on_audio: list[Any] = field(default_factory=list)
    on_text: list[Any] = field(default_factory=list)
    on_tool_result: list[Any] = field(default_factory=list)


END: object = _END


@dataclass(frozen=True)
class ProviderLimit:
    """Ends the stream at a provider limit, as the Nova engine classifies one.

    `reason` is the library's SESSION_END_TIME_LIMIT or SESSION_END_IDLE.
    """

    reason: str


class FakeSpeechSession(AISpeechToSpeechSession):
    """One fake conversation; records what the provider was sent."""

    def __init__(
        self,
        *,
        client: "FakeSpeechClient",
        config: AISpeechSessionConfig,
        script: SpeechScript,
    ) -> None:
        super().__init__(client=client, config=config)
        self.script: SpeechScript = script
        self.outbox: asyncio.Queue[Any] = asyncio.Queue()
        self.audio_in: list[bytes] = []
        self.text_in: list[str] = []
        self.tool_results: list[tuple[str, str]] = []
        self.images_in: list[tuple[bytes, str]] = []
        self.turns_ended: int = 0
        # Set to stand in for the time since the user last spoke or typed.
        self.quiet_seconds: float | None = None
        self.provider_closed: bool = False
        self._stream_ended: asyncio.Event = asyncio.Event()
        for item in script.on_open:
            self.outbox.put_nowait(item)

    async def _send_audio_provider(self, pcm: bytes) -> None:
        self.audio_in.append(pcm)
        await self.outbox.put(
            AISpeechAudioOutputEvent(
                audio=bytes(reversed(pcm)),
                sample_rate_hertz=self.config.output_format.sample_rate_hertz,
            )
        )
        for item in self.script.on_audio:
            await self.outbox.put(item)

    async def _send_text_provider(self, text: str) -> None:
        self.text_in.append(text)
        for item in self.script.on_text:
            await self.outbox.put(item)

    async def _send_tool_result_provider(
        self, tool_call_id: str, str_content: str
    ) -> None:
        self.tool_results.append((tool_call_id, str_content))
        for item in self.script.on_tool_result:
            await self.outbox.put(item)

    # Library 4.6.0 calls these from send_image and end_user_turn; an older
    # library never does.
    async def _send_image_provider(self, image: bytes, mime_type: str) -> None:
        self.images_in.append((image, mime_type))

    async def _end_user_turn_provider(self) -> None:
        self.turns_ended += 1

    @property
    def seconds_since_user_activity(self) -> float:
        if self.quiet_seconds is not None:
            return self.quiet_seconds
        return super().seconds_since_user_activity

    def _events_provider(self) -> AsyncIterator[Any]:
        return self._stream()

    async def _stream(self) -> AsyncIterator[Any]:
        try:
            while True:
                item: Any = await self.outbox.get()
                if item is _END:
                    return
                if isinstance(item, ProviderLimit):
                    self._set_end_reason(item.reason)
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            self._stream_ended.set()

    async def _close_provider(self) -> None:
        self.provider_closed = True
        if self._stream_ended.is_set():
            return
        # As the provider does: the final usage, then the end of the stream,
        # then wait for the reader to take both.
        await self.outbox.put(AISpeechUsageEvent(usage=FINAL_USAGE))
        await self.outbox.put(_END)
        try:
            await asyncio.wait_for(self._stream_ended.wait(), _DRAIN_WAIT_SECONDS)
        except TimeoutError:
            pass


class FakeSpeechClient(AIBaseSpeechToSpeech):
    """A speech-to-speech client whose sessions are FakeSpeechSession."""

    PROVIDER_ENGINE_TOKEN: ClassVar[str] = ENGINE

    def __init__(
        self,
        *,
        capabilities: AISpeechToSpeechCapabilities = CAPABILITIES,
        script: SpeechScript | None = None,
    ) -> None:
        super().__init__(model=capabilities.model)
        self._capabilities: AISpeechToSpeechCapabilities = capabilities
        self.script: SpeechScript = script or SpeechScript()
        self.sessions: list[FakeSpeechSession] = []
        # Raised by open_session instead of opening, as the provider's
        # connection would: bad credentials at once, an outage after 30 s.
        self.open_error: Exception | None = None

    @property
    def capabilities(self) -> AISpeechToSpeechCapabilities:
        return self._capabilities

    def list_model_names(self) -> list[str]:
        return [MODEL]

    async def _open_session_provider(
        self, config: AISpeechSessionConfig
    ) -> AISpeechToSpeechSession:
        if self.open_error is not None:
            raise self.open_error
        session = FakeSpeechSession(client=self, config=config, script=self.script)
        self.sessions.append(session)
        return session
