# tests/test_speech_streaming.py

"""
Speech sent as it is made, and dialogues of several speakers.

The library's own Google voice engine runs here, with only Google's SDK
client replaced. Its refusals, its record of each request and what it does
when a stream is closed early are therefore the real ones, which a mock voice
client would only repeat back.
"""

import asyncio
import base64
import io
import json
import threading
import time
import wave
from collections.abc import AsyncIterator, Callable, Iterator
from decimal import Decimal
from functools import partial
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import MagicMock, patch

import pytest
from ai_api_unified import AiProviderRequestError
from ai_api_unified.pricing import get_model_pricing
from ai_api_unified.voice.ai_voice_google import AIVoiceGoogle
from fastapi.testclient import TestClient
from google.genai import types as genai_types

from ai_api_unified_http import artifacts, clients, rate_limit, routes_v1
from ai_api_unified_http.app import create_app
from ai_api_unified_http.auth import API_KEYS_ENV
from ai_api_unified_http.profiles import PROFILE_PATHS
from ai_api_unified_http.request_record import REQUEST_ID_HEADER
from ai_api_unified_http.schemas import MAX_SPEECH_CHARS
from ai_api_unified_http.speech_budget import SPEECH_BUDGET
from ai_api_unified_http.speech_streaming import stream_budget_chars
from ai_api_unified_http.turn_streaming import peek_first_event

KEY: str = "speech-stream-key"
MODEL: str = "gemini-3.8-flash-tts"
ONE_VOICE_MODEL: str = "gemini-2.5-flash-tts"
PCM_TYPE: str = "audio/L16;codec=pcm;rate=24000"
PIECES: list[bytes] = [b"\x01\x00" * 40, b"\x02\x00" * 30, b"\x03\x00" * 20]

SPEECH: str = "/v1/speech/stream"
DIALOGUE: str = "/v1/speech/dialogue"
DIALOGUE_STREAM: str = "/v1/speech/dialogue/stream"
TURNS: list[dict[str, str]] = [
    {"speaker": "Ann", "text": "Is it ready?", "style": "eager"},
    {"speaker": "Ben", "text": "Almost."},
    {"speaker": "Ann", "text": "Good."},
]
VOICES: dict[str, str] = {"Ann": "Kore", "Ben": "Puck"}


def _response(
    audio: bytes, mime_type: str = PCM_TYPE, finish: str | None = None
) -> SimpleNamespace:
    """One Gemini response carrying a piece of audio."""
    data = SimpleNamespace(data=audio, mime_type=mime_type)
    content = SimpleNamespace(parts=[SimpleNamespace(inline_data=data)])
    candidate = SimpleNamespace(content=content, finish_reason=finish)
    return SimpleNamespace(candidates=[candidate])


class FakeGemini:
    """Google's SDK client: answers with PIECES, and keeps what it was sent."""

    def __init__(self) -> None:
        self.models: FakeGemini = self
        self.pieces: list[bytes] = PIECES
        # Sent in place of the pieces when a test sets it.
        self.responses: list[Any] | None = None
        self.requests: list[dict[str, Any]] = []
        self.closed: int = 0
        # Called before each piece with its index; raises to fail there.
        self.before: Callable[[int], None] = lambda index: None

    def generate_content(self, **request: Any) -> SimpleNamespace:
        self.requests.append(request)
        self.before(0)
        if self.responses is not None:
            return self.responses[0]
        return _response(b"".join(self.pieces))

    def generate_content_stream(self, **request: Any) -> Iterator[SimpleNamespace]:
        self.requests.append(request)
        return self._stream()

    def _stream(self) -> Iterator[SimpleNamespace]:
        # Google's last response says why it finished, as its own do.
        last: int = len(self.pieces) - 1
        spoken: list[SimpleNamespace] = [
            _response(piece, finish="STOP" if index == last else None)
            for index, piece in enumerate(self.pieces)
        ]
        try:
            for index, response in enumerate(self.responses or spoken):
                self.before(index)
                yield response
        finally:
            self.closed += 1


@pytest.fixture
def gemini() -> FakeGemini:
    return FakeGemini()


@pytest.fixture
def client(
    gemini: FakeGemini, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> Iterator[TestClient]:
    monkeypatch.setenv(artifacts.ARTIFACT_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(API_KEYS_ENV, f"voice:{KEY}")
    monkeypatch.setattr(AIVoiceGoogle, "_create_tts_client", lambda self: MagicMock())
    built: dict[str, AIVoiceGoogle] = {}

    def voice_client(model: str | None, **_: Any) -> AIVoiceGoogle:
        name: str = model or MODEL
        if name not in built:
            built[name] = AIVoiceGoogle(engine="google", model_name=name)
            built[name]._genai_tts_client = gemini
        return built[name]

    rate_limit.reset_counter()
    clients.reset_pools()
    with patch.object(routes_v1, "get_voice_client", side_effect=voice_client):
        yield TestClient(create_app(), headers={"Authorization": f"Bearer {KEY}"})
    assert SPEECH_BUDGET.in_use == 0, "a request kept its share of the budget"
    rate_limit.reset_counter()
    clients.reset_pools()


def _events(body: str) -> list[tuple[str, dict[str, Any]]]:
    """The events in a body, as (name, data)."""
    found: list[tuple[str, dict[str, Any]]] = []
    for frame in body.split("\n\n"):
        if frame.strip() and not frame.startswith(":"):
            name, data = frame.split("\n", 1)
            found.append(
                (name.removeprefix("event: "), json.loads(data.removeprefix("data: ")))
            )
    return found


def _audio(events: list[tuple[str, dict[str, Any]]]) -> list[bytes]:
    return [base64.b64decode(data["audio"]) for name, data in events if name == "audio"]


def _dialogue(**changes: Any) -> dict[str, Any]:
    return {"turns": TURNS, "speaker_voices": VOICES, **changes}


class TestStreamedSpeech:
    def test_the_audio_arrives_in_pieces_and_then_its_record(
        self, client: TestClient
    ) -> None:
        response = client.post(
            SPEECH,
            json={"text": "hello", "voice_id": "Kore"},
            headers={REQUEST_ID_HEADER: "say-1"},
        )
        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers[REQUEST_ID_HEADER] == "say-1"

        events = _events(response.text)
        assert [name for name, _ in events] == ["start", *["audio"] * 3, "done"]
        assert _audio(events) == PIECES
        start = events[0][1]
        assert (start["engine"], start["model"]) == ("google", MODEL)
        assert start["voice_id"] == "Kore"
        assert start["audio_format"]["key"] == "pcm_24000"
        assert start["audio_format"]["sample_rate_hz"] == 24000

        done = events[-1][1]
        assert (done["chunks"], done["size_bytes"]) == (3, len(b"".join(PIECES)))
        assert done["request_id"] == "say-1"
        assert done["request_operation"] == "stream_audio_chunks"
        [call] = done["calls"]
        assert (call["model"], call["served"], call["billed"]) == (MODEL, True, True)
        # This answer has no token counts: unknown, and never zero.
        assert (done["unpriced_calls"], done["usd_cost"]) == (1, None)
        assert done["usd_total"] is None

    def test_the_direction_and_the_voice_reach_the_engine(
        self, client: TestClient, gemini: FakeGemini
    ) -> None:
        client.post(
            SPEECH,
            json={"text": "hello", "voice_id": "Puck", "emotion_prompt": "whisper"},
        )
        [request] = gemini.requests
        [part] = request["contents"][0].parts
        assert (part.text, part.speech_metadata.style) == ("hello", "whisper")
        voice = request["config"].speech_config.voice_config
        assert voice.prebuilt_voice_config.voice_name == "Puck"

    @pytest.mark.parametrize(
        ("body", "status", "said"),
        [
            ({"text": "  "}, 400, "blank"),
            ({"text": "hi", "model": ONE_VOICE_MODEL}, 400, "supports_audio_chunks"),
            ({"text": "hi", "voice_id": "nobody"}, 400, "nobody"),
            # Taken by /v1/speech and by no stream: refused, never dropped.
            ({"text": "hi", "speaking_rate": 1.5}, 422, "speaking_rate"),
            ({"text": "hi", "audio_format": "mp3_24000"}, 422, "audio_format"),
            ({"text": "hi", "use_ssml": True}, 422, "use_ssml"),
            ({"text": "x" * (MAX_SPEECH_CHARS + 1)}, 422, "text"),
        ],
    )
    def test_what_cannot_be_streamed_is_refused_before_the_engine_is_called(
        self,
        client: TestClient,
        gemini: FakeGemini,
        body: dict[str, Any],
        status: int,
        said: str,
    ) -> None:
        response = client.post(SPEECH, json=body)
        assert response.status_code == status, response.text
        assert said in response.text
        assert gemini.requests == []

    def test_a_refusal_only_the_library_makes_is_a_400(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(self: Any, *_: Any, **__: Any) -> Iterator[bytes]:
            raise ValueError("The text has a word this model cannot say.")

        monkeypatch.setattr(AIVoiceGoogle, "stream_audio_chunks", refuse)
        response = client.post(SPEECH, json={"text": "hello"})
        assert response.status_code == 400, response.text
        assert "cannot say" in response.text

    def test_it_needs_a_key(self, client: TestClient) -> None:
        anonymous = TestClient(client.app)
        for path in (SPEECH, DIALOGUE, DIALOGUE_STREAM):
            assert anonymous.post(path, json={}).status_code == 401


class TestFailures:
    @staticmethod
    def _fail_at(index: int) -> Callable[[int], None]:
        def before(current: int) -> None:
            if current == index:
                raise AiProviderRequestError(
                    "The provider refused.", status_code=400, provider_engine="google"
                )

        return before

    @pytest.mark.parametrize(
        ("path", "body"),
        [(SPEECH, {"text": "hello"}), (DIALOGUE_STREAM, _dialogue())],
    )
    def test_a_failure_before_any_audio_is_an_http_error(
        self, client: TestClient, gemini: FakeGemini, path: str, body: dict[str, Any]
    ) -> None:
        gemini.before = self._fail_at(0)
        streamed = client.post(path, json=body)
        stored = client.post(DIALOGUE, json=_dialogue())
        assert streamed.status_code == stored.status_code == 400, streamed.text
        assert streamed.json()["error"] == stored.json()["error"]
        assert streamed.json()["failed_calls"] == 1

    def test_a_failure_partway_ends_the_stream_with_an_error(
        self, client: TestClient, gemini: FakeGemini
    ) -> None:
        gemini.before = self._fail_at(2)
        response = client.post(SPEECH, json={"text": "hello"})
        assert response.status_code == 200
        events = _events(response.text)
        assert [name for name, _ in events] == ["start", "audio", "audio", "error"]
        error = events[-1][1]
        assert error["error"] == "stream_failed"
        assert error["detail"] == "The provider refused."
        assert error["chunks_delivered"] == 2
        # The audio that did arrive is billed.
        assert (error["billed_calls"], error["usd_total"]) == (1, None)
        # Asked once: a retry would repeat the audio already sent.
        assert len(gemini.requests) == 1


class TestAnAnswerWithNoSpeech:
    """Google accepts a request and sends no audio, or audio nobody can play.

    Before library 4.32.1 each was a plain RuntimeError, and so a 500.
    """

    BODIES: ClassVar[dict[str, dict[str, Any]]] = {
        "/v1/speech": {"text": "hello"},
        SPEECH: {"text": "hello"},
        DIALOGUE: _dialogue(),
        DIALOGUE_STREAM: _dialogue(),
    }
    SILENT: genai_types.GenerateContentResponse = genai_types.GenerateContentResponse(
        candidates=[genai_types.Candidate(finish_reason=genai_types.FinishReason.OTHER)]
    )
    BLOCKED: genai_types.GenerateContentResponse = genai_types.GenerateContentResponse(
        prompt_feedback=genai_types.GenerateContentResponsePromptFeedback(
            block_reason=genai_types.BlockedReason.PROHIBITED_CONTENT
        )
    )

    @pytest.mark.parametrize("path", BODIES)
    def test_no_audio_is_the_providers_error(
        self, client: TestClient, gemini: FakeGemini, path: str
    ) -> None:
        gemini.responses = [self.SILENT]
        response = client.post(path, json=self.BODIES[path])
        assert response.status_code == 502, response.text
        body: dict[str, Any] = response.json()
        assert body["error"] == "provider_error"
        assert "returned no audio" in body["detail"]
        assert (body["engine"], body["provider_status"]) == ("google", 502)
        assert body["failed_calls"] == 1

    @pytest.mark.parametrize("path", BODIES)
    def test_a_blocked_text_is_a_refusal(
        self, client: TestClient, gemini: FakeGemini, path: str
    ) -> None:
        gemini.responses = [self.BLOCKED]
        response = client.post(path, json=self.BODIES[path])
        assert response.status_code == 422, response.text
        body: dict[str, Any] = response.json()
        assert body["error"] == "provider_refused"
        assert "PROHIBITED_CONTENT" in body["detail"]
        assert len(gemini.requests) == 1

    @pytest.mark.parametrize("path", [SPEECH, DIALOGUE_STREAM])
    def test_audio_in_another_format_is_never_sent(
        self, client: TestClient, gemini: FakeGemini, path: str
    ) -> None:
        gemini.responses = [_response(b"\x01\x00" * 40, "audio/L16;rate=16000")]
        response = client.post(path, json=self.BODIES[path])
        assert response.status_code == 502, response.text
        body: dict[str, Any] = response.json()
        assert "not 24 kHz PCM" in body["detail"]
        # Google made it, so Google bills it.
        assert (body["billed_calls"], body["usd_total"]) == (1, None)

    @pytest.mark.parametrize("path", [SPEECH, DIALOGUE_STREAM])
    @pytest.mark.parametrize(
        ("answer", "code", "said"),
        [
            (SILENT, "stream_failed", "returned no audio"),
            (BLOCKED, "provider_refused", "PROHIBITED_CONTENT"),
        ],
        ids=["no audio", "blocked"],
    )
    def test_one_that_comes_late_is_the_streams_error_event(
        self,
        client: TestClient,
        gemini: FakeGemini,
        monkeypatch: pytest.MonkeyPatch,
        path: str,
        answer: Any,
        code: str,
        said: str,
    ) -> None:
        # The response starts before the engine has said anything.
        monkeypatch.setattr(
            routes_v1, "peek_first_event", partial(peek_first_event, seconds=0.01)
        )
        gemini.before = lambda index: time.sleep(0.2)
        gemini.responses = [answer]
        response = client.post(path, json=self.BODIES[path])
        assert response.status_code == 200
        [(first, _), (last, error)] = _events(response.text)
        assert (first, last) == ("start", "error")
        assert (error["error"], error["chunks_delivered"]) == (code, 0)
        assert said in error["detail"]


def _counted(
    audio: bytes | None, finish: str | None = None, spoken: int = 200
) -> genai_types.GenerateContentResponse:
    """An answer in Google's own type, with the token counts it reports."""
    blob = genai_types.Blob(data=audio, mime_type=PCM_TYPE)
    parts = [genai_types.Part(inline_data=blob)] if audio else []
    return genai_types.GenerateContentResponse(
        candidates=[
            genai_types.Candidate(
                content=genai_types.Content(role="model", parts=parts),
                finish_reason=finish,
            )
        ],
        usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
            prompt_token_count=20, candidates_token_count=spoken
        ),
        model_version=f"{MODEL}-001",
        response_id="resp-1",
    )


def _price(text_tokens: int, audio_tokens: int) -> Decimal:
    """The cost at today's rates, which double on 2027-01-01."""
    pricing = get_model_pricing("google", MODEL)
    assert pricing is not None and pricing.token_rates is not None
    rates = pricing.token_rates
    assert rates.output_per_1m is not None
    spent = text_tokens * rates.input_per_1m + audio_tokens * rates.output_per_1m
    return spent / 1_000_000


class TestWhatSpeechCosts:
    """From library 4.33.0 a speech call is priced from Google's own counts."""

    @pytest.mark.parametrize("path", TestAnAnswerWithNoSpeech.BODIES)
    def test_the_answer_has_its_cost_and_who_gave_it(
        self, client: TestClient, gemini: FakeGemini, path: str
    ) -> None:
        whole: bool = path in ("/v1/speech", DIALOGUE)
        gemini.responses = (
            [_counted(b"".join(PIECES), "STOP")]
            if whole
            # Google's counts grow with the audio; the last is the total.
            else [_counted(PIECES[0], spoken=50), _counted(PIECES[1], "STOP")]
        )
        response = client.post(path, json=TestAnAnswerWithNoSpeech.BODIES[path])
        assert response.status_code == 200, response.text
        record: dict[str, Any] = (
            response.json() if whole else _events(response.text)[-1][1]
        )
        assert Decimal(record["usd_cost"]) == _price(20, 200)
        assert Decimal(record["usd_total"]) == _price(20, 200)
        assert (record["billed_calls"], record["unpriced_calls"]) == (1, 0)
        assert record["provider_reported_model"] == f"{MODEL}-001"
        assert record["provider_response_id"] == "resp-1"


class TestSpeechThatEndsEarly:
    """Google stops before the text does. Before library 4.33.0 the part it
    spoke came back as if it were whole, and a stream ended with `done`."""

    ENDINGS: ClassVar[list[tuple[str, int, str]]] = [
        ("SAFETY", 422, "provider_refused"),
        ("PROHIBITED_CONTENT", 422, "provider_refused"),
        ("MAX_TOKENS", 502, "provider_error"),
    ]

    @pytest.mark.parametrize("path", ["/v1/speech", DIALOGUE])
    @pytest.mark.parametrize(("finish", "status", "code"), ENDINGS)
    def test_a_whole_clip_is_refused_with_its_cost(
        self,
        client: TestClient,
        gemini: FakeGemini,
        path: str,
        finish: str,
        status: int,
        code: str,
    ) -> None:
        gemini.responses = [_counted(PIECES[0], finish)]
        response = client.post(path, json=TestAnAnswerWithNoSpeech.BODIES[path])
        assert response.status_code == status, response.text
        body: dict[str, Any] = response.json()
        assert body["error"] == code
        assert "artifact" not in body
        assert (body["billed_calls"], body["estimated_calls"]) == (1, 0)
        assert body["calls"][0]["estimated"] is False
        assert Decimal(body["usd_total"]) == _price(20, 200)

    @pytest.mark.parametrize("path", [SPEECH, DIALOGUE_STREAM])
    @pytest.mark.parametrize(("finish", "status", "code"), ENDINGS)
    def test_a_stream_sends_what_it_has_and_then_the_error(
        self,
        client: TestClient,
        gemini: FakeGemini,
        path: str,
        finish: str,
        status: int,
        code: str,
    ) -> None:
        gemini.responses = [_counted(PIECES[0], spoken=50), _counted(None, finish)]
        response = client.post(path, json=TestAnAnswerWithNoSpeech.BODIES[path])
        assert response.status_code == 200, response.text
        events = _events(response.text)
        assert [name for name, _ in events] == ["start", "audio", "error"]
        assert _audio(events) == PIECES[:1]
        error: dict[str, Any] = events[-1][1]
        assert error["error"] == (code if status == 422 else "stream_failed")
        assert error["chunks_delivered"] == 1
        assert error["billed_calls"] == 1
        assert Decimal(error["usd_total"]) == _price(20, 200)

    @pytest.mark.parametrize("path", [SPEECH, DIALOGUE_STREAM])
    def test_a_stream_that_just_stops_is_not_done(
        self, client: TestClient, gemini: FakeGemini, path: str
    ) -> None:
        # No finish reason: the connection was cut, and nothing raised.
        gemini.responses = [_counted(PIECES[0], spoken=50)]
        response = client.post(path, json=TestAnAnswerWithNoSpeech.BODIES[path])
        events = _events(response.text)
        assert [name for name, _ in events] == ["start", "audio", "error"]
        error: dict[str, Any] = events[-1][1]
        assert error["error"] == "stream_failed"
        assert (error["billed_calls"], error["estimated_calls"]) == (1, 1)

    @pytest.mark.parametrize("path", [SPEECH, DIALOGUE_STREAM])
    def test_a_connection_lost_partway_costs_what_had_come(
        self, client: TestClient, gemini: FakeGemini, path: str
    ) -> None:
        def lose_the_second(index: int) -> None:
            if index == 1:
                raise ConnectionError("lost")

        gemini.responses = [_counted(PIECES[0], spoken=50), _counted(None, "STOP")]
        gemini.before = lose_the_second
        response = client.post(path, json=TestAnAnswerWithNoSpeech.BODIES[path])
        events = _events(response.text)
        assert [name for name, _ in events] == ["start", "audio", "error"]
        error: dict[str, Any] = events[-1][1]
        assert error["error"] == "stream_failed"
        assert error["billed_calls"] == 1
        # Google's last count before the loss, so the cost is an estimate.
        assert Decimal(error["usd_total"]) == _price(20, 50)
        assert error["estimated_calls"] == 1
        [call] = error["calls"]
        assert call["estimated"] is True


class TestTheBudget:
    def test_a_stream_holds_its_share_until_it_ends(
        self, client: TestClient, gemini: FakeGemini
    ) -> None:
        held: list[int] = []
        gemini.before = lambda index: held.append(SPEECH_BUDGET.in_use)
        client.post(SPEECH, json={"text": "x" * 3000})
        assert held == [1000, 1000, 1000]
        assert SPEECH_BUDGET.in_use == 0

    def test_the_share_is_rounded_up(self) -> None:
        assert [stream_budget_chars(chars) for chars in (1, 3, 4)] == [1, 1, 2]

    def test_a_stream_whose_turn_does_not_come_is_a_503(
        self,
        client: TestClient,
        gemini: FakeGemini,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        with monkeypatch.context() as full:
            full.setattr(routes_v1, "MAX_WAIT_SECONDS", 0.01)
            full.setattr(SPEECH_BUDGET, "in_use", SPEECH_BUDGET.capacity)
            response = client.post(SPEECH, json={"text": "hello"})
        assert response.status_code == 503, response.text
        assert response.headers["Retry-After"]
        assert gemini.requests == []

    @pytest.mark.parametrize("silent", [False, True], ids=["mid-audio", "silent"])
    def test_a_caller_who_leaves_ends_the_engines_stream(
        self, client: TestClient, gemini: FakeGemini, silent: bool
    ) -> None:
        """Through the app's whole middleware stack, with the engine either
        still sending or gone quiet when the caller leaves."""
        gone_quiet = threading.Event()
        released = threading.Event()
        asked: list[int] = []

        def before(index: int) -> None:
            asked.append(index)
            if index == 1 and silent:
                gone_quiet.set()
                released.wait(5)
            time.sleep(0.01)

        gemini.before = before
        gemini.pieces = PIECES[:1] * 500
        body: bytes = json.dumps({"text": "x" * 3000}).encode()

        async def leave_after_the_first_audio() -> list[bytes]:
            first_audio = asyncio.Event()
            sent: list[bytes] = []
            requests: list[dict[str, Any]] = [
                {"type": "http.request", "body": body, "more_body": False}
            ]

            async def receive() -> dict[str, Any]:
                if requests:
                    return requests.pop()
                await first_audio.wait()
                return {"type": "http.disconnect"}

            async def send(message: dict[str, Any]) -> None:
                sent.append(message.get("body", b""))
                if b"event: audio" in sent[-1]:
                    if silent:
                        await asyncio.to_thread(gone_quiet.wait, 5)
                    first_audio.set()
                    # A server's send returns once it sees the caller gone.
                    await asyncio.sleep(0.2)

            async def request() -> None:
                await client.app(_scope(SPEECH, body), receive, send)

            await asyncio.wait_for(request(), timeout=10)
            released.set()
            for _ in range(500):
                if gemini.closed and SPEECH_BUDGET.in_use == 0:
                    break
                await asyncio.sleep(0.01)
            return sent

        sent: list[bytes] = asyncio.run(leave_after_the_first_audio())
        assert gemini.closed == 1
        assert SPEECH_BUDGET.in_use == 0
        assert not any(b"event: done" in part for part in sent)
        assert len(asked) < 500


def _scope(path: str, body: bytes) -> dict[str, Any]:
    """An authenticated POST, as a server hands it to the app."""
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [
            (b"host", b"testserver"),
            (b"authorization", f"Bearer {KEY}".encode()),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }


class TestDialogue:
    def test_a_dialogue_is_stored_and_fetched_whole(self, client: TestClient) -> None:
        response = client.post(
            DIALOGUE,
            json=_dialogue(audio_format="wav_linear16_24000"),
            headers={REQUEST_ID_HEADER: "talk-1"},
        )
        assert response.status_code == 200, response.text
        body: dict[str, Any] = response.json()
        assert (body["engine"], body["model"]) == ("google", MODEL)
        assert body["speaker_voices"] == VOICES
        assert body["audio_format"] == "wav_linear16_24000"
        assert body["request_id"] == "talk-1"
        assert body["request_operation"] == "dialogue_to_voice"
        assert (body["unpriced_calls"], body["usd_cost"]) == (1, None)
        assert body["artifact"]["mime_type"] == "audio/wav"
        clip: bytes = client.get(body["artifact"]["url_path"]).content
        with wave.open(io.BytesIO(clip)) as audio:
            assert audio.readframes(audio.getnframes()) == b"".join(PIECES)

    def test_a_dialogue_is_streamed_as_it_is_made(self, client: TestClient) -> None:
        response = client.post(DIALOGUE_STREAM, json=_dialogue())
        assert response.status_code == 200, response.text
        events = _events(response.text)
        assert _audio(events) == PIECES
        start = events[0][1]
        assert start["speaker_voices"] == VOICES
        assert start["audio_format"]["key"] == "pcm_24000"
        name, done = events[-1]
        assert (name, done["request_operation"]) == ("done", "stream_dialogue_chunks")
        assert [call["served"] for call in done["calls"]] == [True]

    @pytest.mark.parametrize("path", [DIALOGUE, DIALOGUE_STREAM])
    def test_each_turn_reaches_the_engine_in_its_speakers_voice(
        self, client: TestClient, gemini: FakeGemini, path: str
    ) -> None:
        # Names are trimmed on both sides, so they still match.
        turns = [{**turn, "speaker": f" {turn['speaker']} "} for turn in TURNS]
        voices = {f"{name} ": voice for name, voice in VOICES.items()}
        unused = {"Cy": "no such voice"}
        response = client.post(
            path, json={"turns": turns, "speaker_voices": {**voices, **unused}}
        )
        assert response.status_code == 200, response.text
        [request] = gemini.requests
        parts = request["contents"][0].parts
        assert [
            (part.speech_metadata.speaker, part.text, part.speech_metadata.style)
            for part in parts
        ] == [
            ("Ann", "Is it ready?", "eager"),
            ("Ben", "Almost.", None),
            ("Ann", "Good.", None),
        ]
        config = request["config"].speech_config.multi_speaker_voice_config
        assert {
            speaker.speaker: speaker.voice_config.prebuilt_voice_config.voice_name
            for speaker in config.speaker_voice_configs
        } == VOICES

    @pytest.mark.parametrize("path", [DIALOGUE, DIALOGUE_STREAM])
    @pytest.mark.parametrize(
        ("body", "status", "said"),
        [
            (_dialogue(model=ONE_VOICE_MODEL), 400, "supports_multi_speaker"),
            (_dialogue(speaker_voices={"Ann": "Kore"}), 400, "no voice for Ben"),
            (_dialogue(speaker_voices={**VOICES, "Ben": "nobody"}), 400, "nobody"),
            (
                {
                    "turns": [*TURNS, {"speaker": "Cy", "text": "Hi."}],
                    "speaker_voices": {**VOICES, "Cy": "Zephyr"},
                },
                400,
                "at most 2",
            ),
            (_dialogue(turns=[]), 422, "turns"),
            (_dialogue(turns=[{"speaker": "Ann", "text": " "}]), 422, "text"),
            (_dialogue(turns=[{"speaker": " ", "text": "Hi."}]), 422, "speaker"),
            (
                _dialogue(
                    turns=[
                        {"speaker": "Ann", "text": "x" * MAX_SPEECH_CHARS},
                        {"speaker": "Ben", "text": "y"},
                    ]
                ),
                422,
                "20,001",
            ),
            (_dialogue(emotion_prompt="calm"), 422, "emotion_prompt"),
        ],
    )
    def test_what_cannot_be_spoken_is_refused_before_the_engine_is_called(
        self,
        client: TestClient,
        gemini: FakeGemini,
        path: str,
        body: dict[str, Any],
        status: int,
        said: str,
    ) -> None:
        response = client.post(path, json=body)
        assert response.status_code == status, response.text
        assert said in response.text
        assert gemini.requests == []

    def test_a_stored_dialogue_holds_the_budget_of_its_characters(
        self, client: TestClient, gemini: FakeGemini
    ) -> None:
        held: list[int] = []
        gemini.before = lambda index: held.append(SPEECH_BUDGET.in_use)
        client.post(DIALOGUE, json=_dialogue())
        assert held == [
            sum(len(turn["text"]) + len(turn.get("style", "")) for turn in TURNS)
        ]


def test_a_model_profile_can_be_named_on_each_route() -> None:
    assert {SPEECH, DIALOGUE, DIALOGUE_STREAM} <= PROFILE_PATHS


def test_the_voice_list_says_which_models_do_what(client: TestClient) -> None:
    body: dict[str, Any] = client.get("/v1/voices", params={"model": MODEL}).json()
    assert body["capabilities"]["supports_audio_chunks"] is True
    assert body["capabilities"]["audio_chunk_format"]["key"] == "pcm_24000"
    assert body["capabilities"]["supports_multi_speaker"] is True
    assert body["capabilities"]["max_speakers"] == 2
    [other] = [model for model in body["models"] if model["name"] == ONE_VOICE_MODEL]
    assert other["capabilities"]["supports_audio_chunks"] is False
    assert other["capabilities"]["audio_chunk_format"] is None
    assert other["capabilities"]["supports_multi_speaker"] is False
    assert other["capabilities"]["max_speakers"] == 1


def test_a_silent_engine_gets_a_keepalive(
    client: TestClient, gemini: FakeGemini, monkeypatch: pytest.MonkeyPatch
) -> None:
    quiet = threading.Event()
    gemini.before = lambda index: quiet.wait(0.2) if index == 1 else None

    async def often(events: AsyncIterator[Any]) -> AsyncIterator[Any]:
        async for event in keepalive(events, 0.05):
            yield event

    from ai_api_unified_http import speech_streaming

    keepalive = speech_streaming.with_keepalive
    monkeypatch.setattr(speech_streaming, "with_keepalive", often)
    body: str = client.post(SPEECH, json={"text": "hello"}).text
    assert ": keepalive" in body
    assert _audio(_events(body)) == PIECES
