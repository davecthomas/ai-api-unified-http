# tests/test_speech_to_speech.py

"""
WS /v1/speech-to-speech and GET /v1/speech-to-speech/capabilities.

The engine is speech_fakes.FakeSpeechClient, built on the library's own
speech-to-speech bases, so the socket is tested against the real public API
and the real close-time cost report. Nothing reaches a provider.

Profile keys are covered in test_model_profiles.py; the session slot store's
Redis path in test_session_slots.py.
"""

import asyncio
import base64
import json
import logging
import time
from collections.abc import Iterator
from decimal import Decimal
from typing import Any
from unittest.mock import MagicMock, patch

import fakeredis
import pytest
from ai_api_unified import AiFallbackReason, AiModelDeniedError, AiProviderRequestError
from ai_api_unified.ai_base import AIToolCall
from ai_api_unified.ai_provider_exceptions import AiProviderDependencyUnavailableError
from ai_api_unified.speech_to_speech import (
    SESSION_END_IDLE,
    SESSION_END_TIME_LIMIT,
    TAG_SPEECH_SESSION_ID,
    AISpeechAudioOutputEvent,
    AISpeechInterruptedEvent,
    AISpeechSessionConfig,
    AISpeechToolCallEvent,
    AISpeechTranscriptEvent,
    AISpeechTurnEndEvent,
    AISpeechUsage,
    AISpeechUsageEvent,
    AISpeechUserSpeechEndedEvent,
    AISpeechUserSpeechStartedEvent,
)
from fastapi import FastAPI
from fastapi.testclient import TestClient
from speech_fakes import (
    CAPABILITIES,
    END,
    ENGINE,
    FINAL_USAGE,
    MODEL,
    FakeSpeechClient,
    ProviderLimit,
)
from starlette.testclient import WebSocketTestSession
from starlette.websockets import WebSocketDisconnect

from ai_api_unified_http import (
    clients,
    cost,
    rate_limit,
    routes_speech_to_speech,
    session_slots,
    user_tokens,
)
from ai_api_unified_http.app import create_app
from ai_api_unified_http.auth import API_KEYS_ENV
from ai_api_unified_http.cors import CORS_ORIGINS_ENV
from ai_api_unified_http.request_tags import tags_supported
from ai_api_unified_http.run_grants import RunGrant, RunGrantStore
from ai_api_unified_http.schemas import SpeechToSpeechUsage

KEY: str = "s2s-app-key"
SECRET: str = "s" * 64
SOCKET: str = "/v1/speech-to-speech"
CAPABILITIES_PATH: str = "/v1/speech-to-speech/capabilities"
FACTORY: str = "get_ai_speech_to_speech_client"
CHUNK: bytes = b"\x01\x02\x03\x04"
FINAL_COST: str = "0.0363"


@pytest.fixture(autouse=True)
def configured(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv(API_KEYS_ENV, f"s2s:{KEY}")
    monkeypatch.setenv(user_tokens.USER_TOKEN_SECRETS_ENV, SECRET)
    clients.reset_pools()
    session_slots.reset_local_slots()
    rate_limit.reset_counter()
    yield
    clients.reset_pools()
    session_slots.reset_local_slots()


@pytest.fixture
def fake() -> FakeSpeechClient:
    return FakeSpeechClient()


@pytest.fixture
def factory(fake: FakeSpeechClient) -> Iterator[MagicMock]:
    """The library factory, answering with the fake and recording each build."""
    with patch.object(
        clients.AIFactory, FACTORY, create=True, return_value=fake
    ) as recorder:
        yield recorder


@pytest.fixture
def app(factory: MagicMock) -> FastAPI:
    return create_app()


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


class _Captured(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def cost_rows() -> Iterator[_Captured]:
    """Every event the library emits on its cost topic, as the sink reads it."""
    handler = _Captured()
    topic = logging.getLogger(cost.DEFAULT_COST_TOPIC)
    level: int = topic.level
    topic.setLevel(logging.INFO)
    topic.addHandler(handler)
    yield handler
    topic.removeHandler(handler)
    topic.setLevel(level)


def _request_costs(captured: _Captured) -> list[dict[str, Any]]:
    rows = [cost._structured_fields(record) for record in captured.records]
    return [row for row in rows if row.get("event") == "ai_api_request_cost"]


def _connect(client: TestClient, **headers: str) -> WebSocketTestSession:
    return client.websocket_connect(SOCKET, headers=headers)


def _start(ws: WebSocketTestSession, **fields: Any) -> dict[str, Any]:
    ws.send_json({"type": "session.start", **fields})
    return ws.receive_json()


def _close_code(ws: WebSocketTestSession) -> int:
    with pytest.raises(WebSocketDisconnect) as caught:
        ws.receive_json()
    return caught.value.code


def _refused(ws: WebSocketTestSession) -> tuple[dict[str, Any], int]:
    """The error frame and close code of a connection that never started."""
    error: dict[str, Any] = ws.receive_json()
    assert error["type"] == "error", error
    return error, _close_code(ws)


def _ended(ws: WebSocketTestSession) -> tuple[list[dict[str, Any]], int]:
    """Every text frame up to session.ended, and the close code after it."""
    frames: list[dict[str, Any]] = []
    while True:
        message: dict[str, Any] = ws.receive()
        if message.get("text") is None:
            continue
        frame: dict[str, Any] = json.loads(message["text"])
        frames.append(frame)
        if frame["type"] == "session.ended":
            return frames, _close_code(ws)


def _usage_json(usage: Any = None, **counts: Any) -> dict[str, Any]:
    """A usage frame's fields: the library's counts the socket reports, and
    every count it does not hold at 0."""
    if usage is not None:
        counts = {
            name: value
            for name, value in usage.model_dump(mode="json").items()
            if name in SpeechToSpeechUsage.model_fields and name != "usd_cost"
        } | counts
    return SpeechToSpeechUsage(**counts).model_dump(mode="json")


def _bearer(key: str = KEY) -> str:
    return f"Bearer {key}"


def _mint(client: TestClient, capabilities: list[str]) -> str:
    response = client.post(
        "/v1/user-tokens",
        json={"user_id": "user-7", "capabilities": capabilities},
        headers={"Authorization": _bearer()},
    )
    assert response.status_code == 200, response.text
    return str(response.json()["token"])


# --- Authentication ------------------------------------------------------------


class TestAuthentication:
    def test_a_key_in_the_upgrade_header_opens_a_session(
        self, client: TestClient
    ) -> None:
        with _connect(client, authorization=_bearer()) as ws:
            started = _start(ws)
            assert started["type"] == "session.started"
            assert (started["model"], started["engine"]) == (MODEL, ENGINE)
            assert started["voice_id"] == "matthew"
            assert started["max_session_seconds"] == 480
            ws.send_json({"type": "session.end"})
            frames, code = _ended(ws)
        assert frames[-1]["reason"] == "client"
        assert code == 1000

    def test_a_key_in_session_start_opens_a_session(self, client: TestClient) -> None:
        # The browser path: a browser cannot set the upgrade's headers.
        with _connect(client) as ws:
            started = _start(ws, authorization=_bearer())
            assert started["type"] == "session.started"
            ws.send_json({"type": "session.end"})
            _ended(ws)

    def test_a_user_token_opens_a_session_for_its_user(
        self, client: TestClient, cost_rows: _Captured
    ) -> None:
        token: str = _mint(client, ["speech_to_speech"])
        with _connect(client) as ws:
            assert _start(ws, authorization=_bearer(token))["type"] == (
                "session.started"
            )
            ws.send_json({"type": "session.end"})
            _ended(ws)
        [row] = _request_costs(cost_rows)
        assert row["caller_id"] == "s2s:user-7"

    def test_a_user_token_for_other_capabilities_is_refused(
        self, client: TestClient, factory: MagicMock
    ) -> None:
        token: str = _mint(client, ["speech"])
        with _connect(client) as ws:
            ws.send_json({"type": "session.start", "authorization": _bearer(token)})
            error, code = _refused(ws)
        assert (error["code"], code) == ("forbidden", 4403)
        assert "WEBSOCKET /v1/speech-to-speech" in error["message"]
        factory.assert_not_called()

    @pytest.mark.parametrize(
        ("headers", "start", "code", "close"),
        [
            ({"authorization": "Bearer wrong"}, {}, "unauthorized", 4401),
            ({}, {"authorization": "Bearer wrong"}, "unauthorized", 4401),
            ({}, {}, "unauthorized", 4401),
            ({}, {"authorization": KEY}, "unauthorized", 4401),
            (
                {"authorization": _bearer()},
                {"authorization": _bearer()},
                "duplicate_authorization",
                4400,
            ),
        ],
    )
    def test_a_caller_without_one_valid_key_is_refused_before_any_build(
        self,
        client: TestClient,
        factory: MagicMock,
        headers: dict[str, str],
        start: dict[str, str],
        code: str,
        close: int,
    ) -> None:
        with _connect(client, **headers) as ws:
            ws.send_json({"type": "session.start", **start})
            error, close_code = _refused(ws)
        assert (error["code"], close_code) == (code, close)
        factory.assert_not_called()

    def test_a_key_in_the_query_string_is_never_read(
        self, client: TestClient, factory: MagicMock
    ) -> None:
        with client.websocket_connect(
            f"{SOCKET}?authorization=Bearer%20{KEY}&key={KEY}"
        ) as ws:
            ws.send_json({"type": "session.start"})
            error, code = _refused(ws)
        assert (error["code"], code) == ("unauthorized", 4401)
        factory.assert_not_called()

    def test_a_grant_key_opens_only_conversation_turns(
        self, app: FastAPI, client: TestClient, factory: MagicMock
    ) -> None:
        store = RunGrantStore(fakeredis.FakeAsyncRedis(decode_responses=True), "t:")
        app.state.run_grant_store = store
        _, grant_key, _ = asyncio.run(
            store.issue(
                RunGrant(
                    run_id="run-1",
                    issuer="s2s",
                    engine="claude",
                    model="claude-haiku-5-5",
                    spend_limit_usd=Decimal(1),
                    expires_at=int(time.time()) + 600,
                )
            )
        )
        with _connect(client, authorization=_bearer(grant_key)) as ws:
            error, code = _refused(ws)
        assert (error["code"], code) == ("forbidden", 4403)
        factory.assert_not_called()

    def test_a_browser_origin_the_deployment_does_not_serve_is_refused(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(CORS_ORIGINS_ENV, "https://app.example.com")
        with (
            pytest.raises(WebSocketDisconnect) as caught,
            _connect(client, origin="https://evil.example.com"),
        ):
            pass
        assert caught.value.code == 4403
        with _connect(
            client, origin="https://app.example.com", authorization=_bearer()
        ) as ws:
            assert _start(ws)["type"] == "session.started"
            ws.send_json({"type": "session.end"})
            _ended(ws)


# --- Starting a session --------------------------------------------------------


class TestStart:
    def test_no_session_start_in_time_closes_with_4408(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(routes_speech_to_speech, "START_TIMEOUT_SECONDS", 0.1)
        with _connect(client) as ws:
            error, code = _refused(ws)
        assert (error["code"], code) == ("start_timeout", 4408)

    @pytest.mark.parametrize(
        ("send", "code"),
        [
            (lambda ws: ws.send_json({"type": "text", "text": "hi"}), "session_start_required"),
            (lambda ws: ws.send_bytes(CHUNK), "invalid_frame"),
            (lambda ws: ws.send_text("not json"), "invalid_frame"),
            (lambda ws: ws.send_json({"type": "hello"}), "invalid_frame"),
        ],
    )  # fmt: skip
    def test_the_first_frame_must_be_a_session_start(
        self, client: TestClient, send: Any, code: str
    ) -> None:
        with _connect(client, authorization=_bearer()) as ws:
            send(ws)
            error, close = _refused(ws)
        assert (error["code"], close) == (code, 4400)

    @pytest.mark.parametrize(
        ("start", "phrase"),
        [
            ({"input_sample_rate_hertz": 44100}, "not 44100"),
            ({"voice_id": "nobody"}, "has no voice 'nobody'"),
            ({"tool_choice": "missing_tool"}, "needs at least one tool"),
            (
                {
                    "tool_choice": "missing_tool",
                    "tools": [
                        {
                            "name": "weather",
                            "description": "Weather.",
                            "input_schema": {"type": "object"},
                        }
                    ],
                },
                "names no tool",
            ),
        ],
    )
    def test_a_config_the_model_cannot_serve_is_refused_with_its_reason(
        self,
        client: TestClient,
        fake: FakeSpeechClient,
        start: dict[str, Any],
        phrase: str,
    ) -> None:
        with _connect(client, authorization=_bearer()) as ws:
            ws.send_json({"type": "session.start", **start})
            error, code = _refused(ws)
        assert (error["code"], code) == ("invalid_session_config", 4400)
        assert phrase in error["message"]
        assert fake.sessions == []

    def test_a_malformed_start_names_the_field_and_never_echoes_the_key(
        self, client: TestClient, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        with _connect(client) as ws:
            ws.send_json(
                {
                    "type": "session.start",
                    "authorization": _bearer(),
                    "temperature": 5,
                }
            )
            error, code = _refused(ws)
        assert (error["code"], code) == ("invalid_frame", 4400)
        assert "temperature" in error["message"]
        assert KEY not in error["message"]
        assert KEY not in caplog.text

    def test_the_session_starts_with_what_session_start_asked_for(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        with _connect(client, authorization=_bearer()) as ws:
            started = _start(
                ws,
                system_prompt="Be brief.",
                voice_id="tiffany",
                input_sample_rate_hertz=24000,
                output_sample_rate_hertz=16000,
                turn_detection_sensitivity="low",
                max_output_tokens=512,
                temperature=0.4,
                history=[{"role": "user", "text": "Hi"}],
                tools=[
                    {
                        "name": "weather",
                        "description": "Weather for a city.",
                        "input_schema": {"type": "object"},
                    }
                ],
                tool_choice="weather",
            )
            ws.send_json({"type": "session.end"})
            _ended(ws)
        assert started["voice_id"] == "tiffany"
        assert started["input_sample_rate_hertz"] == 24000
        assert started["output_sample_rate_hertz"] == 16000
        config = fake.sessions[0].config
        assert config.system_prompt == "Be brief."
        assert config.turn_detection_sensitivity == "low"
        assert config.max_output_tokens == 512
        assert config.temperature == 0.4
        assert [(m.role, m.text) for m in config.history] == [("user", "Hi")]
        assert [tool.name for tool in config.tools] == ["weather"]
        assert config.tool_choice == "weather"

    @pytest.mark.parametrize(
        ("status", "reason", "code"),
        [
            # The service's own provider credentials: its failure, not the
            # client's, so never 4401.
            (401, AiFallbackReason.AUTH_REJECTED, "provider_auth_failed"),
            (None, AiFallbackReason.UNAVAILABLE, "provider_unavailable"),
        ],
    )
    def test_a_session_the_provider_will_not_open_frees_its_slot(
        self,
        client: TestClient,
        fake: FakeSpeechClient,
        monkeypatch: pytest.MonkeyPatch,
        status: int | None,
        reason: AiFallbackReason,
        code: str,
    ) -> None:
        monkeypatch.setenv(session_slots.MAX_SESSIONS_ENV, "1")
        fake.open_error = AiProviderRequestError(
            "the provider refused the connection",
            status_code=status,
            provider_engine=ENGINE,
            fallback_reason=reason,
        )
        with _connect(client, authorization=_bearer()) as ws:
            ws.send_json({"type": "session.start"})
            error, close = _refused(ws)
        assert (error["code"], close) == (code, 1011)
        assert session_slots._local._held == {}

    def test_a_build_without_the_speech_sdk_says_so(
        self, client: TestClient, factory: MagicMock
    ) -> None:
        # On Python 3.11 the bedrock_speech extra installs no speech SDK.
        factory.side_effect = AiProviderDependencyUnavailableError(
            "Nova Sonic needs aws-sdk-bedrock-runtime, which requires Python 3.12."
        )
        with _connect(client, authorization=_bearer()) as ws:
            ws.send_json({"type": "session.start"})
            error, close = _refused(ws)
        assert (error["code"], close) == ("provider_dependency_unavailable", 1011)
        assert "Python 3.12" in error["message"]
        response = client.get(CAPABILITIES_PATH, headers={"Authorization": _bearer()})
        assert response.status_code == 503
        assert response.json()["error"] == "provider_dependency_unavailable"

    def test_a_model_the_deployment_cannot_reach_closes_1011(
        self,
        client: TestClient,
        factory: MagicMock,
        model_unreachable: type[Exception],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The deployment's missing AWS credentials, never the client's 4400.
        monkeypatch.setenv(session_slots.MAX_SESSIONS_ENV, "1")
        factory.side_effect = model_unreachable(
            f"{ENGINE}:{MODEL} cannot be reached (no AWS credentials).",
            engine=ENGINE,
            model=MODEL,
            detail="no AWS credentials",
        )
        with _connect(client, authorization=_bearer()) as ws:
            ws.send_json({"type": "session.start"})
            error, close = _refused(ws)
        assert (error["code"], close) == ("provider_not_configured", 1011)
        assert "no AWS credentials" in error["message"]
        assert session_slots._local._held == {}

    def test_a_denied_model_is_refused_with_4403(
        self, client: TestClient, factory: MagicMock
    ) -> None:
        factory.side_effect = AiModelDeniedError(
            "The speech-to-speech model nova-sonic:amazon.nova-2-sonic-v1:0 is "
            "denied (models.json allow/deny).",
            engine=ENGINE,
            model="amazon.nova-2-sonic-v1:0",
            reason="denied",
        )
        with _connect(client, authorization=_bearer()) as ws:
            ws.send_json({"type": "session.start", "model": "amazon.nova-2-sonic-v1:0"})
            error, code = _refused(ws)
        assert (error["code"], code) == ("model_denied", 4403)
        assert "allow/deny" in error["message"]
        assert factory.call_args.kwargs["model_name"] == "amazon.nova-2-sonic-v1:0"


# --- A running session ---------------------------------------------------------


class TestConversation:
    def test_audio_crosses_the_bridge_both_ways(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            ws.send_bytes(CHUNK)
            assert ws.receive_bytes() == bytes(reversed(CHUNK))
            ws.send_json({"type": "session.end"})
            _ended(ws)
        assert fake.sessions[0].audio_in == [CHUNK]

    def test_every_event_type_becomes_its_frame_in_order(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        fake.script.on_open = [
            AISpeechUserSpeechStartedEvent(),
            AISpeechUserSpeechEndedEvent(),
            AISpeechTranscriptEvent(role="user", text="Hello", final=True),
            AISpeechTranscriptEvent(role="assistant", text="Hi th", final=False),
            AISpeechAudioOutputEvent(audio=b"\x10\x20", sample_rate_hertz=24000),
            AISpeechTurnEndEvent(),
            AISpeechUsageEvent(
                usage=AISpeechUsage(input_speech_tokens=10, output_speech_tokens=20)
            ),
        ]
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            received: list[Any] = []
            for _ in range(len(fake.script.on_open)):
                message = ws.receive()
                received.append(
                    message["bytes"]
                    if message.get("bytes") is not None
                    else json.loads(message["text"])
                )
            ws.send_json({"type": "session.end"})
            _ended(ws)
        assert received == [
            {"type": "user_speech_started"},
            {"type": "user_speech_ended"},
            {"type": "transcript", "role": "user", "text": "Hello", "final": True},
            {
                "type": "transcript",
                "role": "assistant",
                "text": "Hi th",
                "final": False,
            },
            b"\x10\x20",
            {"type": "turn_end"},
            {
                "type": "usage",
                **_usage_json(
                    input_speech_tokens=10, output_speech_tokens=20, usd_cost="0.00036"
                ),
            },
        ]

    def test_barge_in_reaches_the_client_after_the_audio_it_cuts_off(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        fake.script.on_audio = [AISpeechInterruptedEvent()]
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            ws.send_bytes(CHUNK)
            assert ws.receive_bytes() == bytes(reversed(CHUNK))
            assert ws.receive_json() == {"type": "interrupted"}
            # The user keeps talking: audio still flows after the barge-in.
            ws.send_bytes(CHUNK)
            assert ws.receive_bytes() == bytes(reversed(CHUNK))
            ws.send_json({"type": "session.end"})
            _ended(ws)
        assert fake.sessions[0].audio_in == [CHUNK, CHUNK]

    def test_a_tool_call_round_trip(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        fake.script.on_open = [
            AISpeechToolCallEvent(
                tool_call=AIToolCall(
                    id="call-1", name="weather", input={"city": "Austin"}
                )
            )
        ]
        fake.script.on_tool_result = [
            AISpeechTranscriptEvent(role="assistant", text="Sunny.", final=True)
        ]
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            assert ws.receive_json() == {
                "type": "tool_call",
                "tool_call_id": "call-1",
                "name": "weather",
                "input": {"city": "Austin"},
            }
            ws.send_json(
                {
                    "type": "tool_result",
                    "tool_call_id": "call-1",
                    "result": {"forecast": "sunny"},
                }
            )
            assert ws.receive_json()["text"] == "Sunny."
            ws.send_json({"type": "session.end"})
            _ended(ws)
        assert fake.sessions[0].tool_results == [("call-1", '{"forecast": "sunny"}')]

    def test_a_failed_tool_is_reported_as_an_error_result(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        fake.script.on_open = [
            AISpeechToolCallEvent(
                tool_call=AIToolCall(id="call-2", name="weather", input={})
            )
        ]
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            ws.receive_json()
            ws.send_json(
                {
                    "type": "tool_result",
                    "tool_call_id": "call-2",
                    "result": "service down",
                    "is_error": True,
                }
            )
            ws.send_json({"type": "session.end"})
            _ended(ws)
        assert fake.sessions[0].tool_results == [
            ("call-2", '{"error": "service down"}')
        ]

    def test_typed_text_reaches_the_model(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        fake.script.on_text = [
            AISpeechTranscriptEvent(role="assistant", text="Noted.", final=True)
        ]
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            ws.send_json({"type": "text", "text": "My name is Sam."})
            assert ws.receive_json()["text"] == "Noted."
            ws.send_json({"type": "session.end"})
            _ended(ws)
        assert fake.sessions[0].text_in == ["My name is Sam."]

    @pytest.mark.parametrize(
        ("send", "code"),
        [
            (lambda ws: ws.send_bytes(b"\x01\x02\x03"), "invalid_audio"),
            (
                lambda ws: ws.send_bytes(
                    b"\x00" * (routes_speech_to_speech.MAX_AUDIO_FRAME_BYTES + 2)
                ),
                "audio_frame_too_large",
            ),
            (lambda ws: ws.send_json({"type": "hello"}), "invalid_frame"),
            (lambda ws: ws.send_json({"type": "session.start"}), "session_already_started"),
            (
                lambda ws: ws.send_json(
                    {"type": "tool_result", "tool_call_id": "never-sent", "result": "x"}
                ),
                "unknown_tool_call",
            ),
        ],
    )  # fmt: skip
    def test_a_bad_frame_mid_session_ends_it_and_closes_the_provider(
        self, client: TestClient, fake: FakeSpeechClient, send: Any, code: str
    ) -> None:
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            send(ws)
            frames, close = _ended(ws)
        assert frames[-2] == {
            "type": "error",
            "code": code,
            "message": frames[-2]["message"],
        }
        assert frames[-1]["reason"] == "error"
        assert close == 4400
        assert fake.sessions[0].closed
        assert fake.sessions[0].provider_closed

    def test_text_to_a_model_that_takes_none_is_refused(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        fake._capabilities = CAPABILITIES.model_copy(
            update={"supports_text_input": False}
        )
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            ws.send_json({"type": "text", "text": "hello"})
            frames, close = _ended(ws)
        assert frames[-2]["code"] == "text_input_unsupported"
        assert close == 4400


# --- How a session ends --------------------------------------------------------


class TestEnding:
    def test_session_end_takes_the_final_usage_before_closing_normally(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            ws.send_json({"type": "session.end"})
            frames, code = _ended(ws)
        # The provider's last report arrives while the session closes, and
        # still reaches the client.
        assert frames[0]["type"] == "usage"
        assert frames[-1] == {
            "type": "session.ended",
            "reason": "client",
            "usage": _usage_json(FINAL_USAGE, usd_cost=FINAL_COST),
        }
        assert code == 1000
        assert fake.sessions[0].closed

    @pytest.mark.parametrize(("model_limit", "setting"), [(1, None), (480, "1")])
    def test_the_session_ends_at_its_limit(
        self,
        client: TestClient,
        fake: FakeSpeechClient,
        monkeypatch: pytest.MonkeyPatch,
        model_limit: int,
        setting: str | None,
    ) -> None:
        fake._capabilities = CAPABILITIES.model_copy(
            update={"max_session_seconds": model_limit}
        )
        if setting is not None:
            monkeypatch.setenv(routes_speech_to_speech.MAX_SECONDS_ENV, setting)
        with _connect(client, authorization=_bearer()) as ws:
            assert _start(ws)["max_session_seconds"] == 1
            frames, code = _ended(ws)
        assert frames[-1]["reason"] == "max_duration"
        assert frames[-1]["usage"]["usd_cost"] == FINAL_COST
        assert code == 1000
        assert fake.sessions[0].closed

    def test_the_provider_ending_the_stream_ends_the_session(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        fake.script.on_open = [END]
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            frames, code = _ended(ws)
        assert frames[-1]["reason"] == "provider_closed"
        assert code == 1000
        assert fake.sessions[0].closed

    @pytest.mark.parametrize(
        ("limit", "reason"),
        [(SESSION_END_IDLE, "idle"), (SESSION_END_TIME_LIMIT, "max_duration")],
    )
    def test_a_provider_limit_ends_the_session_normally(
        self,
        client: TestClient,
        fake: FakeSpeechClient,
        cost_rows: _Captured,
        limit: str,
        reason: str,
    ) -> None:
        # Nova ends a session after about 4 minutes 50 seconds without user
        # input, and at its 480-second cap. Neither is the client's fault.
        fake.script.on_open = [ProviderLimit(limit)]
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            frames, code = _ended(ws)
        assert [frame["type"] for frame in frames] == ["session.ended"]
        assert frames[-1]["reason"] == reason
        assert code == 1000
        assert fake.sessions[0].end_reason == limit
        assert len(_request_costs(cost_rows)) == 1

    def test_audio_sent_after_an_idle_end_still_reports_idle(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        # The provider ends the session while the client is still streaming;
        # whichever direction notices first, the client is told why.
        fake.script.on_audio = [ProviderLimit(SESSION_END_IDLE)]
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            for _ in range(5):
                ws.send_bytes(CHUNK)
            frames, code = _ended(ws)
        assert frames[-1]["reason"] == "idle"
        assert code == 1000

    @pytest.mark.parametrize(
        ("status", "reason", "code", "close"),
        [
            (429, AiFallbackReason.RATE_LIMITED, "provider_rate_limited", 4429),
            (500, None, "provider_error", 1011),
            (403, None, "provider_auth_failed", 1011),
            (400, None, "provider_rejected_request", 4400),
        ],
    )
    def test_a_provider_failure_mid_session_is_classified_as_http_would(
        self,
        client: TestClient,
        fake: FakeSpeechClient,
        status: int,
        reason: AiFallbackReason | None,
        code: str,
        close: int,
    ) -> None:
        # Bedrock reports throttling and refusals on the stream's first read,
        # after the session has started.
        fake.script.on_open = [
            AiProviderRequestError(
                "the provider refused the stream",
                status_code=status,
                provider_engine=ENGINE,
                fallback_reason=reason,
            )
        ]
        with _connect(client, authorization=_bearer()) as ws:
            assert _start(ws)["type"] == "session.started"
            frames, close_code = _ended(ws)
        assert frames[-2]["type"] == "error"
        assert frames[-2]["code"] == code
        assert frames[-1]["reason"] == "error"
        assert close_code == close
        assert fake.sessions[0].closed

    def test_a_client_that_vanishes_never_leaks_its_session(
        self, client: TestClient, fake: FakeSpeechClient, cost_rows: _Captured
    ) -> None:
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            ws.send_bytes(CHUNK)
            ws.receive_bytes()
        # Leaving the block drops the connection without a session.end.
        session = fake.sessions[0]
        assert session.closed
        assert session.provider_closed
        assert session.usage.usd_cost == Decimal(FINAL_COST)
        assert len(_request_costs(cost_rows)) == 1
        assert session_slots._local._held == {}


# --- Limits ---------------------------------------------------------------------


class TestLimits:
    def test_opening_a_session_counts_against_the_rate_limit(
        self,
        client: TestClient,
        fake: FakeSpeechClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(rate_limit.RATE_LIMIT_ENV, "1")
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            ws.send_json({"type": "session.end"})
            _ended(ws)
        with _connect(client, authorization=_bearer()) as ws:
            ws.send_json({"type": "session.start"})
            error, code = _refused(ws)
        assert (error["code"], code) == ("rate_limited", 4429)
        assert len(fake.sessions) == 1

    def test_a_key_holds_at_most_its_cap_of_open_sessions(
        self,
        client: TestClient,
        fake: FakeSpeechClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(session_slots.MAX_SESSIONS_ENV, "1")
        with _connect(client, authorization=_bearer()) as first:
            _start(first)
            with _connect(client, authorization=_bearer()) as second:
                second.send_json({"type": "session.start"})
                error, code = _refused(second)
            assert (error["code"], code) == ("too_many_sessions", 4429)
            first.send_json({"type": "session.end"})
            _ended(first)
        # The first session's slot is free again.
        with _connect(client, authorization=_bearer()) as third:
            assert _start(third)["type"] == "session.started"
            third.send_json({"type": "session.end"})
            _ended(third)
        assert len(fake.sessions) == 2


# --- Cost ------------------------------------------------------------------------


class TestCost:
    def test_one_cost_row_per_session_attributed_to_the_caller(
        self, client: TestClient, cost_rows: _Captured
    ) -> None:
        with _connect(
            client, authorization=_bearer(), **{"x-caller-id": "caller-9"}
        ) as ws:
            session_id: str = _start(ws)["session_id"]
            ws.send_bytes(CHUNK)
            ws.receive_bytes()
            ws.send_json({"type": "session.end"})
            frames, _ = _ended(ws)
        [row] = _request_costs(cost_rows)
        assert row["operation"] == "speech_to_speech_session"
        # What the daily rollup groups spend by.
        assert row["served_by"].endswith(f":{MODEL}")
        assert row["caller_id"] == "s2s:caller-9"
        assert row[f"tag_{TAG_SPEECH_SESSION_ID}"] == session_id
        assert Decimal(row["total_usd"]) == Decimal(FINAL_COST)
        assert frames[-1]["usage"]["usd_cost"] == FINAL_COST

    @pytest.mark.skipif(not tags_supported(), reason="library predates tags")
    def test_the_start_frames_tags_are_on_the_sessions_cost_row(
        self, client: TestClient, cost_rows: _Captured
    ) -> None:
        # The session's cost row is emitted by a task the library starts in
        # open_session, so the tags must be in place before it.
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws, tags={"customer_id": "c-1", "attempt": 2})
            ws.send_json({"type": "session.end"})
            _ended(ws)
        [row] = _request_costs(cost_rows)
        assert row["tag_customer_id"] == "c-1"
        assert row["tag_attempt"] == "2"

    def test_a_refused_tag_closes_before_a_session_opens(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        with _connect(client, authorization=_bearer()) as ws:
            ws.send_json({"type": "session.start", "tags": {"team": "elsewhere"}})
            error, close_code = _refused(ws)
        assert (error["code"], close_code) == ("invalid_tags", 4400)
        assert fake.sessions == []

    def test_the_session_has_one_request_id(self, client: TestClient) -> None:
        with _connect(client, authorization=_bearer()) as ws:
            started = _start(ws)
            ws.send_json({"type": "session.end"})
            _ended(ws)
        assert len(started["request_id"]) == 32

    def test_a_service_key_names_the_sessions_request_id(
        self, client: TestClient
    ) -> None:
        headers: dict[str, str] = {
            "authorization": _bearer(),
            "x-request-id": "voice:call-9",
        }
        with client.websocket_connect(SOCKET, headers=headers) as ws:
            started = _start(ws)
            ws.send_json({"type": "session.end"})
            _ended(ws)
        assert started["request_id"] == "voice:call-9"

    def test_a_user_token_cannot_name_the_request_id(self, client: TestClient) -> None:
        token: str = _mint(client, ["speech_to_speech"])
        headers: dict[str, str] = {"x-request-id": "someone-elses"}
        with client.websocket_connect(SOCKET, headers=headers) as ws:
            started = _start(ws, authorization=_bearer(token))
            ws.send_json({"type": "session.end"})
            _ended(ws)
        assert started["request_id"] != "someone-elses"
        assert len(started["request_id"]) == 32

    def test_the_start_frames_purpose_is_on_the_sessions_cost_row(
        self, client: TestClient, cost_rows: _Captured
    ) -> None:
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws, purpose="support_call")
            ws.send_json({"type": "session.end"})
            _ended(ws)
        [row] = _request_costs(cost_rows)
        assert row["purpose"] == "support_call"

    def test_a_user_token_cannot_state_a_purpose(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        token: str = _mint(client, ["speech_to_speech"])
        with _connect(client) as ws:
            ws.send_json(
                {
                    "type": "session.start",
                    "authorization": _bearer(token),
                    "purpose": "support_call",
                }
            )
            error, close_code = _refused(ws)
        assert (error["code"], close_code) == ("invalid_tags", 4400)
        assert fake.sessions == []


# --- Logs --------------------------------------------------------------------------


def test_nothing_the_caller_said_reaches_the_log(
    client: TestClient, fake: FakeSpeechClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    fake.script.on_open = [
        AISpeechTranscriptEvent(role="user", text="TRANSCRIPT-SECRET", final=True),
        AISpeechToolCallEvent(
            tool_call=AIToolCall(id="c", name="lookup", input={"q": "TOOL-SECRET"})
        ),
    ]
    with _connect(client) as ws:
        _start(ws, authorization=_bearer(), system_prompt="SYSTEM-PROMPT-SECRET")
        ws.receive_json()
        ws.receive_json()
        ws.send_json({"type": "text", "text": "TYPED-SECRET"})
        ws.send_json(
            {"type": "tool_result", "tool_call_id": "c", "result": "RESULT-SECRET"}
        )
        ws.send_bytes(b"AUDIO-SECRET")
        ws.receive_bytes()
        ws.send_json({"type": "session.end"})
        _ended(ws)
    for secret in (
        KEY,
        "SYSTEM-PROMPT-SECRET",
        "TRANSCRIPT-SECRET",
        "TOOL-SECRET",
        "TYPED-SECRET",
        "RESULT-SECRET",
        "AUDIO-SECRET",
        "TERCES-OIDUA",
    ):
        assert secret not in caplog.text, secret
    assert "speech-to-speech session" in caplog.text


# --- GET /v1/speech-to-speech/capabilities -------------------------------------------


class TestCapabilitiesRoute:
    def test_reports_the_model_and_when_a_session_ends(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(routes_speech_to_speech.MAX_SECONDS_ENV, "300")
        response = client.get(CAPABILITIES_PATH, headers={"Authorization": _bearer()})
        assert response.status_code == 200, response.text
        body = response.json()
        assert (body["engine"], body["model"]) == (ENGINE, MODEL)
        assert [voice["voice_id"] for voice in body["voices"]] == [
            "tiffany",
            "matthew",
            "kiara",
        ]
        assert body["voices"][2]["other_locales"] == ["hi-IN"]
        assert body["input_sample_rates"] == [8000, 16000, 24000]
        assert body["max_session_seconds"] == 300
        assert body["max_concurrent_sessions"] == 20
        assert body["supports_interruption"] is True
        assert body["pricing"]["token_rates"]["input_per_1m"] == "4"
        assert body["text_token_rates"]["output_per_1m"] == "4"

    def test_names_a_model(self, client: TestClient, factory: MagicMock) -> None:
        response = client.get(
            CAPABILITIES_PATH,
            params={"model": "amazon.nova-2-sonic-v1:0"},
            headers={"Authorization": _bearer()},
        )
        assert response.status_code == 200, response.text
        assert factory.call_args.kwargs["model_name"] == "amazon.nova-2-sonic-v1:0"

    def test_describes_with_the_deployments_document_and_no_model_check(
        self, client: TestClient, factory: MagicMock
    ) -> None:
        # The voices and limits are the library's own; the model check would
        # need AWS credentials, which describing a model does not.
        response = client.get(CAPABILITIES_PATH, headers={"Authorization": _bearer()})
        assert response.status_code == 200, response.text
        config = factory.call_args.kwargs["config"]
        assert config.model_check.mode == "off"
        deployment = clients.deployment_models_config()
        assert deployment is not None and deployment.model_check.mode == "prune"
        assert config.speech_to_speech == deployment.speech_to_speech
        assert (config.allow, config.deny) == (deployment.allow, deployment.deny)

    def test_answers_without_aws_credentials(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Production holds no AWS credentials. The real factory builds the
        # Nova Sonic client, which reads credentials only to open a session,
        # so this makes no network call; the metadata lookup is off besides.
        pytest.importorskip("aws_sdk_bedrock_runtime")
        for name in (
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "AWS_PROFILE",
        ):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/nonexistent")
        monkeypatch.setenv("AWS_CONFIG_FILE", "/nonexistent")
        monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
        response = TestClient(create_app()).get(
            CAPABILITIES_PATH, headers={"Authorization": _bearer()}
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["model"] == "amazon.nova-2-5-sonic"
        assert len(body["voices"]) == 16

    def test_openai_realtime_is_described_from_the_library_catalog(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Library 4.7.0's real catalog through the response model. Unlike
        # Nova Sonic, the client will not build without a key, though it
        # sends nothing until a session opens.
        if not LIBRARY_HAS_OVERFLOW:
            pytest.skip("library 4.7.0")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        response = TestClient(create_app()).get(
            CAPABILITIES_PATH,
            params={"engine": "openai-realtime"},
            headers={"Authorization": _bearer()},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["engine"] == "openai-realtime"
        # Library 4.11.1: the engine's own default, never the configured
        # Nova Sonic model, which belongs to another engine.
        assert body["model"].startswith("gpt-realtime"), body["model"]
        assert body["voices"]
        assert "semantic" in body["turn_detection_modes"]
        assert body["supports_image_input"] is True
        assert body["idle_timeout_seconds"] is None
        assert body["context_overflow_modes"]

    def test_a_session_keeps_the_model_check(
        self, client: TestClient, factory: MagicMock
    ) -> None:
        with client.websocket_connect(
            SOCKET, headers={"Authorization": _bearer()}
        ) as ws:
            assert _start(ws)["type"] == "session.started"
            ws.send_json({"type": "session.end"})
        assert "config" not in factory.call_args.kwargs

    def test_a_denied_model_is_a_403(
        self, client: TestClient, factory: MagicMock
    ) -> None:
        factory.side_effect = AiModelDeniedError(
            "denied (models.json allow/deny).",
            engine=ENGINE,
            model=MODEL,
            reason="denied",
        )
        response = client.get(CAPABILITIES_PATH, headers={"Authorization": _bearer()})
        assert response.status_code == 403
        assert "allow/deny" in response.text

    @pytest.mark.parametrize(
        ("capabilities", "status"), [(["speech_to_speech"], 200), (["speech"], 403)]
    )
    def test_a_user_token_needs_the_capability(
        self, client: TestClient, capabilities: list[str], status: int
    ) -> None:
        token: str = _mint(client, capabilities)
        response = client.get(
            CAPABILITIES_PATH, headers={"Authorization": _bearer(token)}
        )
        assert response.status_code == status, response.text

    def test_the_route_is_pooled(self, client: TestClient, factory: MagicMock) -> None:
        for _ in range(2):
            client.get(CAPABILITIES_PATH, headers={"Authorization": _bearer()})
        assert factory.call_count == 1


def test_sockets_that_never_authenticate_are_counted_by_address(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(rate_limit.RATE_LIMIT_ENV, "2")
    monkeypatch.setattr(routes_speech_to_speech, "START_TIMEOUT_SECONDS", 0.05)
    closes: list[int] = []
    for _ in range(3):
        with _connect(client) as ws:
            closes.append(_refused(ws)[1])
    assert closes == [4408, 4408, 4429]


# --- Library 4.6.0: turn detection, images, idle warnings ------------------------
#
# CI runs the pinned library; a release that is not on PyPI yet runs in a local
# venv. Each feature is tested where the library has it, and its refusal where
# it does not.

LIBRARY_HAS_TURNS: bool = "turn_detection" in AISpeechSessionConfig.model_fields
needs_4_6 = pytest.mark.skipif(not LIBRARY_HAS_TURNS, reason="library 4.6.0")
before_4_6 = pytest.mark.skipif(LIBRARY_HAS_TURNS, reason="library before 4.6.0")
PNG: bytes = b"\x89PNG\r\n\x1a\n-fake"


def _capabilities_4_6(**overrides: Any) -> Any:
    return CAPABILITIES.model_copy(
        update={
            "native_input_sample_rates": [16000],
            "native_output_sample_rates": [24000],
            "turn_detection_modes": ["server", "manual"],
            "supports_image_input": True,
            "idle_timeout_seconds": 295,
            **overrides,
        }
    )


def _image_frame(data: str | None = None, mime_type: str = "image/png") -> dict:
    return {
        "type": "image",
        "data": data if data is not None else base64.b64encode(PNG).decode(),
        "mime_type": mime_type,
    }


def _refusal(frames: list[dict[str, Any]]) -> str:
    assert frames[-1]["reason"] == "error", frames
    return str(frames[-2]["code"])


@needs_4_6
class TestLibrary46:
    def test_capabilities_report_the_new_fields(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        fake._capabilities = _capabilities_4_6()
        body = client.get(
            CAPABILITIES_PATH, headers={"Authorization": _bearer()}
        ).json()
        assert body["native_input_sample_rates"] == [16000]
        assert body["native_output_sample_rates"] == [24000]
        assert body["turn_detection_modes"] == ["server", "manual"]
        assert body["supports_image_input"] is True
        assert body["idle_timeout_seconds"] == 295

    def test_a_manual_session_ends_turns_on_turn_end(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        fake._capabilities = _capabilities_4_6()
        with _connect(client, authorization=_bearer()) as ws:
            started = _start(ws, turn_detection="manual")
            assert started["turn_detection"] == "manual"
            ws.send_bytes(b"\x01\x00" * 160)
            ws.send_json({"type": "turn.end"})
            ws.send_json({"type": "session.end"})
            frames, close = _ended(ws)
        assert (frames[-1]["reason"], close) == ("client", 1000)
        assert fake.sessions[0].turns_ended == 1

    def test_the_default_mode_is_the_models_first(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        fake._capabilities = _capabilities_4_6()
        with _connect(client, authorization=_bearer()) as ws:
            assert _start(ws)["turn_detection"] == "server"
            ws.send_json({"type": "turn.end"})
            frames, close = _ended(ws)
        assert (_refusal(frames), close) == ("turn_end_unsupported", 4400)
        assert "manual" in frames[-2]["message"]

    def test_a_mode_the_model_lacks_is_refused(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        fake._capabilities = _capabilities_4_6()
        with _connect(client, authorization=_bearer()) as ws:
            error, close = _refused_after_start(ws, turn_detection="semantic")
        assert (error["code"], close) == ("invalid_session_config", 4400)

    def test_an_image_reaches_the_model(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        fake._capabilities = _capabilities_4_6()
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            ws.send_json(_image_frame())
            ws.send_json({"type": "session.end"})
            _, close = _ended(ws)
        assert close == 1000
        assert fake.sessions[0].images_in == [(PNG, "image/png")]

    @pytest.mark.parametrize(
        ("frame", "code"),
        [
            (_image_frame(data="not base64!"), "invalid_image"),
            (_image_frame(mime_type="text/plain"), "invalid_frame"),
        ],
    )
    def test_a_bad_image_is_refused(
        self, client: TestClient, fake: FakeSpeechClient, frame: dict, code: str
    ) -> None:
        fake._capabilities = _capabilities_4_6()
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            ws.send_json(frame)
            frames, close = _ended(ws)
        assert (_refusal(frames), close) == (code, 4400)
        assert fake.sessions[0].images_in == []

    def test_an_image_to_a_model_that_takes_none_is_refused(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        fake._capabilities = _capabilities_4_6(supports_image_input=False)
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            ws.send_json(_image_frame())
            frames, close = _ended(ws)
        assert (_refusal(frames), close) == ("image_input_unsupported", 4400)

    def test_a_quiet_session_is_warned_once_per_quiet_stretch(
        self,
        client: TestClient,
        fake: FakeSpeechClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(routes_speech_to_speech, "IDLE_POLL_SECONDS", 0.01)
        fake._capabilities = _capabilities_4_6(idle_timeout_seconds=100)
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            session = fake.sessions[0]
            session.quiet_seconds = 50.0  # past the warning at 40 s
            assert ws.receive_json() == {
                "type": "session.idle_warning",
                "seconds_remaining": 50,
            }
            session.quiet_seconds = 5.0  # the user spoke
            time.sleep(0.1)
            session.quiet_seconds = 45.0  # quiet again
            assert ws.receive_json()["seconds_remaining"] == 55
            ws.send_json({"type": "session.end"})
            frames, _ = _ended(ws)
        assert not [f for f in frames if f["type"] == "session.idle_warning"]

    def test_no_warning_without_an_idle_limit(
        self,
        client: TestClient,
        fake: FakeSpeechClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(routes_speech_to_speech, "IDLE_POLL_SECONDS", 0.01)
        fake._capabilities = _capabilities_4_6(idle_timeout_seconds=None)
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            fake.sessions[0].quiet_seconds = 10_000.0
            time.sleep(0.1)
            ws.send_json({"type": "session.end"})
            frames, _ = _ended(ws)
        assert not [f for f in frames if f["type"] == "session.idle_warning"]


@before_4_6
class TestBeforeLibrary46:
    def test_capabilities_leave_the_new_fields_empty(self, client: TestClient) -> None:
        body = client.get(
            CAPABILITIES_PATH, headers={"Authorization": _bearer()}
        ).json()
        assert body["turn_detection_modes"] is None
        assert body["native_input_sample_rates"] is None
        assert body["supports_image_input"] is False
        assert body["idle_timeout_seconds"] is None

    def test_turn_detection_is_refused(self, client: TestClient) -> None:
        with _connect(client, authorization=_bearer()) as ws:
            error, close = _refused_after_start(ws, turn_detection="manual")
        assert (error["code"], close) == ("invalid_session_config", 4400)

    @pytest.mark.parametrize(
        ("frame", "code"),
        [
            ({"type": "turn.end"}, "turn_end_unsupported"),
            (_image_frame(), "image_input_unsupported"),
        ],
    )
    def test_the_new_frames_are_refused(
        self, client: TestClient, frame: dict, code: str
    ) -> None:
        with _connect(client, authorization=_bearer()) as ws:
            assert _start(ws)["turn_detection"] is None
            ws.send_json(frame)
            frames, close = _ended(ws)
        assert (_refusal(frames), close) == (code, 4400)


def _refused_after_start(
    ws: WebSocketTestSession, **fields: Any
) -> tuple[dict[str, Any], int]:
    """The error frame and close code of a session.start that is refused."""
    ws.send_json({"type": "session.start", **fields})
    return _refused(ws)


# --- Library 4.7.0: engines, context overflow, more usage --------------------------

LIBRARY_HAS_OVERFLOW: bool = "context_overflow" in AISpeechSessionConfig.model_fields
needs_4_7 = pytest.mark.skipif(not LIBRARY_HAS_OVERFLOW, reason="library 4.7.0")
before_4_7 = pytest.mark.skipif(LIBRARY_HAS_OVERFLOW, reason="library before 4.7.0")


class TestEngineChoice:
    def test_a_session_names_its_engine(
        self, client: TestClient, factory: MagicMock
    ) -> None:
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws, engine=" OpenAI-Realtime ")
            ws.send_json({"type": "session.end"})
            _ended(ws)
        assert factory.call_args.kwargs["speech_to_speech_engine"] == "openai-realtime"

    def test_capabilities_name_their_engine(
        self, client: TestClient, factory: MagicMock
    ) -> None:
        response = client.get(
            CAPABILITIES_PATH,
            params={"engine": "openai-realtime"},
            headers={"Authorization": _bearer()},
        )
        assert response.status_code == 200
        assert factory.call_args.kwargs["speech_to_speech_engine"] == "openai-realtime"

    def test_each_engine_gets_its_own_client(
        self, client: TestClient, factory: MagicMock
    ) -> None:
        for engine in (None, "openai-realtime", "openai-realtime"):
            client.get(
                CAPABILITIES_PATH,
                params={"engine": engine} if engine else {},
                headers={"Authorization": _bearer()},
            )
        assert [
            call.kwargs["speech_to_speech_engine"] for call in factory.call_args_list
        ] == [None, "openai-realtime"]

    def test_without_an_engine_the_deployments_applies(
        self, client: TestClient, factory: MagicMock
    ) -> None:
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            ws.send_json({"type": "session.end"})
            _ended(ws)
        assert factory.call_args.kwargs["speech_to_speech_engine"] is None


@needs_4_7
class TestLibrary47:
    def test_capabilities_report_the_overflow_modes(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        fake._capabilities = CAPABILITIES.model_copy(
            update={"context_overflow_modes": ["truncate", "error"]}
        )
        body = client.get(
            CAPABILITIES_PATH, headers={"Authorization": _bearer()}
        ).json()
        assert body["context_overflow_modes"] == ["truncate", "error"]

    def test_a_session_chooses_what_a_full_context_does(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        fake._capabilities = CAPABILITIES.model_copy(
            update={"context_overflow_modes": ["truncate", "error"]}
        )
        with _connect(client, authorization=_bearer()) as ws:
            assert _start(ws, context_overflow="error")["context_overflow"] == "error"
            ws.send_json({"type": "session.end"})
            _ended(ws)
        assert fake.sessions[0].config.context_overflow == "error"

    def test_an_engine_the_deployment_has_no_key_for_is_a_503(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The client named a real engine; the deployment lacks its key. The
        # real factory refuses to build it, before any network call.
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        app_client = TestClient(create_app())
        with _connect(app_client, authorization=_bearer()) as ws:
            error, close = _refused_after_start(ws, engine="openai-realtime")
        assert (error["code"], close) == ("provider_not_configured", 1011)
        assert "OPENAI_API_KEY" in error["message"]
        response = app_client.get(
            CAPABILITIES_PATH,
            params={"engine": "openai-realtime"},
            headers={"Authorization": _bearer()},
        )
        assert response.status_code == 503
        assert response.json()["error"] == "provider_not_configured"
        assert response.json()["engine"] == "openai-realtime"

    def test_the_new_usage_counts_reach_the_client(
        self, client: TestClient, fake: FakeSpeechClient
    ) -> None:
        usage: AISpeechUsage = AISpeechUsage(
            input_speech_tokens=10,
            input_text_tokens=50,
            input_image_tokens=258,
            cached_input_text_tokens=40,
            transcription_audio_seconds=2.5,
        )
        fake.script.on_open = [AISpeechUsageEvent(usage=usage)]
        with _connect(client, authorization=_bearer()) as ws:
            _start(ws)
            frame: dict[str, Any] = ws.receive_json()
            ws.send_json({"type": "session.end"})
            _ended(ws)
        assert frame["type"] == "usage"
        assert frame["input_image_tokens"] == 258
        assert frame["cached_input_text_tokens"] == 40
        assert frame["transcription_audio_seconds"] == 2.5


@before_4_7
class TestBeforeLibrary47:
    def test_context_overflow_is_refused(self, client: TestClient) -> None:
        with _connect(client, authorization=_bearer()) as ws:
            error, close = _refused_after_start(ws, context_overflow="truncate")
        assert (error["code"], close) == ("invalid_session_config", 4400)

    def test_capabilities_leave_the_overflow_modes_empty(
        self, client: TestClient
    ) -> None:
        body = client.get(
            CAPABILITIES_PATH, headers={"Authorization": _bearer()}
        ).json()
        assert body["context_overflow_modes"] is None

    def test_a_started_session_reports_no_overflow_mode(
        self, client: TestClient
    ) -> None:
        with _connect(client, authorization=_bearer()) as ws:
            assert _start(ws)["context_overflow"] is None
            ws.send_json({"type": "session.end"})
            _ended(ws)
