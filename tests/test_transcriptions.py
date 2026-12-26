# tests/test_transcriptions.py

"""
POST /v1/transcriptions and GET /v1/transcriptions/engines on the service's
own keys. The library call is replaced; what it does with the audio is the
library's own suite's concern. Profile keys are covered in
test_model_profiles.py.
"""

import base64
from typing import Any
from unittest.mock import patch

import pytest
from ai_api_unified import (
    AiFallbackReason,
    AISpeechToTextAttempt,
    AiSpeechToTextFallbackError,
    AiSpeechToTextInputError,
    AISpeechToTextResult,
)
from fastapi.testclient import TestClient

from ai_api_unified_http import rate_limit
from ai_api_unified_http.app import create_app
from ai_api_unified_http.auth import API_KEYS_ENV
from ai_api_unified_http.request_limits import MEDIA_PATHS

KEY: str = "stt-caller-key"
AUDIO: bytes = b"\x1a\x45\xdf\xa3webm"
PATCH_TARGET: str = "ai_api_unified_http.routes_v1.aspeech_to_text_with_fallback"


@pytest.fixture(autouse=True)
def clean() -> None:
    rate_limit.reset_counter()
    yield
    rate_limit.reset_counter()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv(API_KEYS_ENV, f"stt:{KEY}")
    return TestClient(create_app(), headers={"Authorization": f"Bearer {KEY}"})


def _body(**overrides: Any) -> dict[str, Any]:
    return {
        "audio_base64": base64.b64encode(AUDIO).decode(),
        "mime_type": "audio/webm;codecs=opus",
        **overrides,
    }


def test_engines_without_a_profile_lists_every_engine(client: TestClient) -> None:
    response = client.get("/v1/transcriptions/engines")
    assert response.status_code == 200, response.text
    assert response.json() == {
        "engines": ["openai", "google"],
        "available": ["openai", "google"],
    }


def test_a_transcript_names_the_engine_and_the_failed_attempts(
    client: TestClient,
) -> None:
    seen: dict[str, Any] = {}

    async def transcribe(audio: bytes, mime: str, candidates: Any, **kw: Any):
        seen.update(audio=audio, mime=mime, candidates=list(candidates), **kw)
        return AISpeechToTextResult(
            text="open the pull request",
            engine="google",
            model="gemini-3.5-flash-lite",
            audio_input_tokens=94,
            input_tokens=139,
            output_tokens=11,
            attempts=[
                AISpeechToTextAttempt(
                    engine="openai",
                    model="gpt-transcribe",
                    error_type="AiProviderRequestError",
                    message="AuthenticationError status=401",
                    status_code=401,
                    fallback_reason="auth_rejected",
                )
            ],
        )

    with patch(PATCH_TARGET, side_effect=transcribe):
        response = client.post("/v1/transcriptions", json=_body(language="en-US"))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["text"] == "open the pull request"
    assert (body["engine"], body["model"]) == ("google", "gemini-3.5-flash-lite")
    assert body["attempts"][0]["fallback_reason"] == "auth_rejected"
    assert body["audio_input_tokens"] == 94
    assert seen["audio"] == AUDIO
    assert seen["mime"] == "audio/webm;codecs=opus"
    assert seen["language"] == "en-US"
    # The service's own keys: no per-call key.
    assert [(c.engine, c.api_key) for c in seen["candidates"]] == [
        ("openai", None),
        ("google", None),
    ]


def test_the_requested_order_is_kept(client: TestClient) -> None:
    seen: dict[str, Any] = {}

    async def transcribe(audio: bytes, mime: str, candidates: Any, **kw: Any):
        seen["engines"] = [c.engine for c in candidates]
        return AISpeechToTextResult(text="x", engine="google", model="m")

    with patch(PATCH_TARGET, side_effect=transcribe):
        response = client.post(
            "/v1/transcriptions", json=_body(engines=["Google", "openai", "google"])
        )
    assert response.status_code == 200, response.text
    assert seen["engines"] == ["google", "openai"]


def test_each_engine_takes_its_own_model(client: TestClient) -> None:
    seen: dict[str, Any] = {}

    async def transcribe(audio: bytes, mime: str, candidates: Any, **kw: Any):
        seen["candidates"] = [(c.engine, c.model) for c in candidates]
        seen["options"] = kw
        return AISpeechToTextResult(text="x", engine="openai", model="gpt-transcribe")

    with patch(PATCH_TARGET, side_effect=transcribe):
        response = client.post(
            "/v1/transcriptions", json=_body(models={"OpenAI": "gpt-transcribe"})
        )
    assert response.status_code == 200, response.text
    assert seen["candidates"] == [("openai", "gpt-transcribe"), ("google", None)]
    # With none named, the library's own fallback reasons apply.
    assert "fallback_reasons" not in seen["options"]


def test_a_model_for_an_engine_not_tried_is_refused(client: TestClient) -> None:
    with patch(PATCH_TARGET) as transcribe:
        response = client.post(
            "/v1/transcriptions",
            json=_body(engines=["openai"], models={"google": "gemini-4-neon"}),
        )
    assert response.status_code == 400
    assert "does not try" in response.json()["detail"]
    transcribe.assert_not_called()


def test_the_request_says_which_failures_move_on(client: TestClient) -> None:
    seen: dict[str, Any] = {}

    async def transcribe(audio: bytes, mime: str, candidates: Any, **kw: Any):
        seen.update(kw)
        return AISpeechToTextResult(text="x", engine="openai", model="m")

    with patch(PATCH_TARGET, side_effect=transcribe):
        response = client.post(
            "/v1/transcriptions", json=_body(fallback_reasons=["timeout"])
        )
    assert response.status_code == 200, response.text
    assert seen["fallback_reasons"] == frozenset({AiFallbackReason.TIMEOUT})
    assert (
        client.post(
            "/v1/transcriptions", json=_body(fallback_reasons=["boredom"])
        ).status_code
        == 422
    )


@pytest.mark.parametrize(
    ("overrides", "str_detail"),
    [
        ({"engines": ["azure"]}, "cannot transcribe"),
        ({"audio_base64": "not base64!"}, "not valid base64"),
    ],
)
def test_bad_requests_are_refused_before_any_call(
    client: TestClient, overrides: dict[str, Any], str_detail: str
) -> None:
    with patch(PATCH_TARGET) as transcribe:
        response = client.post("/v1/transcriptions", json=_body(**overrides))
    assert response.status_code == 400
    assert str_detail in response.text
    assert not transcribe.called


def test_audio_the_library_refuses_is_a_400(client: TestClient) -> None:
    with patch(
        PATCH_TARGET, side_effect=AiSpeechToTextInputError("The audio is empty.")
    ):
        response = client.post("/v1/transcriptions", json=_body())
    assert response.status_code == 400
    assert "The audio is empty." in response.text


def test_every_engine_failing_is_a_502_naming_each(client: TestClient) -> None:
    attempts = [
        AISpeechToTextAttempt(
            engine=engine, model="m", error_type="AiProviderRequestError", message="x"
        )
        for engine in ("openai", "google")
    ]
    with patch(PATCH_TARGET, side_effect=AiSpeechToTextFallbackError(attempts)):
        response = client.post("/v1/transcriptions", json=_body())
    assert response.status_code == 502
    assert "openai/m" in response.text and "google/m" in response.text


def test_the_route_takes_the_media_body_limit() -> None:
    assert "/v1/transcriptions" in MEDIA_PATHS
