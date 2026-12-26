# tests/test_error_text.py

"""
Provider error text never carries a key out of the service (3.0.0).

Every caller shares the service's provider keys, and a provider's message can
quote the key a call used: OpenAI's 401 does, with its middle starred out.
Completions already answered a refused key in the service's own words; video
jobs, transcription, batch results and stream errors passed the provider's
text through. Every error body is now cleaned where it is built, and those
paths clean their own text.
"""

import base64
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from ai_api_unified import (
    AiFallbackReason,
    AiProviderRequestError,
    AISpeechToTextAttempt,
    AiSpeechToTextFallbackError,
    AISpeechToTextResult,
)
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from video_fake import properties as video_properties

from ai_api_unified_http import artifacts
from ai_api_unified_http.app import create_app
from ai_api_unified_http.auth import API_KEYS_ENV
from ai_api_unified_http.errors import (
    REDACTED,
    public_attempt_message,
    public_error_text,
    scrub_secrets,
)
from ai_api_unified_http.jobs import run_video_job
from ai_api_unified_http.streaming import stream_error_detail

# A key in the process environment, of a shape no pattern knows.
ENV_KEY_NAME: str = "VOYAGE_API_KEY"
ENV_KEY: str = "pa-voyage-1234567890-secret"
OPENAI_401: str = (
    "Incorrect API key provided: sk-proj-************************abcd. You can "
    "find your API key at https://platform.openai.com/account/api-keys."
)
REFUSED: str = "The provider refused the credentials."
CALLER_KEY: str = "error-text-caller-key"


@pytest.fixture(autouse=True)
def env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_KEY_NAME, ENV_KEY)


def _assert_clean(text: str | None) -> None:
    assert text is not None
    assert ENV_KEY not in text
    assert "sk-proj" not in text


class TestScrub:
    @pytest.mark.parametrize(
        "text",
        [
            OPENAI_401,
            "sk-ant-api03-abcdefghijklmnop rejected",
            "key=AIzaSyA1234567890abcdefghijklmnop",
            "token ya29.a0AfH6SMBx-abc_def",
            "AKIAIOSFODNN7EXAMPLE is not authorized",
            "Authorization: Bearer eyJhbGciOi.payload.sig",
            f"voyage said: {ENV_KEY} is invalid",
        ],
    )
    def test_key_shaped_text_and_configured_keys_are_masked(self, text: str) -> None:
        cleaned: str = scrub_secrets(text)
        assert REDACTED in cleaned
        _assert_clean(cleaned)
        assert "AKIAIOSFODNN7EXAMPLE" not in cleaned
        assert "AIzaSy" not in cleaned
        assert "eyJhbGciOi" not in cleaned

    @pytest.mark.parametrize(
        "text",
        [
            "model claude-sonnet-5-5 not found",
            "ask-me-anything is not a model",
            "rate limited, retry in 20s",
            "",
        ],
    )
    def test_ordinary_text_is_left_alone(self, text: str) -> None:
        assert scrub_secrets(text) == text

    def test_a_refused_key_anywhere_in_the_chain_is_described_not_quoted(
        self,
    ) -> None:
        cause = AiProviderRequestError(
            OPENAI_401, status_code=401, provider_engine="openai"
        )
        try:
            try:
                raise cause
            except AiProviderRequestError as inner:
                raise RuntimeError(f"video failed: {OPENAI_401}") from inner
        except RuntimeError as error:
            assert public_error_text(error) == REFUSED

    def test_an_attempt_with_a_credential_reason_gets_the_fixed_sentence(
        self,
    ) -> None:
        assert (
            public_attempt_message(OPENAI_401, AiFallbackReason.AUTH_REJECTED.value)
            == REFUSED
        )
        assert public_attempt_message("overloaded", "server_error") == "overloaded"

    @pytest.mark.parametrize("status", [401, 403])
    def test_an_auth_status_with_no_reason_gets_the_fixed_sentence(
        self, status: int
    ) -> None:
        assert public_attempt_message(OPENAI_401, None, status) == REFUSED

    def test_a_non_auth_status_with_no_reason_is_scrubbed(self) -> None:
        cleaned: str = public_attempt_message(f"503 for {ENV_KEY}", None, 503)
        assert cleaned.startswith("503 for")
        _assert_clean(cleaned)


class TestEverySecretSetting:
    """Every key or secret setting is masked by value, not only `*_API_KEY`."""

    def test_an_azure_key_is_masked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        azure: str = "0123456789abcdef0123456789abcdef"
        monkeypatch.setenv("AZURE_CONTENT_SAFETY_KEY", azure)
        assert azure not in scrub_secrets(f"401 for key {azure}")

    def test_the_services_own_keys_are_masked_and_labels_kept(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(
            API_KEYS_ENV, "webapp:client-key-one-1234,client-key-two-5678"
        )
        monkeypatch.setenv(
            "HTTP_USER_TOKEN_SECRETS", "new-secret-abcdefgh,old-secret-ijklmnop"
        )
        cleaned: str = scrub_secrets(
            "webapp sent client-key-one-1234 and client-key-two-5678; "
            "secrets new-secret-abcdefgh old-secret-ijklmnop"
        )
        for secret in (
            "client-key-one-1234",
            "client-key-two-5678",
            "new-secret-abcdefgh",
            "old-secret-ijklmnop",
        ):
            assert secret not in cleaned
        assert cleaned.startswith("webapp sent")


def test_every_error_body_is_cleaned() -> None:
    app: FastAPI = create_app()

    def refuse() -> None:
        raise HTTPException(status_code=502, detail=f"upstream said {ENV_KEY}")

    app.add_api_route("/v1/test-leak", refuse, methods=["GET"])
    with patch.dict("os.environ", {API_KEYS_ENV: f"t:{CALLER_KEY}"}):
        response = TestClient(
            app, headers={"Authorization": f"Bearer {CALLER_KEY}"}
        ).get("/v1/test-leak")
    assert response.status_code == 502
    _assert_clean(response.json()["detail"])


def test_a_stream_error_is_cleaned() -> None:
    error = AiProviderRequestError(
        f"bad gateway, key {ENV_KEY}", status_code=502, provider_engine="claude"
    )
    _assert_clean(stream_error_detail(error, "The stream"))


class TestVideoJob:
    @pytest.fixture
    def store(self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
        monkeypatch.setenv(artifacts.ARTIFACT_DIR_ENV, str(tmp_path))
        return tmp_path

    def _run(self, client: MagicMock) -> artifacts.JobRecord:
        record = artifacts.JobRecord(job_id=artifacts.new_id())
        artifacts.write_job("first", record)
        run_video_job("first", record, client, "a sunset", video_properties())
        return artifacts.read_job("first", record.job_id)

    def test_a_refused_key_is_stored_in_the_services_words(self, store: Any) -> None:
        client = MagicMock()
        client.submit_video_generation = MagicMock(
            side_effect=AiProviderRequestError(
                OPENAI_401, status_code=401, provider_engine="openai"
            )
        )
        final = self._run(client)
        assert final.status == "failed"
        assert final.error == REFUSED

    def test_any_other_failure_is_stored_cleaned(self, store: Any) -> None:
        client = MagicMock()
        client.submit_video_generation = MagicMock(
            side_effect=RuntimeError(f"veo rejected {ENV_KEY}")
        )
        final = self._run(client)
        _assert_clean(final.error)
        assert "veo rejected" in (final.error or "")

    def test_an_error_stored_before_the_upgrade_is_cleaned_on_the_way_out(
        self, store: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(API_KEYS_ENV, f"first:{CALLER_KEY}")
        record = artifacts.JobRecord(
            job_id=artifacts.new_id(), status="failed", error=f"veo said {ENV_KEY}"
        )
        artifacts.write_job("first", record)
        http = TestClient(
            create_app(), headers={"Authorization": f"Bearer {CALLER_KEY}"}
        )
        polled = http.get(f"/v1/videos/{record.job_id}")
        assert polled.status_code == 200, polled.text
        _assert_clean(polled.json()["error"])
        streamed = http.get(f"/v1/videos/{record.job_id}/events")
        assert "veo said" in streamed.text
        _assert_clean(streamed.text)

    def test_a_failure_the_provider_reports_is_stored_cleaned(self, store: Any) -> None:
        job = SimpleNamespace(
            status=SimpleNamespace(value="failed"), error_message=OPENAI_401
        )
        client = MagicMock()
        client.submit_video_generation = MagicMock(return_value=job)
        _assert_clean(self._run(client).error)


class TestTranscription:
    PATCH_TARGET: str = "ai_api_unified_http.routes_v1.aspeech_to_text_with_fallback"

    @pytest.fixture
    def client(self, monkeypatch: pytest.MonkeyPatch) -> TestClient:
        monkeypatch.setenv(API_KEYS_ENV, f"stt:{CALLER_KEY}")
        return TestClient(
            create_app(), headers={"Authorization": f"Bearer {CALLER_KEY}"}
        )

    def _body(self) -> dict[str, Any]:
        return {
            "audio_base64": base64.b64encode(b"\x1a\x45\xdf\xa3webm").decode(),
            "mime_type": "audio/webm;codecs=opus",
        }

    def _attempts(self) -> list[AISpeechToTextAttempt]:
        return [
            AISpeechToTextAttempt(
                engine="openai",
                model="gpt-transcribe",
                error_type="AiProviderRequestError",
                message=OPENAI_401,
                status_code=401,
                fallback_reason=None,
            ),
            AISpeechToTextAttempt(
                engine="google",
                model="gemini-3.5-flash-lite",
                error_type="AiProviderRequestError",
                message=f"upstream 503 for {ENV_KEY}",
                status_code=503,
                fallback_reason="server_error",
            ),
        ]

    def test_every_engine_failing_is_a_clean_502(self, client: TestClient) -> None:
        async def transcribe(*_: Any, **__: Any) -> Any:
            raise AiSpeechToTextFallbackError(self._attempts())

        with patch(self.PATCH_TARGET, side_effect=transcribe):
            response = client.post("/v1/transcriptions", json=self._body())
        assert response.status_code == 502
        detail: str = response.json()["detail"]
        _assert_clean(detail)
        assert REFUSED in detail
        assert "upstream 503" in detail

    def test_a_failed_attempt_in_a_success_is_clean(self, client: TestClient) -> None:
        async def transcribe(*_: Any, **__: Any) -> Any:
            return AISpeechToTextResult(
                text="hi", engine="google", model="m", attempts=self._attempts()
            )

        with patch(self.PATCH_TARGET, side_effect=transcribe):
            response = client.post("/v1/transcriptions", json=self._body())
        assert response.status_code == 200, response.text
        messages: list[str] = [a["message"] for a in response.json()["attempts"]]
        assert messages[0] == REFUSED
        _assert_clean(messages[1])
