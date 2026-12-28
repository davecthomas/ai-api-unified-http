# tests/test_voice_models.py

"""
Choosing a speech model, through the real library and with no network call.

Library 4.14.0 builds the openai voice client for a named model without
calling OpenAI, once the model check is off. A model the engine does not
list is the caller's 400; one the allow/deny lists refuse is a 403; one
`voice.model` names wrongly is the deployment's 503.
"""

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from ai_api_unified.ai_models_config import clear_models_config_cache
from ai_api_unified.ai_provider_exceptions import (
    AiProviderConfigurationError,
    AiProviderConfigurationValueError,
)
from fastapi.testclient import TestClient

from ai_api_unified_http import clients, cost
from ai_api_unified_http.profiles import ProfileCredentialError
from ai_api_unified_http.routes_v1 import _voice_model_info

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
VOICES: str = "/v1/voices"


@pytest.fixture
def models_document(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Install the shipped configuration, changed, with no model check.

    The check would call the provider; off, building a client sends nothing.
    """

    def install(**changes: Any) -> None:
        document: dict[str, Any] = json.loads(
            (REPO_ROOT / "config" / "models.json").read_text()
        )
        document["model_check"]["mode"] = "off"
        document.update(changes)
        monkeypatch.setenv(cost.MODELS_CONFIG_ENV, json.dumps(document))
        clear_models_config_cache()

    monkeypatch.setenv("OPENAI_API_KEY", "placeholder-not-a-key")
    install()
    return install


@pytest.fixture(autouse=True)
def empty_pools() -> Iterator[None]:
    clients.reset_pools()
    yield
    clients.reset_pools()
    clear_models_config_cache()


def test_the_catalogue_reports_openais_five_models(
    client: TestClient, models_document: Callable[..., None]
) -> None:
    response = client.get(VOICES)
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    by_name: dict[str, Any] = {m["name"]: m for m in body["models"]}
    assert set(by_name) == {
        "gpt-realtime-2.1-mini",
        "gpt-realtime-2.1",
        "tts-1-hd",
        "tts-1",
        "gpt-4o-mini-tts",
    }
    assert body["model"] == body["default_model"] == "gpt-realtime-2.1-mini"
    realtime: dict[str, Any] = by_name["gpt-realtime-2.1-mini"]["capabilities"]
    assert realtime["supports_emotion_control"]
    assert realtime["max_speaking_rate"] == 1.5
    assert by_name["tts-1-hd"]["capabilities"]["max_speaking_rate"] == 4.0
    assert not by_name["tts-1"]["capabilities"]["supports_emotion_control"]


def test_the_default_model_has_its_own_voices_and_formats(
    client: TestClient, models_document: Callable[..., None]
) -> None:
    body: dict[str, Any] = client.get(VOICES).json()
    voices: set[str] = {v["voice_id"] for v in body["voices"]}
    assert "marin" in voices and "nova" not in voices
    assert body["default_audio_format"] == "wav_linear16_24000"
    older: dict[str, Any] = client.get(VOICES, params={"model": "tts-1-hd"}).json()
    assert "nova" in {v["voice_id"] for v in older["voices"]}


def test_a_realtime_rate_over_its_limit_is_the_callers_400(
    client: TestClient, models_document: Callable[..., None]
) -> None:
    # The library would refuse it with a ValueError; the gateway answers
    # first, from the capabilities the model reports.
    response = client.post("/v1/speech", json={"text": "hi", "speaking_rate": 2.0})
    assert response.status_code == 400, response.text
    detail: str = response.json()["detail"]
    assert "gpt-realtime-2.1-mini" in detail and "speaking_rate" in detail


def test_a_named_model_gets_its_own_client(
    client: TestClient, models_document: Callable[..., None]
) -> None:
    response = client.get(VOICES, params={"model": "gpt-4o-mini-tts"})
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    assert body["model"] == "gpt-4o-mini-tts"
    assert body["default_model"] == "gpt-realtime-2.1-mini"
    assert body["capabilities"]["supports_emotion_control"] is True
    # Never one client whose model is switched under a request sharing it.
    assert clients.get_voice_client("gpt-4o-mini-tts") is not clients.get_voice_client()


def test_a_model_the_engine_does_not_list_is_the_callers_400(
    client: TestClient, models_document: Callable[..., None]
) -> None:
    response = client.post("/v1/speech", json={"text": "hi", "model": "tts-9"})
    assert response.status_code == 400, response.text
    assert "tts-9" in response.json()["detail"]


def test_a_denied_model_is_a_403(
    client: TestClient, models_document: Callable[..., None]
) -> None:
    models_document(deny=["openai:tts-1"])
    response = client.get(VOICES, params={"model": "tts-1"})
    assert response.status_code == 403, response.text
    assert "tts-1" in response.json()["detail"]
    # The default is not denied, so the catalogue still answers.
    assert client.get(VOICES).status_code == 200


def test_a_wrong_voice_model_setting_is_the_deployments_503(
    client: TestClient, models_document: Callable[..., None]
) -> None:
    models_document(voice={"engine": "openai", "model": "tts-9"})
    response = client.get(VOICES)
    assert response.status_code == 503, response.text
    assert response.json()["error"] == "provider_not_configured"


def _scope() -> MagicMock:
    """A model profile scope with just what the pool key and refusal read."""
    scope: MagicMock = MagicMock()
    scope.issuer = "tests"
    scope.content_hash = "hash"
    scope.credential_id = "cred"
    scope.profile_id = "user-42"
    return scope


def test_under_a_profile_a_named_model_is_still_the_callers() -> None:
    def build() -> Any:
        raise AiProviderConfigurationError("Voice engine 'openai' has no 'tts-9'.")

    with pytest.raises(AiProviderConfigurationError):
        clients._get_profile_client(
            _scope(), "voice", "openai", "tts-9", build, model_named=True
        )


def test_under_a_profile_its_own_voice_model_is_the_profiles() -> None:
    def build() -> Any:
        raise AiProviderConfigurationValueError("voice.model 'tts-9' is unknown.")

    with pytest.raises(ProfileCredentialError):
        clients._get_profile_client(
            _scope(), "voice", "openai", None, build, model_named=False
        )


class TestEngineChoice:
    """From 3.6.0 a request names its voice engine."""

    def test_a_named_engine_is_used_in_place_of_the_deployments(
        self, client: TestClient, models_document: Callable[..., None]
    ) -> None:
        # The deployment's own voice model belongs to its own engine.
        models_document(voice={"engine": "elevenlabs", "model": "eleven_v3"})
        response = client.get(VOICES, params={"engine": "openai"})
        assert response.status_code == 200, response.text
        body: dict[str, Any] = response.json()
        assert body["engine"] == "openai"
        assert body["model"] == "gpt-realtime-2.1-mini"

    @pytest.mark.parametrize("method", ["GET", "POST"])
    def test_an_unknown_engine_is_the_callers_400(
        self, client: TestClient, models_document: Callable[..., None], method: str
    ) -> None:
        response = (
            client.get(VOICES, params={"engine": "nope"})
            if method == "GET"
            else client.post("/v1/speech", json={"text": "hi", "engine": "nope"})
        )
        assert response.status_code == 400, response.text
        assert "nope" in response.json()["detail"]

    def test_an_engine_with_no_key_here_is_a_503(
        self,
        client: TestClient,
        models_document: Callable[..., None],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("ELEVEN_LABS_API_KEY", raising=False)
        monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
        response = client.get(VOICES, params={"engine": "elevenlabs"})
        assert response.status_code == 503, response.text
        assert response.json()["error"] == "provider_not_configured"


def test_each_model_says_what_it_costs_in_its_own_unit(
    client: TestClient, models_document: Callable[..., None]
) -> None:
    body: dict[str, Any] = client.get(VOICES).json()
    prices: dict[str, Any] = {m["name"]: m["pricing"] for m in body["models"]}
    assert prices["tts-1"]["unit"] == "character"
    assert prices["tts-1"]["per_1m_characters_usd"] == "15.00"
    assert prices["tts-1"]["token_rates"] is None
    assert prices["gpt-realtime-2.1-mini"]["unit"] == "token"
    assert prices["gpt-realtime-2.1-mini"]["token_rates"]["output_per_1m"] == "20.00"


def test_a_model_with_no_price_on_record_says_null() -> None:
    assert _voice_model_info(SimpleNamespace(name="openai_hd")).pricing is None
