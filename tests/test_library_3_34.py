# tests/test_library_3_34.py

"""
What library 3.34.0 adds, driven through the routes.

The Bedrock and Gemini tests build the library's real engines through the
client pool and replace only the network: the boto3 runtime client and the
startup model check. A mocked engine would pass with no Bedrock extra
installed and no async support in the library.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from ai_api_unified.ai_bedrock_base import AIBedrockBase
from ai_api_unified.ai_models_config import clear_models_config_cache
from ai_api_unified.ai_provider_exceptions import AiProviderRequestError
from fastapi.testclient import TestClient
from google.genai import errors as gerr

from ai_api_unified_http import clients, cost
from ai_api_unified_http.profiles import ProfileCredentialError

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
BEDROCK_MODEL: str = "amazon.nova-lite-v1:0"
UNLISTED_GEMINI_MODEL: str = "gemini-not-in-the-catalog"


@pytest.fixture(autouse=True)
def no_model_check(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The shipped configuration with the model check off, and empty pools."""
    document: dict[str, Any] = json.loads(
        (REPO_ROOT / "config" / "models.json").read_text()
    )
    document["model_check"]["mode"] = "off"
    monkeypatch.setenv(cost.MODELS_CONFIG_ENV, json.dumps(document))
    clear_models_config_cache()
    clients.reset_pools()
    yield
    clients.reset_pools()
    clear_models_config_cache()


@pytest.fixture
def runtime() -> Iterator[tuple[MagicMock, MagicMock]]:
    """The fake boto3 runtime client, and the patch that hands it out."""
    fake = MagicMock()
    fake.converse.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "hello"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5},
    }
    with patch.object(
        AIBedrockBase, "_create_runtime_client", return_value=fake
    ) as create:
        yield fake, create


def _read_timeouts(create: MagicMock) -> list[float]:
    """The read timeout of each runtime client built for a call's timeout."""
    return [
        call.kwargs["config"].read_timeout
        for call in create.call_args_list
        if call.kwargs.get("config") is not None
    ]


class TestBedrock:
    def test_a_completion_is_served_with_its_timeout(
        self, client: TestClient, runtime: tuple[MagicMock, MagicMock]
    ) -> None:
        fake, create = runtime
        response = client.post(
            "/v1/completions",
            json={
                "engine": "bedrock",
                "model": BEDROCK_MODEL,
                "prompt": "hi",
                "request_timeout_seconds": 5,
            },
        )
        assert response.status_code == 200, response.text
        assert response.json()["text"] == "hello"
        assert response.json()["model"] == BEDROCK_MODEL
        fake.converse.assert_called_once()
        assert _read_timeouts(create) == [5.0]

    def test_a_conversation_turn_is_served_with_its_timeout(
        self, client: TestClient, runtime: tuple[MagicMock, MagicMock]
    ) -> None:
        fake, create = runtime
        response = client.post(
            "/v1/conversations/turn",
            json={
                "engine": "bedrock",
                "model": BEDROCK_MODEL,
                "system_prompt": "be terse",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [],
                "request_timeout_seconds": 7,
            },
        )
        assert response.status_code == 200, response.text
        fake.converse.assert_called_once()
        assert _read_timeouts(create) == [7.0]


@pytest.fixture
def gemini_sdk(monkeypatch: pytest.MonkeyPatch) -> Iterator[MagicMock]:
    """The fake google-genai client the Gemini engine builds."""
    monkeypatch.setenv("GOOGLE_GEMINI_API_KEY", "test-key")
    fake = MagicMock()
    with patch("google.genai.Client", return_value=fake):
        yield fake


def _gemini_error(code: int) -> gerr.ClientError:
    return gerr.ClientError(code, {"error": {"code": code, "message": "refused"}})


def _profile_scope() -> MagicMock:
    """A model profile with a Gemini key, the model check off and no chain."""
    scope = MagicMock(
        issuer="tests",
        content_hash="hash",
        credential_id="credential",
        profile_id="profile",
        factory_config={
            "completions": {"engine": "google-gemini"},
            "model_check": {"mode": "off"},
        },
        api_keys={"google": "profile-key"},
    )
    scope.model_for.return_value = UNLISTED_GEMINI_MODEL
    scope.fallback_chain.return_value = []
    scope.credential_ref_for.return_value = "gemini-key"
    return scope


class TestUnlistedGeminiModel:
    def test_the_client_keeps_the_requested_model(self, gemini_sdk: MagicMock) -> None:
        built: Any = clients.get_completions_client(
            "google-gemini", UNLISTED_GEMINI_MODEL
        )
        assert built.model_name == UNLISTED_GEMINI_MODEL
        gemini_sdk.models.get.assert_called_once_with(model=UNLISTED_GEMINI_MODEL)

    def test_a_model_gemini_does_not_serve_is_a_400(
        self, client: TestClient, gemini_sdk: MagicMock
    ) -> None:
        # With the model check off, the engine's own lookup is what fails.
        gemini_sdk.models.get.side_effect = _gemini_error(404)
        response = client.post(
            "/v1/completions",
            json={
                "engine": "google-gemini",
                "model": UNLISTED_GEMINI_MODEL,
                "prompt": "hi",
            },
        )
        assert response.status_code == 400
        assert response.json()["error"] == "provider_rejected_request"
        assert response.json()["provider_status"] == 404

    def test_the_deployments_own_unserved_default_is_a_503(
        self, client: TestClient, gemini_sdk: MagicMock
    ) -> None:
        # No model named: the 404 is for the deployment's default, so it is
        # the deployment's to fix (library 4.10.0 types it as configuration).
        gemini_sdk.models.get.side_effect = _gemini_error(404)
        response = client.post(
            "/v1/completions", json={"engine": "google-gemini", "prompt": "hi"}
        )
        assert response.status_code == 503
        assert response.json()["error"] == "provider_not_configured"

    def test_a_refused_key_is_never_blamed_on_the_callers_model(
        self, client: TestClient, gemini_sdk: MagicMock
    ) -> None:
        gemini_sdk.models.get.side_effect = _gemini_error(403)
        response = client.post(
            "/v1/completions",
            json={
                "engine": "google-gemini",
                "model": UNLISTED_GEMINI_MODEL,
                "prompt": "hi",
            },
        )
        assert response.status_code == 503
        assert response.json()["error"] == "provider_not_configured"

    def test_another_lookup_failure_is_not_blamed_on_the_model(
        self, gemini_sdk: MagicMock
    ) -> None:
        gemini_sdk.models.get.side_effect = _gemini_error(400)
        with pytest.raises(RuntimeError) as caught:
            clients.get_completions_client("google-gemini", UNLISTED_GEMINI_MODEL)
        assert not isinstance(caught.value, AiProviderRequestError)

    def test_under_a_profile_it_names_the_profile_and_key(
        self, gemini_sdk: MagicMock
    ) -> None:
        gemini_sdk.models.get.side_effect = _gemini_error(404)
        with pytest.raises(ProfileCredentialError) as caught:
            clients.get_completions_client(
                "google-gemini", UNLISTED_GEMINI_MODEL, scope=_profile_scope()
            )
        assert caught.value.code == "profile_client_unavailable"
        assert caught.value.credential_ref == "gemini-key"


class TestRequestTimeoutBounds:
    @pytest.mark.parametrize("timeout", [0, -1])
    @pytest.mark.parametrize(
        "path,body",
        [
            ("/v1/completions", {"prompt": "hi"}),
            ("/v1/structured", {"prompt": "hi", "response_schema": {}}),
            (
                "/v1/conversations/turn",
                {
                    "system_prompt": "be terse",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [],
                },
            ),
        ],
    )
    def test_a_timeout_that_is_not_above_zero_is_a_422(
        self, client: TestClient, path: str, body: dict[str, Any], timeout: int
    ) -> None:
        response = client.post(
            path,
            json={"engine": "bedrock", **body, "request_timeout_seconds": timeout},
        )
        assert response.status_code == 422
        # The timeout alone is refused, so the rest of each body is valid.
        assert "request_timeout_seconds" in response.text
        assert len(response.json()["detail"]) == 1
