# tests/test_model_required.py

"""
An engine built with no model it can use: whose mistake is it?

From library 4.11.1 an engine override with no model gets that engine's own
default model. An engine with no default (azure-openai, openai-compatible)
then has none to use, and library 4.12.0 raises AiModelRequiredError, an
AiProviderConfigurationError and a ValueError. A caller that named the engine
names the model too: a 400. An engine the deployment picked is the
deployment's to configure: a 503.

On a library before 4.12.0 the `model_required` fixture stands the class in.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import ai_api_unified
import pytest
from ai_api_unified import AIFactory
from ai_api_unified.ai_models_config import clear_models_config_cache
from ai_api_unified.ai_provider_exceptions import AiProviderConfigurationError
from fastapi.testclient import TestClient

from ai_api_unified_http import clients, cost
from ai_api_unified_http.app import create_app
from ai_api_unified_http.profiles import ProfileCredentialError

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
# conftest.py's key; tests are not a package, so it is restated here.
AUTH: dict[str, str] = {"Authorization": "Bearer test-suite-key"}
NEEDS_A_MODEL: str = (
    "Engine 'azure-openai' needs a model: it has no default, and the "
    "configured completions.model belongs to another engine. Pass model_name."
)
LIBRARY_HAS_TYPE: bool = hasattr(ai_api_unified, "AiModelRequiredError")


@pytest.fixture
def model_required(monkeypatch: pytest.MonkeyPatch) -> type[Exception]:
    """Library 4.12.0's AiModelRequiredError, or a stand-in on an older one.

    The stand-in has the real class's bases, and is installed where the
    service looks the class up.
    """
    real: type[Exception] | None = getattr(ai_api_unified, "AiModelRequiredError", None)
    if real is not None:
        return real

    class AiModelRequiredError(AiProviderConfigurationError, ValueError):
        pass

    monkeypatch.setattr(
        ai_api_unified, "AiModelRequiredError", AiModelRequiredError, raising=False
    )
    return AiModelRequiredError


@pytest.fixture(autouse=True)
def empty_pools() -> Iterator[None]:
    """No client from another test answers in place of the failing build."""
    clients.reset_pools()
    yield
    clients.reset_pools()


def test_an_engine_the_caller_named_needs_the_callers_model(
    client: TestClient, model_required: type[Exception]
) -> None:
    with patch.object(
        AIFactory,
        "get_ai_completions_client",
        side_effect=model_required(NEEDS_A_MODEL),
    ):
        response = client.post(
            "/v1/completions", json={"engine": "azure-openai", "prompt": "hi"}
        )
    assert response.status_code == 400, response.text
    body: dict[str, Any] = response.json()
    assert body["error"] == "invalid_request"
    assert "needs a model" in body["detail"]


def test_an_engine_the_deployment_picked_is_the_deployments(
    client: TestClient, model_required: type[Exception]
) -> None:
    # "auto" names no engine: the factory builds the configured default.
    with patch.object(
        AIFactory,
        "get_ai_completions_client",
        side_effect=model_required(NEEDS_A_MODEL),
    ):
        response = client.post(
            "/v1/completions", json={"engine": "auto", "prompt": "hi"}
        )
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


def test_under_a_profile_a_named_engine_is_still_the_callers(
    model_required: type[Exception],
) -> None:
    error: Exception = model_required(NEEDS_A_MODEL)

    def build() -> Any:
        raise error

    with pytest.raises(model_required):
        clients._get_profile_client(
            _scope(), "completions", "azure-openai", None, build, engine_named=True
        )


def test_under_a_profile_the_profiles_own_engine_is_the_profiles(
    model_required: type[Exception],
) -> None:
    def build() -> Any:
        raise model_required(NEEDS_A_MODEL)

    with pytest.raises(ProfileCredentialError):
        clients._get_profile_client(
            _scope(), "videos", "azure-openai", None, build, engine_named=False
        )


def test_an_older_library_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    # Without the type there is nothing to catch, so no error is let through.
    monkeypatch.delattr(ai_api_unified, "AiModelRequiredError", raising=False)
    assert clients._model_required_types() == ()


@pytest.fixture(params=[None, "claude-sonnet-5-5"], ids=["shipped", "claude"])
def configured_model(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """The shipped configuration, as shipped or naming a Claude model.

    The model check is off: it would call the provider, and off, building a
    client sends nothing.
    """
    document: dict[str, Any] = json.loads(
        (REPO_ROOT / "config" / "models.json").read_text()
    )
    document["model_check"]["mode"] = "off"
    if request.param is not None:
        document["completions"]["model"] = request.param
    monkeypatch.setenv(cost.MODELS_CONFIG_ENV, json.dumps(document))
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "placeholder-not-a-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.invalid")
    clear_models_config_cache()
    yield
    clear_models_config_cache()


@pytest.mark.xfail(
    not LIBRARY_HAS_TYPE,
    strict=True,
    reason=(
        "before library 4.12.0, azure-openai with no model fails as a "
        "ValueError or AiProviderConfigurationValueError, the deployment-fault "
        "types; 4.12.0 raises AiModelRequiredError"
    ),
)
def test_the_real_library_needs_the_callers_model(configured_model: None) -> None:
    response = TestClient(create_app()).post(
        "/v1/completions",
        json={"engine": "azure-openai", "prompt": "hi"},
        headers=AUTH,
    )
    assert response.status_code == 400, response.text
    body: dict[str, Any] = response.json()
    assert body["error"] == "invalid_request"
    assert "needs a model" in body["detail"]
