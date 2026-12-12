# tests/test_library_4_11_1.py

"""
ai-api-unified 4.11.1: an engine override with no model gets that engine's
default model, never the configured model of another engine.

An engine with no default of its own (azure-openai, openai-compatible) cannot
take the configured model either, so the library refuses to build it. That is
the caller's to fix by naming a model: a 400, never the 503 that says the
deployment is broken.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from ai_api_unified.ai_models_config import clear_models_config_cache
from fastapi.testclient import TestClient

from ai_api_unified_http import clients, cost
from ai_api_unified_http.app import create_app

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
# conftest.py's key; tests are not a package, so it is restated here.
AUTH: dict[str, str] = {"Authorization": "Bearer test-suite-key"}


@pytest.fixture(autouse=True)
def configured_claude_model(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The shipped configuration naming a Claude model, with no model check.

    The check would call the provider; off, building a client sends nothing.
    """
    document: dict[str, Any] = json.loads(
        (REPO_ROOT / "config" / "models.json").read_text()
    )
    document["model_check"]["mode"] = "off"
    document["completions"]["model"] = "claude-sonnet-5-5"
    monkeypatch.setenv(cost.MODELS_CONFIG_ENV, json.dumps(document))
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "placeholder-not-a-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.invalid")
    clear_models_config_cache()
    clients.reset_pools()
    yield
    clients.reset_pools()
    clear_models_config_cache()


@pytest.mark.xfail(
    strict=True,
    reason=(
        "library 4.11.1 wraps its 'needs a model' AiProviderConfigurationError "
        "in AiProviderConfigurationValueError, the deployment-fault type, so "
        "it reads as a 503; reported to the library. Strict, so the fix shows."
    ),
)
def test_an_engine_with_no_default_needs_the_callers_model() -> None:
    response = TestClient(create_app()).post(
        "/v1/completions",
        json={"engine": "azure-openai", "prompt": "hi"},
        headers=AUTH,
    )
    assert response.status_code == 400, response.text
    body: dict[str, Any] = response.json()
    assert body["error"] == "invalid_request"
    assert "needs a model" in body["detail"]
