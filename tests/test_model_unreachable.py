"""A model the deployment cannot call is the service's failure, not the caller's.

From library 4.8.0 the factory raises AiModelUnreachableError (a subclass of
AiProviderConfigurationError) when the configured model cannot be called at
all: no credentials, rejected credentials, no base URL, or a missing extra.
The service answers 503 `provider_not_configured`, and a speech socket closes
with 1011. Any other configuration error still answers 400. On a library
before 4.8.0 the `model_unreachable` fixture stands the class in.
"""

from typing import Any
from unittest.mock import patch

from ai_api_unified.ai_provider_exceptions import AiProviderConfigurationError
from fastapi.testclient import TestClient

TURN: str = "/v1/conversations/turn"
BODY: dict[str, Any] = {
    "engine": "nova",
    "system_prompt": "You are terse.",
    "messages": [{"role": "user", "content": "hi"}],
}


def _turn(client: TestClient, error: Exception) -> Any:
    with patch(
        "ai_api_unified_http.routes_v1.get_completions_client", side_effect=error
    ):
        return client.post(TURN, json=BODY)


def test_an_unreachable_model_is_a_503(
    client: TestClient, model_unreachable: type[Exception]
) -> None:
    error: Exception = model_unreachable(
        "nova:amazon.nova-lite-v1:0 cannot be reached (no AWS credentials).",
        engine="nova",
        model="amazon.nova-lite-v1:0",
        detail="no AWS credentials",
    )
    response = _turn(client, error)
    assert response.status_code == 503
    body: dict[str, Any] = response.json()
    assert body["error"] == "provider_not_configured"
    assert body["engine"] == "nova"
    assert "no AWS credentials" in body["detail"]


def test_another_configuration_error_is_still_the_callers(
    client: TestClient, model_unreachable: type[Exception]
) -> None:
    response = _turn(client, AiProviderConfigurationError("unknown engine 'novva'"))
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_request"
