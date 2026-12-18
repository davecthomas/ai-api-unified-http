# tests/test_error_codes.py

"""
Every error body carries a machine-readable `error` code.

A route's own refusal (HTTPException), Starlette's 404 and 405, and FastAPI's
422 used to answer `{"detail": ...}` alone, so a client had to match on the
message text. They now answer the same envelope as every other error.
"""

import json
from typing import Any

import pytest
from conftest import TEST_API_KEY
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from ai_api_unified_http.app import create_app
from ai_api_unified_http.errors import error_code_for_status


def _app_with(route: Any) -> TestClient:
    app: FastAPI = create_app()
    app.add_api_route("/v1/test-refusal", route, methods=["GET"])
    return TestClient(app, headers={"Authorization": f"Bearer {TEST_API_KEY}"})


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (400, "invalid_request"),
        (403, "forbidden"),
        (404, "not_found"),
        (413, "request_too_large"),
        (499, "client_disconnected"),
        (502, "provider_error"),
        (503, "service_unavailable"),
        (418, "request_failed"),
        (500, "server_error"),
    ],
)
def test_each_status_has_a_code(status: int, code: str) -> None:
    assert error_code_for_status(status) == code


def test_a_routes_refusal_keeps_its_message_and_gains_a_code() -> None:
    def refuse() -> None:
        raise HTTPException(status_code=400, detail="tags must be strings.")

    response = _app_with(refuse).get("/v1/test-refusal")
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_request"
    assert response.json()["detail"] == "tags must be strings."


def test_a_structured_detail_becomes_a_json_string_and_headers_are_kept() -> None:
    def refuse() -> None:
        raise HTTPException(
            status_code=503,
            detail={"retry": "later"},
            headers={"Retry-After": "5"},
        )

    response = _app_with(refuse).get("/v1/test-refusal")
    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"
    assert response.json()["error"] == "service_unavailable"
    assert json.loads(response.json()["detail"]) == {"retry": "later"}


def test_a_route_refusal_from_the_service(client: TestClient) -> None:
    # Profiles need Redis, which the tests leave unset.
    response = client.get("/v1/model-profiles/nope")
    assert response.status_code == 503
    assert response.json()["error"] == "service_unavailable"
    assert "HTTP_REDIS_URL" in response.json()["detail"]


def test_an_unknown_path_is_not_found(client: TestClient) -> None:
    response = client.get("/v1/no-such-route")
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


def test_a_wrong_method_keeps_its_allow_header(client: TestClient) -> None:
    response = client.delete("/healthz")
    assert response.status_code == 405
    assert response.headers["allow"] == "GET"
    assert response.json()["error"] == "method_not_allowed"


def test_a_malformed_body_is_invalid_request_with_the_field_list(
    client: TestClient,
) -> None:
    response = client.post("/v1/completions", json={"prompt": 5})
    assert response.status_code == 422
    body: dict[str, Any] = response.json()
    assert body["error"] == "invalid_request"
    assert {tuple(item["loc"]) for item in body["detail"]} >= {
        ("body", "engine"),
        ("body", "prompt"),
    }


def test_the_openai_routes_keep_openais_shape_and_gain_a_code(
    client: TestClient,
) -> None:
    invalid = client.post("/openai/v1/chat/completions", json={"model": "x"})
    assert invalid.status_code == 422
    assert invalid.json()["error"] == {
        "message": "Field required",
        "type": "invalid_request_error",
        "param": "messages",
        "code": "invalid_request",
    }
    missing = client.get("/openai/v1/no-such")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"


def test_the_published_422_schema_names_the_code(client: TestClient) -> None:
    schema: dict[str, Any] = client.get("/openapi.json").json()
    validation: dict[str, Any] = schema["components"]["schemas"]["HTTPValidationError"]
    assert validation["properties"]["error"]["type"] == "string"
    assert "error" in validation["required"]
