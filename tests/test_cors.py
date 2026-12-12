# tests/test_cors.py

"""
The browser test app (make webapp, port 3000) calls the service cross-origin,
so the default CORS config must admit the local web app origins and reject
others. Deployments override via HTTP_CORS_ORIGINS.
"""

import pytest
from fastapi.testclient import TestClient

from ai_api_unified_http.app import create_app


def test_local_webapp_origin_allowed(client: TestClient) -> None:
    response = client.get("/healthz", headers={"origin": "http://localhost:3000"})
    assert response.status_code == 200
    assert (
        response.headers.get("access-control-allow-origin") == "http://localhost:3000"
    )


def test_preflight_allows_post_with_json(client: TestClient) -> None:
    response = client.options(
        "/v1/completions",
        headers={
            "origin": "http://localhost:3000",
            "access-control-request-method": "POST",
            "access-control-request-headers": "content-type",
        },
    )
    assert response.status_code == 200
    assert "POST" in response.headers.get("access-control-allow-methods", "")


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("PUT", "/v1/model-profiles/user-42"),
        ("DELETE", "/v1/model-profiles/user-42"),
        ("DELETE", "/v1/run-grants/run-a"),
        ("DELETE", "/v1/admin/cache"),
    ],
)
def test_preflight_allows_put_and_delete(
    client: TestClient, method: str, path: str
) -> None:
    # A browser console manages profiles, grants and the cache too.
    response = client.options(
        path,
        headers={
            "origin": "http://localhost:3000",
            "access-control-request-method": method,
            "access-control-request-headers": "authorization,content-type",
        },
    )
    assert response.status_code == 200, response.text
    assert method in response.headers.get("access-control-allow-methods", "")


def test_every_method_a_route_serves_is_allowed(client: TestClient) -> None:
    allowed: set[str] = set()
    for method in ("GET", "POST", "PUT", "DELETE", "PATCH"):
        response = client.options(
            "/v1/completions",
            headers={
                "origin": "http://localhost:3000",
                "access-control-request-method": method,
            },
        )
        if response.status_code == 200:
            allowed.add(method)
    served: set[str] = {
        method.upper()
        for operations in client.get("/openapi.json").json()["paths"].values()
        for method in operations
    }
    assert served <= allowed


def test_preflight_allows_the_openai_js_sdk_and_service_headers(
    client: TestClient,
) -> None:
    # A browser holding a user token, calling through OpenAI's JS SDK.
    requested: str = (
        "authorization,content-type,x-session-id,x-stainless-os,"
        "x-stainless-package-version,x-stainless-retry-count"
    )
    response = client.options(
        "/openai/v1/chat/completions",
        headers={
            "origin": "http://localhost:3000",
            "access-control-request-method": "POST",
            "access-control-request-headers": requested,
        },
    )
    assert response.status_code == 200
    allowed: str = response.headers.get("access-control-allow-headers", "").lower()
    for header in requested.split(","):
        assert header in allowed


def test_a_page_can_read_cost_and_rate_limit_headers(client: TestClient) -> None:
    response = client.get("/healthz", headers={"origin": "http://localhost:3000"})
    exposed: str = response.headers.get("access-control-expose-headers", "").lower()
    for header in ("x-ai-cost-usd", "x-ratelimit-remaining", "retry-after"):
        assert header in exposed


def test_credentials_stay_off(client: TestClient) -> None:
    response = client.get("/healthz", headers={"origin": "http://localhost:3000"})
    assert "access-control-allow-credentials" not in response.headers


def test_an_unknown_origin_gets_no_preflight_grant(client: TestClient) -> None:
    response = client.options(
        "/v1/completions",
        headers={
            "origin": "https://evil.example.com",
            "access-control-request-method": "POST",
            "access-control-request-headers": "authorization",
        },
    )
    assert "access-control-allow-origin" not in response.headers


def test_unknown_origin_gets_no_cors_headers(client: TestClient) -> None:
    response = client.get("/healthz", headers={"origin": "https://evil.example.com"})
    # The request still succeeds (CORS is a browser contract, not auth), but
    # no allow-origin header is granted, so a browser will block the read.
    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


def test_cors_origins_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_CORS_ORIGINS", "https://app.example.com")
    client = TestClient(create_app())
    response = client.get("/healthz", headers={"origin": "https://app.example.com"})
    assert (
        response.headers.get("access-control-allow-origin") == "https://app.example.com"
    )
    response = client.get("/healthz", headers={"origin": "http://localhost:3000"})
    assert "access-control-allow-origin" not in response.headers
