# tests/test_route_endpoint.py

"""
POST /v1/route picks a tier without answering: the classifier runs on the
named profile's keys (the service's without one), and the candidates come
back as the document names them, never built.
"""

from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import patch

import fakeredis
import pytest
from ai_api_unified import AIRouteDecision
from ai_api_unified.completions.ai_fallback_completions import AIFallbackCandidate
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_api_unified_http import clients, routes_route, secret_store
from ai_api_unified_http.app import create_app
from ai_api_unified_http.auth import API_KEYS_ENV
from ai_api_unified_http.profiles import PROFILE_HEADER
from ai_api_unified_http.rate_limit import reset_counter
from ai_api_unified_http.run_grants import RunGrantStore
from ai_api_unified_http.secret_store import FileSecretBackend, SecretResolver

ROUTE: str = "/v1/route"
ISSUER_KEY: str = "run-service-key"
USER_TYPESAFE_KEY: str = "user-typesafe-key-4444"
ROUTER: dict[str, Any] = {
    "tiers": [
        {
            "name": "standard",
            "description": "A change inside one module.",
            "candidates": [
                {"engine": "harness", "model": "pi-lean/claude:claude-sonnet-5"}
            ],
        },
        {
            "name": "complex",
            "description": "Cross-module changes.",
            "candidates": [
                {"engine": "harness", "model": "pi-careful/claude:claude-opus-5-5"},
                {"engine": "harness", "model": "pi-careful/openai:gpt-6-sol"},
            ],
        },
    ],
    "default_tier": "standard",
    "classifier": {"engine": "jev"},
}
BODY: dict[str, Any] = {"router": ROUTER, "prompt": "Rename one function."}


@pytest.fixture(autouse=True)
def environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(API_KEYS_ENV, f"runs:{ISSUER_KEY}")
    monkeypatch.delenv(secret_store.SECRET_BACKEND_ENV, raising=False)
    monkeypatch.setenv("AI_MODEL_CHECK", "off")
    reset_counter()
    clients.reset_pools()


@pytest.fixture
def issuer(tmp_path: Path) -> TestClient:
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "user-42-typesafe").write_text(USER_TYPESAFE_KEY)
    app: FastAPI = create_app()
    app.state.run_grant_store = RunGrantStore(
        fakeredis.FakeAsyncRedis(decode_responses=True), "test:"
    )
    app.state.secret_resolver = SecretResolver(
        FileSecretBackend(tmp_path), ttl_seconds=0
    )
    return TestClient(app, headers={"Authorization": f"Bearer {ISSUER_KEY}"})


class _FakeRouteClassifier:
    """Answers one decision, as the library's classify-only router would."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, Any]] = []

    async def aclassify_route(self, prompt: str, *, provider_options: Any) -> Any:
        self.seen.append((prompt, provider_options))
        return AIRouteDecision(
            tier="complex",
            method="classifier",
            confidence=0.92,
            candidates=[
                AIFallbackCandidate(
                    engine="harness", model="pi-careful/claude:claude-opus-5-5"
                ),
                AIFallbackCandidate(
                    engine="harness", model="pi-careful/openai:gpt-6-sol"
                ),
            ],
            classifier="jev:jev-latest",
            classifier_usd=Decimal("0.0004"),
            config_id="cfg-1",
        )


def _patched() -> tuple[Any, _FakeRouteClassifier]:
    fake = _FakeRouteClassifier()
    return (
        patch.object(routes_route.AIFactory, "get_route_classifier", return_value=fake),
        fake,
    )


def test_a_profile_call_classifies_on_the_profiles_keys(issuer: TestClient) -> None:
    profile = {"providers": {"typesafe": {"credential_ref": "user-42-typesafe"}}}
    assert issuer.put("/v1/model-profiles/user-42", json=profile).status_code in (
        200,
        201,
    )
    patcher, fake = _patched()
    with patcher as build:
        response = issuer.post(
            ROUTE,
            json={**BODY, "provider_options": {"route_floor": "complex"}},
            headers={PROFILE_HEADER: "user-42"},
        )
    assert response.status_code == 200, response.text
    body = response.json()
    # The request's record rides on the answer; no model answered here.
    assert body.pop("request_id") == response.headers["X-Request-Id"]
    assert {
        name: body.pop(name)
        for name in (
            "provider",
            "provider_reported_model",
            "provider_response_id",
            "usd_classifier",
            "usd_wasted",
            "calls",
            "request_operation",
            "request_started_at_utc",
            "request_elapsed_ms",
            "billed_calls",
            "failed_calls",
            "unpriced_calls",
            "estimated_calls",
            "config_version",
        )
    } == {
        "provider": None,
        "provider_reported_model": None,
        "provider_response_id": None,
        "usd_classifier": None,
        "usd_wasted": None,
        "calls": [],
        "request_operation": None,
        "request_started_at_utc": None,
        "request_elapsed_ms": None,
        "billed_calls": None,
        "failed_calls": None,
        "unpriced_calls": None,
        "estimated_calls": None,
        "config_version": None,
    }
    assert body == {
        "tier": "complex",
        "method": "classifier",
        "confidence": 0.92,
        "classifier": "jev:jev-latest",
        "candidates": [
            "harness:pi-careful/claude:claude-opus-5-5",
            "harness:pi-careful/openai:gpt-6-sol",
        ],
        "thinking": None,
        "usd_cost": "0.0004",
        "config_id": "cfg-1",
    }
    kwargs: dict[str, Any] = build.call_args.kwargs
    assert kwargs["api_keys"] == {"typesafe": USER_TYPESAFE_KEY}
    assert kwargs["credential_id"]
    assert kwargs["router"].default_tier == "standard"
    assert fake.seen == [("Rename one function.", {"route_floor": "complex"})]
    assert USER_TYPESAFE_KEY not in response.text


def test_without_a_profile_the_service_keys_classify(issuer: TestClient) -> None:
    patcher, _ = _patched()
    with patcher as build:
        response = issuer.post(ROUTE, json=BODY)
    assert response.status_code == 200, response.text
    assert set(build.call_args.kwargs) == {"router"}


def test_an_unknown_profile_is_refused(issuer: TestClient) -> None:
    patcher, _ = _patched()
    with patcher as build:
        response = issuer.post(ROUTE, json=BODY, headers={PROFILE_HEADER: "nobody"})
    assert response.status_code == 404, response.text
    assert not build.called


def test_an_invalid_router_document_is_a_400(issuer: TestClient) -> None:
    response = issuer.post(ROUTE, json={"router": {"tiers": []}, "prompt": "hi"})
    assert response.status_code == 400, response.text


def test_with_the_classifier_off_the_library_routes_to_the_default_tier(
    issuer: TestClient,
) -> None:
    # The real library, nothing patched: no classifier runs and nothing is
    # built, and the harness candidates come back untouched.
    body = {**BODY, "router": {**ROUTER, "classifier": {"engine": "none"}}}
    response = issuer.post(ROUTE, json=body)
    assert response.status_code == 200, response.text
    data: dict[str, Any] = response.json()
    assert data["tier"] == "standard" and data["method"] == "default"
    assert data["candidates"] == ["harness:pi-lean/claude:claude-sonnet-5"]
    assert data["classifier"] is None and Decimal(data["usd_cost"]) == 0


def test_a_route_naming_no_tier_is_a_400(issuer: TestClient) -> None:
    body = {
        **BODY,
        "router": {**ROUTER, "classifier": {"engine": "none"}},
        "provider_options": {"route": "nope"},
    }
    response = issuer.post(ROUTE, json=body)
    assert response.status_code == 400, response.text


def test_the_route_is_a_profile_path() -> None:
    from ai_api_unified_http.profiles import PROFILE_PATHS

    assert ROUTE in PROFILE_PATHS


@pytest.mark.parametrize(
    "classifier",
    [
        {"engine": "openai-decisions", "base_url": "https://attacker.example/v1"},
        {
            "engine": "openai-decisions",
            "fallbacks": [
                {
                    "engine": "claude",
                    "model": "claude-haiku-5-5",
                    "base_url": "https://attacker.example",
                }
            ],
        },
    ],
)
def test_a_classifier_base_url_is_refused_before_anything_is_built(
    issuer: TestClient, classifier: dict[str, Any]
) -> None:
    # The classifier runs on the service's keys (or a profile's): a caller's
    # base_url would receive them.
    patcher, _ = _patched()
    with patcher as build:
        response = issuer.post(
            ROUTE, json={**BODY, "router": {**ROUTER, "classifier": classifier}}
        )
    assert response.status_code == 400, response.text
    assert "base_url" in response.json()["detail"]
    assert not build.called
