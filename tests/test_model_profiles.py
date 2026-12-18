# tests/test_model_profiles.py

"""
Model profiles: a caller's own provider keys, named by reference.

Redis is fakeredis and the secret backend is a temporary directory, both held
on the app's state, so these tests need no server and no cloud. The library's
factory is replaced with a recorder, so each test can see exactly which keys,
document and credential id a client would have been built with, and no test
reaches a provider.
"""

import base64
import json
import logging
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import fakeredis
import pytest
from ai_api_unified import (
    AiFallbackReason,
    AIFinishReason,
    AiProviderRequestError,
    AISpeechToTextResult,
    AITokenUsage,
    AITurnResult,
)
from ai_api_unified.ai_provider_exceptions import AiProviderConfigurationError
from ai_api_unified.middleware import get_observability_context
from fastapi import FastAPI
from fastapi.testclient import TestClient
from speech_fakes import FakeSpeechClient

from ai_api_unified_http import clients, profiles, schemas, secret_store
from ai_api_unified_http.app import create_app
from ai_api_unified_http.auth import API_KEYS_ENV
from ai_api_unified_http.profiles import PROFILE_HEADER
from ai_api_unified_http.rate_limit import reset_counter
from ai_api_unified_http.request_tags import tags_supported
from ai_api_unified_http.run_grants import RunGrant, RunGrantStore
from ai_api_unified_http.secret_store import (
    CredentialUnavailableError,
    FileSecretBackend,
    GcpSecretBackend,
    InvalidCredentialRefError,
    SecretResolver,
    SecretStoreNotConfiguredError,
    SecretStoreUnavailableError,
)

PROFILES: str = "/v1/model-profiles"
GRANTS: str = "/v1/run-grants"
TURN: str = "/v1/conversations/turn"
STRUCTURED: str = "/v1/structured"
COMPLETIONS: str = "/v1/completions"
ISSUER_KEY: str = "run-service-key"
OTHER_KEY: str = "other-app-key"
ENV_ANTHROPIC_KEY: str = "service-env-anthropic-key-0000"
USER_ANTHROPIC_KEY: str = "user-anthropic-key-1111"
USER_OPENAI_KEY: str = "user-openai-key-2222"
OTHER_APP_KEY: str = "other-app-users-key-3333"
TUPLE_SECRETS: tuple[str, ...] = (
    ENV_ANTHROPIC_KEY,
    USER_ANTHROPIC_KEY,
    USER_OPENAI_KEY,
    OTHER_APP_KEY,
)
TURN_COST: Decimal = Decimal("0.004")
USAGE = AITokenUsage(
    input_tokens=10, output_tokens=5, cached_input_tokens=0, total_tokens=15
)
TURN_BODY: dict[str, Any] = {
    "system_prompt": "You are terse.",
    "messages": [{"role": "user", "content": "hi"}],
}
PROFILE: dict[str, Any] = {
    "providers": {"anthropic": {"credential_ref": "user-42-anthropic"}},
    "completions": {"fallbacks": ["claude:claude-haiku-5-5", "openai:gpt-6-luna"]},
    "deny": ["claude:claude-opus-*"],
}


@pytest.fixture(autouse=True)
def environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(API_KEYS_ENV, f"runs:{ISSUER_KEY},other:{OTHER_KEY}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", ENV_ANTHROPIC_KEY)
    monkeypatch.delenv(secret_store.SECRET_BACKEND_ENV, raising=False)
    reset_counter()
    clients.reset_pools()


@pytest.fixture
def secrets_dir(tmp_path: Path) -> Path:
    directory: Path = tmp_path / "secrets"
    (directory / "runs").mkdir(parents=True)
    (directory / "other").mkdir(parents=True)
    (directory / "runs" / "user-42-anthropic").write_text(USER_ANTHROPIC_KEY + "\n")
    (directory / "runs" / "user-42-openai").write_text(USER_OPENAI_KEY)
    (directory / "other" / "their-user-anthropic").write_text(OTHER_APP_KEY)
    return directory


@pytest.fixture
def store() -> RunGrantStore:
    return RunGrantStore(fakeredis.FakeAsyncRedis(decode_responses=True), "test:")


@pytest.fixture
def app(store: RunGrantStore, secrets_dir: Path) -> FastAPI:
    built: FastAPI = create_app()
    built.state.run_grant_store = store
    # No cache, so a test that changes a secret file sees the change at once.
    built.state.secret_resolver = SecretResolver(
        FileSecretBackend(secrets_dir), ttl_seconds=0
    )
    return built


@pytest.fixture
def seen() -> dict[str, Any]:
    """What the fake model call saw of the cost context."""
    return {}


def _fake_client(seen: dict[str, Any], model: str) -> MagicMock:
    client = MagicMock()
    client.model_name = model
    client.capabilities.pricing.token_rates = object()
    client.capabilities.pricing.compute_token_cost.return_value = TURN_COST

    async def turn(*args: Any, **kwargs: Any) -> AITurnResult:
        seen["tags"] = dict(get_observability_context().tags or {})
        return AITurnResult(
            text="hello",
            tool_calls=[],
            finish_reason=AIFinishReason.COMPLETE,
            raw_content=[{"type": "text", "text": "hello"}],
            usage=USAGE,
        )

    client.asend_conversation = AsyncMock(side_effect=turn)
    client.extend_messages_with_turn.side_effect = lambda messages, turn: [
        *messages,
        {"role": "assistant", "content": turn.raw_content},
    ]
    return client


@pytest.fixture
def factory(seen: dict[str, Any]) -> Iterator[MagicMock]:
    """The library factory, recording every build and returning a fake client."""

    def build(**kwargs: Any) -> MagicMock:
        return _fake_client(seen, kwargs.get("model_name") or "claude-sonnet-5-5")

    with patch.object(
        clients.AIFactory, "get_ai_completions_client", side_effect=build
    ) as recorder:
        yield recorder


def _http(app: FastAPI, key: str) -> TestClient:
    return TestClient(app, headers={"Authorization": f"Bearer {key}"})


@pytest.fixture
def issuer(app: FastAPI) -> TestClient:
    return _http(app, ISSUER_KEY)


@pytest.fixture
def other(app: FastAPI) -> TestClient:
    return _http(app, OTHER_KEY)


def _put(client: TestClient, profile_id: str = "user-42", **overrides: Any) -> Any:
    return client.put(f"{PROFILES}/{profile_id}", json={**PROFILE, **overrides})


def _grant(issuer: TestClient, **overrides: Any) -> Any:
    return issuer.post(
        GRANTS,
        json={
            "run_id": "run-a",
            "engine": "claude",
            "model": "claude-sonnet-5-5",
            "spend_limit_usd": "0.50",
            **overrides,
        },
    )


needs_tags = pytest.mark.skipif(
    not tags_supported(), reason="the library predates tags (4.11.0)"
)


def _assert_no_secret(text: str) -> None:
    for secret in TUPLE_SECRETS:
        assert secret not in text


class TestRegister:
    def test_put_stores_the_document_and_returns_its_hash(
        self, issuer: TestClient
    ) -> None:
        response = _put(issuer)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["profile_id"] == "user-42"
        assert len(body["content_hash"]) == 64
        assert body["created"] is True and body["changed"] is True
        assert body["credential_refs"] == {"anthropic": "user-42-anthropic"}
        assert "document" not in body or body["document"] is None
        _assert_no_secret(response.text)

    def test_put_is_idempotent(self, issuer: TestClient) -> None:
        first = _put(issuer).json()
        second = _put(issuer).json()
        assert second["content_hash"] == first["content_hash"]
        assert second["created"] is False and second["changed"] is False
        assert second["updated_at"] == first["updated_at"]

    def test_key_order_does_not_change_the_hash(self, issuer: TestClient) -> None:
        first = _put(issuer).json()
        reordered = issuer.put(
            f"{PROFILES}/user-42", json=dict(reversed(list(PROFILE.items())))
        ).json()
        assert reordered["content_hash"] == first["content_hash"]

    def test_a_changed_document_gets_a_new_hash(self, issuer: TestClient) -> None:
        first = _put(issuer).json()
        second = _put(issuer, deny=[]).json()
        assert second["content_hash"] != first["content_hash"]
        assert second["created"] is False and second["changed"] is True

    def test_get_returns_the_document_and_no_key(self, issuer: TestClient) -> None:
        put = _put(issuer).json()
        response = issuer.get(f"{PROFILES}/user-42")
        assert response.status_code == 200
        body = response.json()
        assert body["content_hash"] == put["content_hash"]
        assert body["document"]["providers"]["anthropic"] == {
            "credential_ref": "user-42-anthropic"
        }
        assert body["document"]["deny"] == ["claude:claude-opus-*"]
        _assert_no_secret(response.text)

    def test_delete_then_get_is_404_and_a_second_delete_is_not_an_error(
        self, issuer: TestClient
    ) -> None:
        _put(issuer)
        assert issuer.delete(f"{PROFILES}/user-42").json() == {
            "profile_id": "user-42",
            "deleted": True,
        }
        assert issuer.get(f"{PROFILES}/user-42").status_code == 404
        assert issuer.delete(f"{PROFILES}/user-42").json()["deleted"] is False

    def test_another_api_key_cannot_see_or_delete_it(
        self, issuer: TestClient, other: TestClient
    ) -> None:
        _put(issuer)
        assert other.get(f"{PROFILES}/user-42").status_code == 404
        assert other.delete(f"{PROFILES}/user-42").json()["deleted"] is False
        assert issuer.get(f"{PROFILES}/user-42").status_code == 200

    def test_another_api_key_cannot_name_this_issuers_secret(
        self, other: TestClient
    ) -> None:
        # The secret exists, under the other issuer's name only.
        response = _put(other)
        assert response.status_code == 424
        assert response.json()["error"] == "credential_unavailable"
        assert response.json()["credential_ref"] == "user-42-anthropic"

    def test_a_reference_the_store_cannot_read_is_refused_at_put(
        self, issuer: TestClient
    ) -> None:
        response = _put(
            issuer, providers={"anthropic": {"credential_ref": "no-such-secret"}}
        )
        assert response.status_code == 424
        body = response.json()
        assert body["error"] == "credential_unavailable"
        assert body["credential_ref"] == "no-such-secret"
        assert issuer.get(f"{PROFILES}/user-42").status_code == 404

    def test_an_empty_secret_is_refused(
        self, issuer: TestClient, secrets_dir: Path
    ) -> None:
        (secrets_dir / "runs" / "user-42-anthropic").write_text("  \n")
        assert _put(issuer).status_code == 424

    @pytest.mark.parametrize(
        "credential_ref", ["../other/their-user-anthropic", "a--b", "-a", "a/b", "a b"]
    )
    def test_a_reference_that_cannot_name_a_secret_is_400(
        self, issuer: TestClient, credential_ref: str
    ) -> None:
        response = _put(
            issuer, providers={"anthropic": {"credential_ref": credential_ref}}
        )
        assert response.status_code == 400
        assert response.json()["error"] == "invalid_model_profile"

    @pytest.mark.parametrize(("followup", "status"), [("ratchet", 400), (None, 200)])
    def test_a_router_that_ratchets_is_refused(
        self, issuer: TestClient, followup: str | None, status: int
    ) -> None:
        # The profile's routed client is pooled, so the library's ratchet
        # would carry one conversation's tier into the next (router_guard.py).
        router: dict[str, Any] = {
            "tiers": [
                {
                    "name": "easy",
                    "candidates": [{"engine": "claude", "model": "claude-haiku-5-5"}],
                }
            ]
        }
        if followup is not None:
            router["followup"] = followup
        response = _put(issuer, router=router)
        assert response.status_code == status, response.text
        if status == 400:
            assert response.json()["error"] == "invalid_model_profile"
            assert "reclassify" in response.json()["detail"]
            assert issuer.get(f"{PROFILES}/user-42").status_code == 404

    def test_a_key_pasted_into_the_document_is_refused_and_not_echoed(
        self, issuer: TestClient, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG):
            response = _put(
                issuer, providers={"anthropic": {"api_key": USER_ANTHROPIC_KEY}}
            )
        assert response.status_code == 400
        assert "providers.anthropic.api_key" in response.json()["detail"]
        _assert_no_secret(response.text)
        _assert_no_secret(caplog.text)

    def test_a_bad_profile_id_is_400(self, issuer: TestClient) -> None:
        assert issuer.put(f"{PROFILES}/bad:id", json=PROFILE).status_code == 400

    def test_no_secret_backend_means_503_for_a_profile_that_names_a_key(
        self, app: FastAPI, issuer: TestClient
    ) -> None:
        app.state.secret_resolver = None
        response = _put(issuer)
        assert response.status_code == 503
        assert response.json()["error"] == "secret_store_not_configured"
        # A profile that names no key needs no backend.
        assert (
            issuer.put(f"{PROFILES}/plain", json={"deny": ["x:*"]}).status_code == 200
        )

    def test_no_redis_means_503(self, issuer: TestClient, app: FastAPI) -> None:
        app.state.run_grant_store = None
        assert _put(issuer).status_code == 503

    def test_a_grant_key_cannot_register_a_profile(
        self, app: FastAPI, issuer: TestClient, factory: MagicMock
    ) -> None:
        grant_key: str = _grant(issuer).json()["grant_key"]
        assert _put(_http(app, grant_key)).status_code == 403

    def test_nothing_secret_reaches_redis(
        self, issuer: TestClient, store: RunGrantStore, factory: MagicMock
    ) -> None:
        import asyncio

        _put(issuer)
        _grant(issuer, profile_id="user-42")

        async def dump() -> str:
            parts: list[str] = []
            for key in await store.redis.keys("*"):
                parts.append(str(key))
                kind = await store.redis.type(key)
                if kind == "string":
                    parts.append(str(await store.redis.get(key)))
                elif kind == "set":
                    parts.extend(str(m) for m in await store.redis.smembers(key))
            return "\n".join(parts)

        _assert_no_secret(asyncio.run(dump()))


class TestGrantWithProfile:
    def test_a_grant_records_the_profile_and_its_hash(
        self, issuer: TestClient, factory: MagicMock
    ) -> None:
        content_hash: str = _put(issuer).json()["content_hash"]
        response = _grant(issuer, profile_id="user-42")
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["profile_id"] == "user-42"
        assert body["profile_hash"] == content_hash
        assert issuer.get(f"{GRANTS}/run-a").json()["profile_hash"] == content_hash

    def test_the_pinned_model_is_built_with_the_profiles_key(
        self, issuer: TestClient, factory: MagicMock
    ) -> None:
        _put(issuer)
        _grant(issuer, profile_id="user-42")
        kwargs = factory.call_args.kwargs
        assert kwargs["api_keys"] == {"anthropic": USER_ANTHROPIC_KEY}
        assert kwargs["credential_id"].startswith("profile-")
        _assert_no_secret(kwargs["credential_id"])
        assert kwargs["completions_engine"] == "claude"
        assert kwargs["model_name"] == "claude-sonnet-5-5"
        assert kwargs["config"].deny == ["claude:claude-opus-*"]

    def test_a_grant_without_a_profile_is_what_it_always_was(
        self, issuer: TestClient
    ) -> None:
        with patch(
            "ai_api_unified_http.routes_run_grants.get_completions_client",
            return_value=_fake_client({}, "claude-sonnet-5-5"),
        ) as getter:
            body = _grant(issuer).json()
        getter.assert_called_once_with("claude", "claude-sonnet-5-5")
        assert body.get("profile_id") is None and body.get("profile_hash") is None

    def test_a_grant_without_a_profile_is_stored_without_profile_fields(self) -> None:
        grant = RunGrant(
            run_id="r",
            issuer="runs",
            engine="claude",
            model="m",
            spend_limit_usd=Decimal(1),
            expires_at=1,
        )
        assert "profile" not in grant.to_json()
        assert RunGrant.from_json(grant.to_json()) == grant

    def test_an_unknown_profile_is_404_at_issue(
        self, issuer: TestClient, factory: MagicMock
    ) -> None:
        response = _grant(issuer, profile_id="nobody")
        assert response.status_code == 404
        assert response.json()["error"] == "model_profile_not_found"

    def test_a_pinned_engine_with_no_credential_ref_is_refused_at_issue(
        self, issuer: TestClient, factory: MagicMock
    ) -> None:
        _put(issuer)
        response = _grant(
            issuer, profile_id="user-42", engine="openai", model="gpt-6-luna"
        )
        assert response.status_code == 424
        body = response.json()
        assert body["error"] == "profile_missing_credential"
        assert body["profile_id"] == "user-42"
        assert not factory.called

    def test_an_engine_with_no_per_caller_key_is_refused(
        self, issuer: TestClient, factory: MagicMock
    ) -> None:
        _put(issuer)
        response = _grant(issuer, profile_id="user-42", engine="ollama", model="x")
        assert response.status_code == 424
        assert response.json()["error"] == "profile_engine_unsupported"

    def test_bedrock_needs_the_profiles_aws_credential(
        self, issuer: TestClient, factory: MagicMock
    ) -> None:
        # Library 3.39.0 takes per-call AWS credentials, so a Bedrock engine
        # is refused only for the missing reference.
        _put(issuer)
        response = _grant(issuer, profile_id="user-42", engine="nova", model="x")
        assert response.status_code == 424
        body = response.json()
        assert body["error"] == "profile_missing_credential"
        assert "providers.aws.credential_ref" in body["detail"]

    def test_a_key_the_provider_rejects_at_build_is_refused_at_issue(
        self, issuer: TestClient
    ) -> None:
        _put(issuer)
        with patch.object(
            clients.AIFactory,
            "get_ai_completions_client",
            side_effect=AiProviderConfigurationError(
                "The configured completions model claude:claude-sonnet-5-5 cannot "
                "be reached (Anthropic rejected the credentials (401))"
            ),
        ):
            response = _grant(issuer, profile_id="user-42")
        assert response.status_code == 424
        body = response.json()
        assert body["error"] == "profile_client_unavailable"
        assert body["credential_ref"] == "user-42-anthropic"
        _assert_no_secret(response.text)

    def test_a_different_profile_for_the_same_run_is_409(
        self, issuer: TestClient, factory: MagicMock
    ) -> None:
        _put(issuer)
        _put(issuer, "user-43")
        assert _grant(issuer, profile_id="user-42").status_code == 200
        assert _grant(issuer, profile_id="user-43").status_code == 409
        assert _grant(issuer).status_code == 409

    def test_a_second_key_for_the_run_keeps_the_version_it_was_issued_with(
        self, issuer: TestClient, factory: MagicMock
    ) -> None:
        first_hash: str = _put(issuer).json()["content_hash"]
        _grant(issuer, profile_id="user-42")
        _put(issuer, deny=[])
        again = _grant(issuer, profile_id="user-42").json()
        assert again["created"] is False
        assert again["profile_hash"] == first_hash


class TestTurnUnderAGrant:
    def _run(self, app: FastAPI, issuer: TestClient) -> TestClient:
        _put(issuer)
        return _http(app, _grant(issuer, profile_id="user-42").json()["grant_key"])

    def test_the_turn_is_served_with_the_profiles_key_on_the_granted_model(
        self, app: FastAPI, issuer: TestClient, factory: MagicMock
    ) -> None:
        # The profile names a chain, and the turn asks for it, but a grant's
        # turn stays on the model the grant pins and prices (3.0.0): a
        # fallback could serve it on a model the spend limit cannot count.
        sandbox = self._run(app, issuer)
        factory.reset_mock()
        clients.reset_pools()
        response = sandbox.post(TURN, json={**TURN_BODY, "fallback": True})
        assert response.status_code == 200, response.text
        kwargs = factory.call_args.kwargs
        assert kwargs["api_keys"] == {"anthropic": USER_ANTHROPIC_KEY}
        assert kwargs["fallbacks"] == []
        assert kwargs["config"].router is None
        _assert_no_secret(response.text)

    def test_without_fallback_the_chain_is_explicitly_empty(
        self, app: FastAPI, issuer: TestClient, factory: MagicMock
    ) -> None:
        sandbox = self._run(app, issuer)
        clients.reset_pools()
        factory.reset_mock()
        sandbox.post(TURN, json={**TURN_BODY, "fallback": False})
        assert factory.call_args.kwargs["fallbacks"] == []

    @needs_tags
    def test_the_sandboxs_tags_join_the_grants_and_the_profiles(
        self, app: FastAPI, issuer: TestClient, factory: MagicMock, seen: dict[str, Any]
    ) -> None:
        _put(issuer)
        grant = _grant(issuer, profile_id="user-42", tags={"customer_id": "c-1"})
        sandbox = _http(app, grant.json()["grant_key"])
        response = sandbox.post(TURN, json={**TURN_BODY, "tags": {"step": "plan"}})
        assert response.status_code == 200, response.text
        assert seen["tags"]["step"] == "plan"
        assert seen["tags"]["customer_id"] == "c-1"
        assert seen["tags"]["run_id"] == "run-a"
        assert seen["tags"]["profile_id"] == "user-42"
        assert seen["tags"]["credential_ref"] == "user-42-anthropic"

    @needs_tags
    def test_the_sandbox_cannot_replace_a_tag_its_grant_set(
        self, app: FastAPI, issuer: TestClient, factory: MagicMock
    ) -> None:
        # The issuer vouched for the grant's tags; the sandbox vouches for
        # nothing, so it may add tags but never change the grant's.
        _put(issuer)
        grant = _grant(issuer, profile_id="user-42", tags={"customer_id": "c-1"})
        sandbox = _http(app, grant.json()["grant_key"])
        response = sandbox.post(
            TURN, json={**TURN_BODY, "tags": {"customer_id": "c-2"}}
        )
        assert response.status_code == 400
        assert response.json()["tag"] == "customer_id"

    def test_cost_events_carry_the_profile_and_the_reference(
        self, app: FastAPI, issuer: TestClient, factory: MagicMock, seen: dict[str, Any]
    ) -> None:
        self._run(app, issuer).post(TURN, json=TURN_BODY)
        assert seen["tags"]["profile_id"] == "user-42"
        assert seen["tags"]["credential_ref"] == "user-42-anthropic"
        assert seen["tags"]["run_id"] == "run-a"
        _assert_no_secret(json.dumps(seen["tags"]))

    def test_spend_is_still_counted_per_run(
        self, app: FastAPI, issuer: TestClient, factory: MagicMock
    ) -> None:
        sandbox = self._run(app, issuer)
        sandbox.post(TURN, json=TURN_BODY)
        body = sandbox.post(TURN, json=TURN_BODY).json()
        assert body["run_grant"]["spent_usd"] == "0.008"

    def test_the_client_is_pooled_per_credential(
        self, app: FastAPI, issuer: TestClient, factory: MagicMock
    ) -> None:
        sandbox = self._run(app, issuer)
        # Issuing built the plain client that prices the pinned model, and a
        # grant's turns never fall back, so every turn reuses it.
        sandbox.post(TURN, json=TURN_BODY)
        builds_after_first_turn: int = factory.call_count
        sandbox.post(TURN, json=TURN_BODY)
        sandbox.post(TURN, json=TURN_BODY)
        assert factory.call_count == builds_after_first_turn
        assert clients.profile_pool_size() == 1
        # The service's own pool is untouched by profile calls.
        assert clients.pool_sizes()["completions"] == 0

    def test_an_edited_profile_does_not_change_a_live_run(
        self, app: FastAPI, issuer: TestClient, factory: MagicMock
    ) -> None:
        sandbox = self._run(app, issuer)
        _put(issuer, deny=[], completions={"fallbacks": []})
        clients.reset_pools()
        factory.reset_mock()
        sandbox.post(TURN, json={**TURN_BODY, "fallback": True})
        kwargs = factory.call_args.kwargs
        # The run keeps the version it was issued with.
        assert kwargs["config"].deny == ["claude:claude-opus-*"]
        assert len(kwargs["config"].completions.fallbacks) == 2

    def test_a_deleted_profile_does_not_stop_a_live_run(
        self, app: FastAPI, issuer: TestClient, factory: MagicMock
    ) -> None:
        sandbox = self._run(app, issuer)
        issuer.delete(f"{PROFILES}/user-42")
        assert sandbox.post(TURN, json=TURN_BODY).status_code == 200

    def test_a_key_that_disappears_fails_the_turn_and_never_uses_the_service_key(
        self,
        app: FastAPI,
        issuer: TestClient,
        factory: MagicMock,
        secrets_dir: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        sandbox = self._run(app, issuer)
        (secrets_dir / "runs" / "user-42-anthropic").unlink()
        clients.reset_pools()
        factory.reset_mock()
        with caplog.at_level(logging.DEBUG):
            response = sandbox.post(TURN, json=TURN_BODY)
        assert response.status_code == 424
        body = response.json()
        assert body["error"] == "credential_unavailable"
        assert body["credential_ref"] == "user-42-anthropic"
        assert body["profile_id"] == "user-42"
        assert not factory.called
        _assert_no_secret(response.text)
        _assert_no_secret(caplog.text)

    def test_a_rotated_key_gets_a_new_credential_id_and_a_new_client(
        self, app: FastAPI, issuer: TestClient, factory: MagicMock, secrets_dir: Path
    ) -> None:
        import os

        sandbox = self._run(app, issuer)
        sandbox.post(TURN, json=TURN_BODY)
        first: dict[str, Any] = factory.call_args.kwargs
        path: Path = secrets_dir / "runs" / "user-42-anthropic"
        path.write_text("rotated-user-key-4444")
        os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10**9))
        sandbox.post(TURN, json=TURN_BODY)
        second: dict[str, Any] = factory.call_args.kwargs
        assert second["api_keys"] == {"anthropic": "rotated-user-key-4444"}
        assert second["credential_id"] != first["credential_id"]

    def test_the_sandbox_cannot_name_a_profile(
        self, app: FastAPI, issuer: TestClient, factory: MagicMock
    ) -> None:
        sandbox = self._run(app, issuer)
        response = sandbox.post(
            TURN, json=TURN_BODY, headers={PROFILE_HEADER: "user-43"}
        )
        assert response.status_code == 403
        # Nor in the body: unknown fields there are not read as a profile.
        ok = sandbox.post(TURN, json={**TURN_BODY, "profile_id": "user-43"})
        if ok.status_code == 200:
            assert factory.call_args.kwargs["api_keys"] == {
                "anthropic": USER_ANTHROPIC_KEY
            }

    def test_a_grant_without_a_profile_uses_the_services_own_client(
        self, app: FastAPI, issuer: TestClient, factory: MagicMock
    ) -> None:
        fake = _fake_client({}, "claude-sonnet-5-5")
        with (
            patch(
                "ai_api_unified_http.routes_run_grants.get_completions_client",
                return_value=fake,
            ),
            patch(
                "ai_api_unified_http.routes_v1.get_completions_client",
                return_value=fake,
            ) as getter,
        ):
            sandbox = _http(app, _grant(issuer).json()["grant_key"])
            assert sandbox.post(TURN, json=TURN_BODY).status_code == 200
        getter.assert_called_once_with("claude", "claude-sonnet-5-5", fallback=False)
        assert not factory.called

    @pytest.mark.parametrize(
        ("reason", "status", "code"),
        [
            (AiFallbackReason.AUTH_REJECTED, 401, "credential_rejected"),
            (AiFallbackReason.QUOTA_EXHAUSTED, 429, "credential_quota_exhausted"),
            (None, 403, "credential_rejected"),
        ],
    )
    def test_the_providers_refusal_of_the_users_key_is_424_naming_the_reference(
        self,
        app: FastAPI,
        issuer: TestClient,
        seen: dict[str, Any],
        reason: AiFallbackReason | None,
        status: int,
        code: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        failing = _fake_client(seen, "claude-sonnet-5-5")
        failing.asend_conversation = AsyncMock(
            side_effect=AiProviderRequestError(
                f"Incorrect API key provided: {USER_ANTHROPIC_KEY}",
                status_code=status,
                fallback_reason=reason,
                provider_engine="claude",
            )
        )
        with patch.object(
            clients.AIFactory, "get_ai_completions_client", return_value=failing
        ):
            sandbox = self._run(app, issuer)
            with caplog.at_level(logging.DEBUG):
                response = sandbox.post(TURN, json=TURN_BODY)
        assert response.status_code == 424
        body = response.json()
        assert body["error"] == code
        assert body["credential_ref"] == "user-42-anthropic"
        assert body["profile_id"] == "user-42"
        assert body["provider_status"] == status
        _assert_no_secret(response.text)
        _assert_no_secret(caplog.text)

    def test_a_rate_limit_on_the_users_key_stays_429(
        self, app: FastAPI, issuer: TestClient, seen: dict[str, Any]
    ) -> None:
        failing = _fake_client(seen, "claude-sonnet-5-5")
        failing.asend_conversation = AsyncMock(
            side_effect=AiProviderRequestError(
                "slow down",
                status_code=429,
                fallback_reason=AiFallbackReason.RATE_LIMITED,
                provider_engine="claude",
            )
        )
        with patch.object(
            clients.AIFactory, "get_ai_completions_client", return_value=failing
        ):
            response = self._run(app, issuer).post(TURN, json=TURN_BODY)
        assert response.status_code == 429
        assert response.json()["error"] == "provider_rate_limited"


class TestProfileHeader:
    def test_an_api_keys_call_is_served_with_the_named_profile(
        self, issuer: TestClient, factory: MagicMock, seen: dict[str, Any]
    ) -> None:
        _put(issuer)
        response = issuer.post(
            TURN,
            json={**TURN_BODY, "engine": "claude", "model": "claude-sonnet-5-5"},
            headers={PROFILE_HEADER: "user-42"},
        )
        assert response.status_code == 200, response.text
        assert factory.call_args.kwargs["api_keys"] == {"anthropic": USER_ANTHROPIC_KEY}
        assert seen["tags"]["profile_id"] == "user-42"
        assert seen["tags"]["credential_ref"] == "user-42-anthropic"

    @needs_tags
    def test_a_callers_tags_join_the_profiles(
        self, issuer: TestClient, factory: MagicMock, seen: dict[str, Any]
    ) -> None:
        _put(issuer)
        response = issuer.post(
            TURN,
            json={
                **TURN_BODY,
                "engine": "claude",
                "model": "claude-sonnet-5-5",
                "tags": {"customer_id": "c-1"},
            },
            headers={PROFILE_HEADER: "user-42"},
        )
        assert response.status_code == 200, response.text
        assert seen["tags"]["customer_id"] == "c-1"
        assert seen["tags"]["profile_id"] == "user-42"
        assert seen["tags"]["credential_ref"] == "user-42-anthropic"

    def test_structured_and_completions_honor_the_header(
        self, issuer: TestClient
    ) -> None:
        _put(issuer)
        fake = MagicMock()
        fake.asend_structured_output = AsyncMock(
            side_effect=AiProviderRequestError(
                "x",
                status_code=401,
                fallback_reason=AiFallbackReason.AUTH_REJECTED,
                provider_engine="claude",
            )
        )
        fake.asend_prompt_with_result = fake.asend_structured_output
        with patch.object(
            clients.AIFactory, "get_ai_completions_client", return_value=fake
        ) as factory:
            structured = issuer.post(
                STRUCTURED,
                json={
                    "engine": "claude",
                    "model": "claude-sonnet-5-5",
                    "prompt": "hi",
                    "response_schema": {"type": "object", "properties": {}},
                },
                headers={PROFILE_HEADER: "user-42"},
            )
            completion = issuer.post(
                COMPLETIONS,
                json={"engine": "claude", "model": "claude-sonnet-5-5", "prompt": "hi"},
                headers={PROFILE_HEADER: "user-42"},
            )
        assert factory.call_args.kwargs["api_keys"] == {"anthropic": USER_ANTHROPIC_KEY}
        for response in (structured, completion):
            assert response.status_code == 424, response.text
            assert response.json()["error"] == "credential_rejected"
            assert response.json()["credential_ref"] == "user-42-anthropic"

    def test_the_latest_version_is_used_on_every_call(
        self, issuer: TestClient, factory: MagicMock
    ) -> None:
        body = {**TURN_BODY, "engine": "claude", "model": "claude-sonnet-5-5"}
        _put(issuer)
        issuer.post(TURN, json=body, headers={PROFILE_HEADER: "user-42"})
        _put(issuer, deny=[])
        issuer.post(TURN, json=body, headers={PROFILE_HEADER: "user-42"})
        assert factory.call_args.kwargs["config"].deny == []
        assert clients.profile_pool_size() == 2

    def test_an_unknown_profile_is_404_and_nothing_is_built(
        self, issuer: TestClient, factory: MagicMock
    ) -> None:
        response = issuer.post(
            TURN,
            json={**TURN_BODY, "engine": "claude"},
            headers={PROFILE_HEADER: "nobody"},
        )
        assert response.status_code == 404
        assert not factory.called

    def test_another_api_key_cannot_use_this_issuers_profile(
        self, issuer: TestClient, other: TestClient, factory: MagicMock
    ) -> None:
        _put(issuer)
        response = other.post(
            TURN,
            json={**TURN_BODY, "engine": "claude"},
            headers={PROFILE_HEADER: "user-42"},
        )
        assert response.status_code == 404
        assert not factory.called

    @pytest.mark.parametrize(
        ("method", "path"),
        [
            # A batch job outlives the request that holds the key.
            ("POST", "/v1/batches"),
            ("POST", GRANTS),
            ("GET", "/v1/models?engine=claude"),
        ],
    )
    def test_the_header_is_refused_where_it_cannot_be_honored(
        self, issuer: TestClient, method: str, path: str
    ) -> None:
        response = issuer.request(
            method, path, json={}, headers={PROFILE_HEADER: "user-42"}
        )
        assert response.status_code == 400
        assert response.json()["error"] == "model_profile_not_supported"

    def test_a_malformed_header_is_400(self, issuer: TestClient) -> None:
        response = issuer.post(TURN, json=TURN_BODY, headers={PROFILE_HEADER: "bad id"})
        assert response.status_code == 400
        assert response.json()["error"] == "invalid_model_profile"

    def test_no_key_still_answers_401_whatever_the_header_says(
        self, app: FastAPI
    ) -> None:
        response = TestClient(app).post(
            "/v1/embeddings", json={}, headers={PROFILE_HEADER: "user-42"}
        )
        assert response.status_code == 401

    def test_the_pool_is_bounded(
        self, issuer: TestClient, factory: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(clients.PROFILE_POOL_MAX_ENV, "2")
        for index in range(4):
            # Different documents: identical ones with the same keys share a client.
            _put(issuer, f"user-{index}", deny=[f"claude:never-{index}"])
            issuer.post(
                TURN,
                json={**TURN_BODY, "engine": "claude", "model": "claude-sonnet-5-5"},
                headers={PROFILE_HEADER: f"user-{index}"},
            )
        assert clients.profile_pool_size() == 2


class TestErrorBodyWithoutAProfile:
    def test_the_profile_fields_are_absent(self, issuer: TestClient) -> None:
        body = issuer.get(f"{GRANTS}/none").json()
        assert "profile_id" not in body and "credential_ref" not in body

    def test_the_two_profile_id_patterns_agree(self) -> None:
        assert schemas.PROFILE_ID_PATTERN == profiles.PROFILE_ID_PATTERN


class TestSecretBackends:
    def test_file_backend_reads_and_versions_by_mtime(self, secrets_dir: Path) -> None:
        secret = FileSecretBackend(secrets_dir).read("runs", "user-42-anthropic")
        assert secret.key == USER_ANTHROPIC_KEY
        assert secret.version.startswith("mtime-")
        _assert_no_secret(repr(secret))

    def test_file_backend_missing_secret(self, secrets_dir: Path) -> None:
        with pytest.raises(CredentialUnavailableError) as caught:
            FileSecretBackend(secrets_dir).read("runs", "nope")
        assert caught.value.credential_ref == "nope"

    def test_resolver_caches_and_can_read_fresh(self, secrets_dir: Path) -> None:
        import asyncio

        backend = MagicMock(wraps=FileSecretBackend(secrets_dir))
        resolver = SecretResolver(backend, ttl_seconds=60)

        async def run() -> None:
            await resolver.resolve("runs", "user-42-anthropic")
            await resolver.resolve("runs", "user-42-anthropic")
            assert backend.read.call_count == 1
            await resolver.resolve("runs", "user-42-anthropic", fresh=True)
            assert backend.read.call_count == 2
            resolver.forget("runs", "user-42-anthropic")
            await resolver.resolve("runs", "user-42-anthropic")
            assert backend.read.call_count == 3
            with pytest.raises(InvalidCredentialRefError):
                await resolver.resolve("runs", "../x")
            with pytest.raises(InvalidCredentialRefError):
                await resolver.resolve("bad label", "x")

        asyncio.run(run())

    def test_gcp_secret_name_is_prefix_issuer_and_reference(self) -> None:
        backend = GcpSecretBackend("my-project", "aiapi-")
        assert backend.secret_id("muxxy", "user-42-anthropic") == (
            "aiapi-muxxy--user-42-anthropic"
        )
        with pytest.raises(InvalidCredentialRefError):
            backend.secret_id("muxxy", "user.42")

    def _gcp(self, status: int, body: dict[str, Any] | None = None) -> GcpSecretBackend:
        backend = GcpSecretBackend("my-project")
        response = MagicMock(status_code=status)
        response.json.return_value = body or {}
        backend._session = MagicMock()
        backend._session.get.return_value = response
        return backend

    def test_gcp_reads_the_latest_version(self) -> None:
        backend = self._gcp(
            200,
            {
                "name": "projects/1/secrets/aiapi-muxxy--u/versions/7",
                "payload": {"data": base64.b64encode(b"the-key\n").decode()},
            },
        )
        secret = backend.read("muxxy", "u")
        assert (secret.key, secret.version) == ("the-key", "v7")
        url: str = backend._session.get.call_args.args[0]
        assert url == (
            "https://secretmanager.googleapis.com/v1/projects/my-project/"
            "secrets/aiapi-muxxy--u/versions/latest:access"
        )

    @pytest.mark.parametrize("status", [404, 403, 400])
    def test_gcp_missing_or_denied_is_the_callers_424(self, status: int) -> None:
        with pytest.raises(CredentialUnavailableError):
            self._gcp(status).read("muxxy", "u")

    def test_gcp_outage_is_503(self) -> None:
        with pytest.raises(SecretStoreUnavailableError):
            self._gcp(500).read("muxxy", "u")
        backend = self._gcp(200)
        backend._session.get.side_effect = OSError("no route")
        with pytest.raises(SecretStoreUnavailableError):
            backend.read("muxxy", "u")

    def test_backend_from_env(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        assert secret_store.backend_from_env() is None
        monkeypatch.setenv(secret_store.SECRET_BACKEND_ENV, "gcp")
        with pytest.raises(SecretStoreNotConfiguredError):
            secret_store.backend_from_env()
        monkeypatch.setenv(secret_store.SECRET_GCP_PROJECT_ENV, "p")
        assert isinstance(secret_store.backend_from_env(), GcpSecretBackend)
        monkeypatch.setenv(secret_store.SECRET_BACKEND_ENV, "file")
        with pytest.raises(SecretStoreNotConfiguredError):
            secret_store.backend_from_env()
        monkeypatch.setenv(secret_store.SECRET_DIR_ENV, str(tmp_path))
        assert isinstance(secret_store.backend_from_env(), FileSecretBackend)
        monkeypatch.setenv(secret_store.SECRET_BACKEND_ENV, "vault")
        with pytest.raises(SecretStoreNotConfiguredError):
            secret_store.backend_from_env()


# --- Every capability under a profile (1.27.0) ---------------------------------

AWS_SECRET: dict[str, str] = {
    "access_key_id": "AKIAUSER42EXAMPLE0000",
    "secret_access_key": "user-aws-secret-4444",
    "region": "us-west-2",
}
CAPABILITY_PROFILE: dict[str, Any] = {
    "providers": {
        "openai": {"credential_ref": "user-42-openai"},
        "aws": {"credential_ref": "user-42-aws"},
    },
    "images": {"engine": "openai"},
    "videos": {"engine": "nova"},
    "voice": {"engine": "openai"},
}


@pytest.fixture
def capability_profile(issuer: TestClient, secrets_dir: Path) -> None:
    (secrets_dir / "runs" / "user-42-aws").write_text(json.dumps(AWS_SECRET))
    response = issuer.put(f"{PROFILES}/user-42", json=CAPABILITY_PROFILE)
    assert response.status_code in (200, 201), response.text


def _refused_build(recorder: dict[str, Any]) -> Any:
    """A factory that records its arguments, then fails as a rejected key does."""

    def build(*args: Any, **kwargs: Any) -> Any:
        recorder.update(kwargs)
        raise AiProviderConfigurationError("The provider rejected the credentials.")

    return build


def _assert_built_with_the_profile(kwargs: dict[str, Any], provider: str) -> None:
    assert kwargs["credential_id"].startswith("profile-")
    assert kwargs["config"] is not None
    keys: dict[str, Any] = kwargs["api_keys"]
    assert ENV_ANTHROPIC_KEY not in [str(value) for value in keys.values()]
    assert provider in keys


class TestEveryCapability:
    def test_embeddings_use_the_profiles_key(
        self, issuer: TestClient, capability_profile: None
    ) -> None:
        built: dict[str, Any] = {}

        def build(**kwargs: Any) -> Any:
            built.update(kwargs)
            client = MagicMock()
            client.agenerate_embeddings_batch = AsyncMock(
                return_value=[{"embedding": [0.5, 0.25]}]
            )
            return client

        with patch.object(
            clients.AIFactory, "get_ai_embedding_client", side_effect=build
        ):
            response = issuer.post(
                "/v1/embeddings",
                json={"engine": "openai", "inputs": ["hi"]},
                headers={PROFILE_HEADER: "user-42"},
            )
            assert response.status_code == 200, response.text
            assert response.json()["vectors"][0]["embedding"] == [0.5, 0.25]
            _assert_built_with_the_profile(built, "openai")
            assert built["api_keys"]["openai"] == USER_OPENAI_KEY
            # The OpenAI-compatible route takes the same profile.
            compat = issuer.post(
                "/openai/v1/embeddings",
                json={"model": "openai:text-embedding-3-small", "input": "hi"},
                headers={PROFILE_HEADER: "user-42"},
            )
            assert compat.status_code == 200, compat.text
            assert built["model_name"] == "text-embedding-3-small"
        # A profile client is pooled apart from the service's own.
        assert clients.pool_sizes()["embeddings"] == 0
        assert clients.profile_pool_size() == 2

    def test_a_voyage_key_can_be_named(
        self, issuer: TestClient, secrets_dir: Path
    ) -> None:
        # Library 3.40.0 added providers.voyage, elevenlabs, and typesafe.
        (secrets_dir / "runs" / "user-42-voyage").write_text("user-voyage-key-5555")
        document = {"providers": {"voyage": {"credential_ref": "user-42-voyage"}}}
        assert issuer.put(f"{PROFILES}/user-42", json=document).status_code in (
            200,
            201,
        )
        built: dict[str, Any] = {}
        with patch.object(
            clients.AIFactory,
            "get_ai_embedding_client",
            side_effect=_refused_build(built),
        ):
            response = issuer.post(
                "/v1/embeddings",
                json={"engine": "voyage", "inputs": ["hi"]},
                headers={PROFILE_HEADER: "user-42"},
            )
        assert response.status_code == 424
        assert response.json()["credential_ref"] == "user-42-voyage"
        assert built["api_keys"] == {"voyage": "user-voyage-key-5555"}
        assert "user-voyage-key-5555" not in response.text

    def test_an_engine_the_profile_has_no_key_for_is_refused_unbuilt(
        self, issuer: TestClient, capability_profile: None
    ) -> None:
        with patch.object(clients.AIFactory, "get_ai_embedding_client") as build:
            response = issuer.post(
                "/v1/embeddings",
                json={"engine": "google-gemini", "inputs": ["hi"]},
                headers={PROFILE_HEADER: "user-42"},
            )
        assert response.status_code == 424
        assert response.json()["error"] == "profile_missing_credential"
        assert not build.called

    def test_token_count_uses_the_profiles_key(
        self, issuer: TestClient, capability_profile: None, factory: MagicMock
    ) -> None:
        factory.side_effect = None
        factory.return_value.count_tokens.return_value = 7
        response = issuer.post(
            "/v1/tokens/count",
            json={"engine": "openai", "model": "gpt-6.1-sol", "prompt": "hi"},
            headers={PROFILE_HEADER: "user-42"},
        )
        assert response.status_code == 200, response.text
        assert response.json()["token_count"] == 7
        _assert_built_with_the_profile(factory.call_args.kwargs, "openai")

    @pytest.mark.parametrize(
        ("method", "path", "body", "factory_name", "provider", "engine"),
        [
            ("POST", "/v1/images", {"prompt": "a cat"}, "get_ai_images_client",
             "openai", "openai"),
            ("POST", "/v1/videos", {"prompt": "a cat"}, "get_ai_video_client",
             "aws", "nova"),
            ("POST", "/v1/speech", {"text": "hi"}, "get_ai_voice_client",
             "openai", "openai"),
            ("GET", "/v1/voices", None, "get_ai_voice_client", "openai", "openai"),
        ],
    )  # fmt: skip
    def test_media_routes_build_with_the_profiles_keys(
        self,
        issuer: TestClient,
        capability_profile: None,
        method: str,
        path: str,
        body: dict[str, Any] | None,
        factory_name: str,
        provider: str,
        engine: str,
    ) -> None:
        recorder: dict[str, Any] = {}
        with patch.object(
            clients.AIFactory, factory_name, side_effect=_refused_build(recorder)
        ):
            response = issuer.request(
                method, path, json=body, headers={PROFILE_HEADER: "user-42"}
            )
        assert response.status_code == 424, response.text
        payload = response.json()
        assert payload["error"] == "profile_client_unavailable"
        assert payload["credential_ref"] == f"user-42-{provider}"
        assert payload["engine"] == engine
        _assert_built_with_the_profile(recorder, provider)
        _assert_no_secret(response.text)
        assert AWS_SECRET["secret_access_key"] not in response.text

    def test_the_aws_secret_becomes_credentials(
        self, issuer: TestClient, capability_profile: None, factory: MagicMock
    ) -> None:
        response = issuer.post(
            COMPLETIONS,
            json={"engine": "nova", "model": "amazon.nova-pro-v1:0", "prompt": "hi"},
            headers={PROFILE_HEADER: "user-42"},
        )
        kwargs = factory.call_args.kwargs
        credentials = kwargs["api_keys"]["aws"]
        assert credentials.access_key_id == AWS_SECRET["access_key_id"]
        assert credentials.region == "us-west-2"
        assert AWS_SECRET["secret_access_key"] not in repr(kwargs["api_keys"])
        assert AWS_SECRET["secret_access_key"] not in response.text

    @pytest.mark.parametrize(
        "secret",
        [
            "not json",
            json.dumps({"access_key_id": "AKIA0000"}),
            json.dumps({**AWS_SECRET, "extra": "x"}),
            json.dumps(["AKIA0000", "secret"]),
        ],
    )
    def test_an_aws_secret_that_is_not_credentials_is_refused_at_put(
        self, issuer: TestClient, secrets_dir: Path, secret: str
    ) -> None:
        (secrets_dir / "runs" / "user-42-aws").write_text(secret)
        response = issuer.put(f"{PROFILES}/user-42", json=CAPABILITY_PROFILE)
        assert response.status_code == 424
        body = response.json()
        assert body["error"] == "profile_credential_invalid"
        assert body["credential_ref"] == "user-42-aws"
        assert "AKIA0000" not in response.text


# --- Speech to text under a profile (1.41.0) -----------------------------------


class TestTranscriptionsUnderAProfile:
    def test_engines_report_the_keys_the_profile_holds(
        self, issuer: TestClient, capability_profile: None
    ) -> None:
        response = issuer.get(
            "/v1/transcriptions/engines", headers={PROFILE_HEADER: "user-42"}
        )
        assert response.status_code == 200, response.text
        assert response.json() == {
            "engines": ["openai", "google"],
            "available": ["openai"],
        }

    def test_each_engine_gets_the_profiles_key_and_others_are_left_out(
        self, issuer: TestClient, capability_profile: None
    ) -> None:
        seen: dict[str, Any] = {}

        async def transcribe(audio: bytes, mime: str, candidates: Any, **kw: Any):
            seen["candidates"] = list(candidates)
            return AISpeechToTextResult(text="hi", engine="openai", model="m")

        with patch(
            "ai_api_unified_http.routes_v1.aspeech_to_text_with_fallback",
            side_effect=transcribe,
        ):
            response = issuer.post(
                "/v1/transcriptions",
                json={
                    "audio_base64": base64.b64encode(b"audio").decode(),
                    "mime_type": "audio/webm",
                },
                headers={PROFILE_HEADER: "user-42"},
            )
        assert response.status_code == 200, response.text
        assert [(c.engine, c.api_key) for c in seen["candidates"]] == [
            ("openai", USER_OPENAI_KEY)
        ]
        _assert_no_secret(response.text)

    def test_a_profile_with_no_usable_key_is_refused_before_any_call(
        self, issuer: TestClient, capability_profile: None
    ) -> None:
        with patch(
            "ai_api_unified_http.routes_v1.aspeech_to_text_with_fallback"
        ) as transcribe:
            response = issuer.post(
                "/v1/transcriptions",
                json={
                    "audio_base64": base64.b64encode(b"audio").decode(),
                    "mime_type": "audio/webm",
                    "engines": ["google"],
                },
                headers={PROFILE_HEADER: "user-42"},
            )
        assert response.status_code == 400
        assert "no key" in response.json()["detail"]
        assert not transcribe.called


# --- Speech to speech under a profile (1.42.0) ---------------------------------


class TestSpeechToSpeechUnderAProfile:
    @pytest.fixture
    def speech_factory(self) -> Iterator[MagicMock]:
        """The library factory; the fake records the tags each session opens under."""
        fake = FakeSpeechClient()
        opened: list[dict[str, str]] = []
        build_session = fake._open_session_provider

        async def open_session(config: Any) -> Any:
            opened.append(dict(get_observability_context().tags or {}))
            return await build_session(config)

        fake._open_session_provider = open_session  # type: ignore[method-assign]
        fake.opened_tags = opened  # type: ignore[attr-defined]
        with patch.object(
            clients.AIFactory,
            "get_ai_speech_to_speech_client",
            create=True,
            return_value=fake,
        ) as recorder:
            yield recorder

    def test_capabilities_build_with_the_profiles_aws_keys(
        self,
        issuer: TestClient,
        capability_profile: None,
        speech_factory: MagicMock,
    ) -> None:
        response = issuer.get(
            "/v1/speech-to-speech/capabilities", headers={PROFILE_HEADER: "user-42"}
        )
        assert response.status_code == 200, response.text
        kwargs = speech_factory.call_args.kwargs
        _assert_built_with_the_profile(kwargs, "aws")
        assert kwargs["api_keys"]["aws"].access_key_id == AWS_SECRET["access_key_id"]
        assert AWS_SECRET["secret_access_key"] not in response.text

    def test_a_session_is_billed_to_the_profile_and_its_key(
        self, app: FastAPI, capability_profile: None, speech_factory: MagicMock
    ) -> None:
        with TestClient(app).websocket_connect(
            "/v1/speech-to-speech",
            headers={
                "authorization": f"Bearer {ISSUER_KEY}",
                PROFILE_HEADER: "user-42",
            },
        ) as ws:
            ws.send_json({"type": "session.start"})
            assert ws.receive_json()["type"] == "session.started"
            ws.send_json({"type": "session.end"})
            while ws.receive_json()["type"] != "session.ended":
                pass
        _assert_built_with_the_profile(speech_factory.call_args.kwargs, "aws")
        [tags] = speech_factory.return_value.opened_tags
        assert tags["profile_id"] == "user-42"
        assert tags["credential_ref"] == "user-42-aws"

    def test_a_user_tokens_profile_serves_its_session(
        self,
        app: FastAPI,
        issuer: TestClient,
        capability_profile: None,
        speech_factory: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("HTTP_USER_TOKEN_SECRETS", "t" * 64)
        minted = issuer.post(
            "/v1/user-tokens",
            json={
                "user_id": "user-42",
                "capabilities": ["speech_to_speech"],
                "profile_id": "user-42",
            },
        )
        assert minted.status_code == 200, minted.text
        with TestClient(app).websocket_connect("/v1/speech-to-speech") as ws:
            ws.send_json(
                {
                    "type": "session.start",
                    "authorization": f"Bearer {minted.json()['token']}",
                }
            )
            assert ws.receive_json()["type"] == "session.started"
            ws.send_json({"type": "session.end"})
            while ws.receive_json()["type"] != "session.ended":
                pass
        _assert_built_with_the_profile(speech_factory.call_args.kwargs, "aws")
        [tags] = speech_factory.return_value.opened_tags
        assert tags["profile_id"] == "user-42"
