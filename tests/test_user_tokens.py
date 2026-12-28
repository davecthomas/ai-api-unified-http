# tests/test_user_tokens.py

"""
User tokens: what an application's backend hands a signed-in user's browser.

The properties under test are the ones a browser holding the token cannot
change: the user every call is attributed to, the endpoints and models it
opens, its expiry, and its revocation. The completions client is a fake that
records the observability context the call ran in.
"""

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import fakeredis
import openai
import pytest
from ai_api_unified import AIPromptResult, AIRequestCostReport
from ai_api_unified.middleware import get_observability_context
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from ai_api_unified_http import user_tokens
from ai_api_unified_http.app import create_app
from ai_api_unified_http.auth import API_KEYS_ENV
from ai_api_unified_http.rate_limit import RATE_LIMIT_ENV
from ai_api_unified_http.run_grants import RunGrantStore

APP_KEY: str = "web-app-key"
OTHER_KEY: str = "other-app-key"
SECRET: str = "a" * 64
OLD_SECRET: str = "b" * 64
MINT: str = "/v1/user-tokens"
COMPLETIONS: str = "/v1/completions"
PROMPT: dict[str, Any] = {"engine": "claude", "prompt": "hi"}


@pytest.fixture(autouse=True)
def configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(API_KEYS_ENV, f"webapp:{APP_KEY},other:{OTHER_KEY}")
    monkeypatch.setenv(user_tokens.USER_TOKEN_SECRETS_ENV, SECRET)


@pytest.fixture
def seen() -> dict[str, Any]:
    return {}


@pytest.fixture
def pooled(seen: dict[str, Any]) -> Iterator[MagicMock]:
    client = MagicMock()
    client.capabilities.pricing.token_rates = None

    async def prompt(*args: Any, **kwargs: Any) -> AIPromptResult:
        context = get_observability_context()
        seen["caller_id"] = context.caller_id
        seen["tags"] = dict(context.tags or {})
        return AIPromptResult(
            text="ok",
            cost=AIRequestCostReport(
                request_id="t",
                operation="x",
                status="ok",
                started_at_utc=datetime.now(UTC),
                elapsed_ms=1.0,
            ),
        )

    client.asend_prompt_with_result = AsyncMock(side_effect=prompt)
    with patch(
        "ai_api_unified_http.routes_v1.get_completions_client", return_value=client
    ) as getter:
        yield getter


@pytest.fixture
def app() -> FastAPI:
    return create_app()


def _as(app: FastAPI, bearer: str) -> TestClient:
    return TestClient(app, headers={"Authorization": f"Bearer {bearer}"})


def _mint(app: FastAPI, **body: Any) -> str:
    response = _as(app, APP_KEY).post(MINT, json={"user_id": "user-1", **body})
    assert response.status_code == 200, response.text
    return response.json()["token"]


class TestMint:
    def test_without_a_signing_key_minting_answers_503(
        self, app: FastAPI, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(user_tokens.USER_TOKEN_SECRETS_ENV)
        response = _as(app, APP_KEY).post(MINT, json={"user_id": "user-1"})
        assert response.status_code == 503

    def test_the_response_describes_the_token(self, app: FastAPI) -> None:
        body = (
            _as(app, APP_KEY)
            .post(
                MINT,
                json={
                    "user_id": "user-1",
                    "models": ["Claude:claude-opus-5", "auto"],
                    "ttl_seconds": 60,
                },
            )
            .json()
        )
        assert body["token"].startswith("ut_")
        assert body["capabilities"] == ["completions"]
        assert body["models"] == ["claude:claude-opus-5", "auto"]

    @pytest.mark.parametrize(
        "body",
        [
            {"user_id": "user\n2"},
            {"user_id": " padded "},
            {"user_id": "u", "models": ["nope:thing"]},
            {"user_id": "u", "capabilities": ["admin"]},
            {"user_id": "u", "ttl_seconds": 3601},
        ],
    )
    def test_a_bad_request_is_refused(self, app: FastAPI, body: dict[str, Any]) -> None:
        response = _as(app, APP_KEY).post(MINT, json=body)
        assert response.status_code in (400, 422)

    def test_an_unknown_profile_is_refused_at_mint(self, app: FastAPI) -> None:
        response = _as(app, APP_KEY).post(
            MINT, json={"user_id": "u", "profile_id": "missing"}
        )
        assert response.status_code == 404

    def test_a_short_signing_key_stops_startup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(user_tokens.USER_TOKEN_SECRETS_ENV, "short")
        with pytest.raises(user_tokens.UserTokensNotConfiguredError):
            user_tokens.verify_user_token_config()


class TestAttribution:
    def test_the_token_names_the_caller_whatever_the_headers_say(
        self, app: FastAPI, pooled: MagicMock, seen: dict[str, Any]
    ) -> None:
        token: str = _mint(app)
        response = _as(app, token).post(
            COMPLETIONS,
            json=PROMPT,
            headers={"X-Caller-Id": "someone-else", "X-Team-Id": "forged-team"},
        )
        assert response.status_code == 200, response.text
        assert seen["caller_id"] == "webapp:user-1"
        # Team and project drive cost rollups, so a browser cannot set them.
        assert "team" not in seen["tags"]

    def test_openai_user_field_does_not_override_the_token(
        self, app: FastAPI, seen: dict[str, Any]
    ) -> None:
        from ai_api_unified import AIFinishReason, AITurnResult

        client = MagicMock()
        client.capabilities.pricing = None

        async def turn(*args: Any, **kwargs: Any) -> AITurnResult:
            seen["caller_id"] = get_observability_context().caller_id
            return AITurnResult(text="ok", finish_reason=AIFinishReason.COMPLETE)

        client.asend_conversation = AsyncMock(side_effect=turn)
        token: str = _mint(app)
        sdk = openai.OpenAI(
            base_url="http://testserver/openai/v1",
            api_key=token,
            http_client=TestClient(app),
            max_retries=0,
        )
        with patch(
            "ai_api_unified_http.routes_v1.get_completions_client",
            return_value=client,
        ):
            sdk.chat.completions.create(
                model="claude",
                messages=[{"role": "user", "content": "hi"}],
                user="forged",
            )
        assert seen["caller_id"] == "webapp:user-1"


class TestWhatItOpens:
    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("post", "/v1/embeddings"),
            ("post", "/v1/images"),
            ("post", MINT),
            ("post", "/v1/run-grants"),
            ("get", "/v1/costs/summary"),
            ("get", "/v1/admin/cache"),
            ("put", "/v1/profiles/p1"),
        ],
    )
    def test_a_completions_token_opens_nothing_else(
        self, app: FastAPI, method: str, path: str
    ) -> None:
        token: str = _mint(app)
        response = getattr(_as(app, token), method)(path)
        assert response.status_code == 403

    def test_the_model_list_is_always_open(self, app: FastAPI) -> None:
        token: str = _mint(app, capabilities=["embeddings"])
        assert _as(app, token).get("/openai/v1/models").status_code == 200

    def test_a_profile_header_is_refused(self, app: FastAPI) -> None:
        token: str = _mint(app)
        response = _as(app, token).post(
            COMPLETIONS, json=PROMPT, headers={"X-Model-Profile": "p1"}
        )
        assert response.status_code == 403


class TestModels:
    @pytest.mark.parametrize(
        ("allowed", "request_body", "status"),
        [
            (["claude"], {"engine": "claude", "model": "claude-opus-5"}, 200),
            (["claude"], {"engine": "claude"}, 200),
            (
                ["claude:claude-opus-5"],
                {"engine": "claude", "model": "claude-opus-5"},
                200,
            ),
            # An engine default needs the bare engine.
            (["claude:claude-opus-5"], {"engine": "claude"}, 403),
            (["claude"], {"engine": "openai", "model": "gpt-4o"}, 403),
            (["claude"], {"engine": "auto"}, 403),
            (["auto"], {"engine": "auto"}, 200),
        ],
    )
    def test_the_model_list_is_enforced(
        self,
        app: FastAPI,
        pooled: MagicMock,
        allowed: list[str],
        request_body: dict[str, Any],
        status: int,
    ) -> None:
        token: str = _mint(app, models=allowed)
        response = _as(app, token).post(
            COMPLETIONS, json={**request_body, "prompt": "hi"}
        )
        assert response.status_code == status, response.text
        if status == 403:
            pooled.assert_not_called()


class TestVoiceEngines:
    """From 3.6.0 a request names its voice engine, so the list applies to it."""

    @pytest.fixture
    def voice(self) -> Iterator[MagicMock]:
        """Stands in for the pool, and stops the route once it is reached."""
        with patch(
            "ai_api_unified_http.routes_v1.get_voice_client",
            side_effect=HTTPException(status_code=418, detail="reached"),
        ) as getter:
            yield getter

    @staticmethod
    def _call(app: FastAPI, token: str, route: str, named: dict[str, str]) -> Any:
        if route == "/v1/voices":
            return _as(app, token).get(route, params=named)
        said: dict[str, Any] = {"text": "hi"}
        if "dialogue" in route:
            said = {
                "turns": [{"speaker": "Ann", "text": "hi"}],
                "speaker_voices": {"Ann": "Kore"},
            }
        return _as(app, token).post(route, json={**said, **named})

    @pytest.mark.parametrize(
        "route",
        [
            "/v1/speech",
            "/v1/speech/stream",
            "/v1/speech/dialogue",
            "/v1/speech/dialogue/stream",
            "/v1/voices",
        ],
    )
    @pytest.mark.parametrize(
        ("allowed", "named", "opened"),
        [
            (["claude"], {"engine": "elevenlabs"}, False),
            (["claude"], {"engine": "openai", "model": "tts-x"}, False),
            (["openai:gpt-x"], {"engine": "openai", "model": "tts-x"}, False),
            # An engine default needs the bare engine.
            (["openai:tts-x"], {"engine": "openai"}, False),
            (["openai:tts-x"], {"engine": "openai", "model": "tts-x"}, True),
            (["elevenlabs"], {"engine": "ElevenLabs"}, True),
            # No engine named: the deployment's own, as before 3.6.0.
            (["claude"], {}, True),
            (["claude"], {"model": "tts-x"}, True),
            (None, {"engine": "elevenlabs"}, True),
        ],
    )
    def test_a_named_engine_must_be_on_the_list(
        self,
        app: FastAPI,
        voice: MagicMock,
        route: str,
        allowed: list[str] | None,
        named: dict[str, str],
        opened: bool,
    ) -> None:
        token: str = _mint(app, capabilities=["speech"], models=allowed)
        response = self._call(app, token, route, named)
        assert response.status_code == (418 if opened else 403), response.text
        assert voice.called is opened

    @pytest.mark.parametrize("engine", ["openai", "google", "azure", "elevenlabs"])
    def test_a_list_can_name_every_voice_engine(
        self, app: FastAPI, engine: str
    ) -> None:
        assert _mint(app, capabilities=["speech"], models=[engine])


class TestVerification:
    def test_a_tampered_token_is_401(self, app: FastAPI, pooled: MagicMock) -> None:
        token: str = _mint(app)
        payload, signature = token[3:].split(".")
        forged: str = f"ut_{payload[:-2]}AA.{signature}"
        assert _as(app, forged).post(COMPLETIONS, json=PROMPT).status_code == 401

    def test_a_token_signed_with_an_unknown_key_is_401(
        self, app: FastAPI, monkeypatch: pytest.MonkeyPatch, pooled: MagicMock
    ) -> None:
        monkeypatch.setenv(user_tokens.USER_TOKEN_SECRETS_ENV, OLD_SECRET)
        token: str = _mint(app)
        monkeypatch.setenv(user_tokens.USER_TOKEN_SECRETS_ENV, SECRET)
        assert _as(app, token).post(COMPLETIONS, json=PROMPT).status_code == 401

    def test_rotation_keeps_old_tokens_working(
        self, app: FastAPI, monkeypatch: pytest.MonkeyPatch, pooled: MagicMock
    ) -> None:
        monkeypatch.setenv(user_tokens.USER_TOKEN_SECRETS_ENV, OLD_SECRET)
        token: str = _mint(app)
        monkeypatch.setenv(user_tokens.USER_TOKEN_SECRETS_ENV, f"{SECRET},{OLD_SECRET}")
        assert _as(app, token).post(COMPLETIONS, json=PROMPT).status_code == 200

    def test_an_expired_token_is_401(self, app: FastAPI, pooled: MagicMock) -> None:
        token: str = _mint(app, ttl_seconds=1)
        with patch("ai_api_unified_http.user_tokens.time.time", return_value=4e9):
            response = _as(app, token).post(COMPLETIONS, json=PROMPT)
        assert response.status_code == 401

    def test_removing_the_issuing_key_ends_its_tokens(
        self, app: FastAPI, monkeypatch: pytest.MonkeyPatch, pooled: MagicMock
    ) -> None:
        token: str = _mint(app)
        monkeypatch.setenv(API_KEYS_ENV, f"other:{OTHER_KEY}")
        assert _as(app, token).post(COMPLETIONS, json=PROMPT).status_code == 401


class TestRevocation:
    @pytest.fixture
    def app(self) -> FastAPI:
        built: FastAPI = create_app()
        built.state.run_grant_store = RunGrantStore(
            fakeredis.FakeAsyncRedis(decode_responses=True), "test:"
        )
        return built

    def test_revoking_a_user_ends_their_tokens(
        self, app: FastAPI, pooled: MagicMock
    ) -> None:
        token: str = _mint(app)
        assert _as(app, token).post(COMPLETIONS, json=PROMPT).status_code == 200
        revoked = _as(app, APP_KEY).post(f"{MINT}/revoke", json={"user_id": "user-1"})
        assert revoked.status_code == 200
        assert _as(app, token).post(COMPLETIONS, json=PROMPT).status_code == 401

    def test_revocation_is_per_issuer(self, app: FastAPI, pooled: MagicMock) -> None:
        token: str = _mint(app)
        _as(app, OTHER_KEY).post(f"{MINT}/revoke", json={"user_id": "user-1"})
        assert _as(app, token).post(COMPLETIONS, json=PROMPT).status_code == 200

    def test_an_unreachable_redis_fails_closed(
        self, app: FastAPI, pooled: MagicMock
    ) -> None:
        token: str = _mint(app)
        broken = MagicMock()
        broken.get = AsyncMock(side_effect=RedisConnectionError("down"))
        app.state.run_grant_store = RunGrantStore(broken, "test:")
        response = _as(app, token).post(COMPLETIONS, json=PROMPT)
        assert response.status_code == 503

    def test_without_redis_revoking_answers_503(self, pooled: MagicMock) -> None:
        app: FastAPI = create_app()
        response = _as(app, APP_KEY).post(f"{MINT}/revoke", json={"user_id": "user-1"})
        assert response.status_code == 503


def test_each_user_has_their_own_rate_limit(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch, pooled: MagicMock
) -> None:
    monkeypatch.setenv(RATE_LIMIT_ENV, "2")
    # Minting counts against the application's key, not the users'.
    first: str = _mint(app, user_id="user-1")
    second: str = _mint(app, user_id="user-2")
    assert _as(app, first).post(COMPLETIONS, json=PROMPT).status_code == 200
    assert _as(app, first).post(COMPLETIONS, json=PROMPT).status_code == 200
    assert _as(app, first).post(COMPLETIONS, json=PROMPT).status_code == 429
    assert _as(app, second).post(COMPLETIONS, json=PROMPT).status_code == 200


def test_artifacts_belong_to_the_user() -> None:
    from ai_api_unified_http.routes_v1 import _caller_of

    request = MagicMock()
    request.state.user_token = user_tokens.UserToken(
        issuer="webapp",
        user_id="user-1",
        capabilities=("images",),
        models=None,
        profile_id=None,
        issued_at=0,
        expires_at=1,
    )
    assert _caller_of(request) == "webapp:user-1"


class TestFallbackStaysOnTheCheckedModel:
    """A token's model list is checked against the model the request names.

    A fallback would serve the call on a model the list never saw, so a call
    made with a token that has a list never falls back (3.0.0).
    """

    def _fallback_flags(self, getter: MagicMock) -> set[Any]:
        return {
            call.kwargs["fallback"] for call in getter.call_args_list if call.kwargs
        }

    def test_a_token_with_a_model_list_does_not_fall_back(
        self, app: FastAPI, pooled: MagicMock
    ) -> None:
        token: str = _mint(app, models=["claude:claude-sonnet-5-5"])
        response = _as(app, token).post(
            "/v1/completions",
            json={
                "engine": "claude",
                "model": "claude-sonnet-5-5",
                "prompt": "hi",
                "fallback": True,
            },
        )
        assert response.status_code == 200, response.text
        assert self._fallback_flags(pooled) == {False}

    def test_a_token_without_a_model_list_keeps_the_requests_choice(
        self, app: FastAPI, pooled: MagicMock
    ) -> None:
        token: str = _mint(app)
        response = _as(app, token).post(
            "/v1/completions",
            json={"engine": "claude", "prompt": "hi", "fallback": True},
        )
        assert response.status_code == 200, response.text
        assert self._fallback_flags(pooled) == {True}

    def test_an_api_key_keeps_the_requests_choice(
        self, app: FastAPI, pooled: MagicMock
    ) -> None:
        response = _as(app, APP_KEY).post(
            "/v1/completions",
            json={"engine": "claude", "prompt": "hi", "fallback": True},
        )
        assert response.status_code == 200, response.text
        assert self._fallback_flags(pooled) == {True}

    def test_the_openai_route_does_not_fall_back_for_a_token_with_a_list(
        self, app: FastAPI, pooled: MagicMock
    ) -> None:
        # This route always fell back before 3.0.0. Only how the client is
        # built matters here; the fake cannot answer this route's call.
        token: str = _mint(app, models=["claude"])
        TestClient(
            app,
            headers={"Authorization": f"Bearer {token}"},
            raise_server_exceptions=False,
        ).post(
            "/openai/v1/chat/completions",
            json={"model": "claude", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert self._fallback_flags(pooled) == {False}
