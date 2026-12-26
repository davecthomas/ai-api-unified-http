# tests/test_classify.py

"""
The classify routes: choice, predicate, score, and what an engine can answer.

The classifier under test is a subclass of the library's own base class that
overrides only the provider hooks. The question's validation, the cut to
what the engine reads, the response cache, the cost record and the result's
stamping are the library's, as they are for a real engine, so the routes
are checked against what the library does and not against a mock of it.
"""

from typing import Any
from unittest.mock import patch

import pytest
from ai_api_unified import AIBaseClassifier, AITokenUsage
from ai_api_unified.ai_base import (
    AIClassificationChoice,
    AIClassificationLevel,
    AIClassificationResult,
    AIClassifierCapabilitiesBase,
)
from fastapi.testclient import TestClient

from ai_api_unified_http import clients, profiles, user_tokens
from ai_api_unified_http.app import create_app
from ai_api_unified_http.request_record import REQUEST_ID_HEADER
from ai_api_unified_http.user_tokens import USER_TOKEN_SECRETS_ENV

KEY: str = "test-suite-key"
USAGE = AITokenUsage(input_tokens=40, output_tokens=3, total_tokens=43)
CHOICES: list[dict[str, str]] = [
    {"value": "billing", "description": "About an invoice or a charge."},
    {"value": "outage", "description": "Something is down."},
]
LEVELS: list[dict[str, str]] = [
    {"label": "low"},
    {"label": "medium"},
    {"label": "high"},
]


class FakeClassifier(AIBaseClassifier):
    """The library's classifier with the provider replaced."""

    PROVIDER_ENGINE_TOKEN = "openai-decisions"

    def __init__(
        self,
        *,
        supports_async: bool = True,
        supports_predicate: bool = True,
        max_choices: int | None = None,
        refused: bool = False,
    ) -> None:
        super().__init__(model="gpt-6-luna")
        self._capabilities = AIClassifierCapabilitiesBase(
            supports_choice=True,
            supports_predicate=supports_predicate,
            supports_score=True,
            supports_async=supports_async,
            max_choices=max_choices,
            max_input_chars=6000,
        )
        self._refused: bool = refused
        self.calls: list[dict[str, Any]] = []

    @property
    def capabilities(self) -> AIClassifierCapabilitiesBase:
        return self._capabilities

    @property
    def list_model_names(self) -> list[str]:
        return ["gpt-6-luna"]

    def _answer(self, kind: str, **seen: Any) -> AIClassificationResult:
        self.calls.append({"kind": kind, **seen})
        common: dict[str, Any] = {
            "usage": USAGE,
            "token_source": "provider",
            "raw_text": '{"answer": 1}',
            "refused": self._refused,
            # As the library's engines do; left out, the base class guesses
            # a label from the class's module.
            "provider_engine": self.PROVIDER_ENGINE_TOKEN,
        }
        if self._refused:
            return AIClassificationResult(question_type=kind, **common)
        if kind == "choice":
            return AIClassificationResult(
                question_type="choice",
                choice=seen["choices"][0].value,
                confidence=0.91,
                probabilities={"billing": 0.91, "outage": 0.09},
                **common,
            )
        if kind == "predicate":
            return AIClassificationResult(
                question_type="predicate", probability=0.8, **common
            )
        return AIClassificationResult(
            question_type="score", choice="high", score=1.0, **common
        )

    def _classify_choice_provider(
        self,
        str_text: str,
        list_choices: list[AIClassificationChoice],
        *,
        instructions: str | None,
        request_timeout_seconds: float | None,
    ) -> AIClassificationResult:
        return self._answer(
            "choice",
            text=str_text,
            choices=list_choices,
            instructions=instructions,
            timeout=request_timeout_seconds,
            mode="sync",
        )

    async def _aclassify_choice_provider(
        self,
        str_text: str,
        list_choices: list[AIClassificationChoice],
        *,
        instructions: str | None,
        request_timeout_seconds: float | None,
    ) -> AIClassificationResult:
        return self._answer(
            "choice",
            text=str_text,
            choices=list_choices,
            instructions=instructions,
            timeout=request_timeout_seconds,
            mode="async",
        )

    async def _aclassify_predicate_provider(
        self, str_text: str, *, instructions: str, request_timeout_seconds: float | None
    ) -> AIClassificationResult:
        return self._answer("predicate", text=str_text, instructions=instructions)

    async def _aclassify_score_provider(
        self,
        str_text: str,
        list_levels: list[AIClassificationLevel],
        *,
        instructions: str | None,
        request_timeout_seconds: float | None,
    ) -> AIClassificationResult:
        return self._answer("score", text=str_text, levels=list_levels)


@pytest.fixture
def classifier() -> FakeClassifier:
    return FakeClassifier()


@pytest.fixture
def pooled(classifier: FakeClassifier) -> Any:
    with patch(
        "ai_api_unified_http.routes_classify.get_classifier_client",
        return_value=classifier,
    ) as built:
        yield built


class TestChoice:
    def test_the_answer_is_one_of_the_options(
        self, client: TestClient, classifier: FakeClassifier, pooled: Any
    ) -> None:
        response = client.post(
            "/v1/classify/choice",
            json={
                "engine": "openai-decisions",
                "text": "I was charged twice",
                "choices": CHOICES,
                "instructions": "Pick the queue.",
                "request_timeout_seconds": 5,
            },
        )
        assert response.status_code == 200, response.text
        body: dict[str, Any] = response.json()
        assert body["question_type"] == "choice"
        assert body["choice"] == "billing"
        assert body["confidence"] == 0.91
        assert body["probabilities"] == {"billing": 0.91, "outage": 0.09}
        assert body["refused"] is False
        assert body["usage"]["input_tokens"] == 40
        assert body["token_source"] == "provider"
        assert (body["engine"], body["model"]) == ("openai-decisions", "gpt-6-luna")
        assert body["latency_ms"] >= 0
        [call] = classifier.calls
        assert call["text"] == "I was charged twice"
        assert [choice.value for choice in call["choices"]] == ["billing", "outage"]
        assert call["choices"][0].description == "About an invoice or a charge."
        assert (call["instructions"], call["timeout"]) == ("Pick the queue.", 5)
        pooled.assert_called_once_with("openai-decisions", None, scope=None)

    def test_the_answer_carries_the_requests_id_and_record(
        self, client: TestClient, pooled: Any
    ) -> None:
        response = client.post(
            "/v1/classify/choice",
            json={"text": "it is down", "choices": CHOICES},
            headers={REQUEST_ID_HEADER: "ticket:77"},
        )
        assert response.status_code == 200, response.text
        body: dict[str, Any] = response.json()
        assert body["request_id"] == "ticket:77"
        assert body["request_operation"] == "classify_choice"
        [call] = body["calls"]
        assert call["served"] is True
        assert call["input_tokens"] == 40

    def test_an_engine_without_an_async_call_runs_its_sync_one(
        self, client: TestClient
    ) -> None:
        sync_only = FakeClassifier(supports_async=False)
        with patch(
            "ai_api_unified_http.routes_classify.get_classifier_client",
            return_value=sync_only,
        ):
            response = client.post(
                "/v1/classify/choice",
                json={"text": "it is down", "choices": CHOICES},
                headers={REQUEST_ID_HEADER: "sync-1"},
            )
        assert response.status_code == 200, response.text
        assert [call["mode"] for call in sync_only.calls] == ["sync"]
        # The worker thread carries the request's context.
        assert response.json()["request_id"] == "sync-1"
        assert response.json()["calls"]

    def test_the_same_question_again_is_a_cache_hit_that_costs_nothing(
        self, client: TestClient, classifier: FakeClassifier, pooled: Any
    ) -> None:
        body: dict[str, Any] = {"text": "it is down", "choices": CHOICES}
        first = client.post("/v1/classify/choice", json=body).json()
        second = client.post("/v1/classify/choice", json=body).json()
        assert (first["cache_hit"], second["cache_hit"]) == (False, True)
        assert second["usd_cost"] == "0"
        assert second["choice"] == first["choice"]
        assert len(classifier.calls) == 1

    def test_cache_off_asks_the_provider_every_time(
        self, client: TestClient, classifier: FakeClassifier, pooled: Any
    ) -> None:
        body: dict[str, Any] = {"text": "it is down", "choices": CHOICES}
        client.post("/v1/classify/choice", json=body)
        fresh = client.post("/v1/classify/choice", json={**body, "cache": "off"})
        assert fresh.json()["cache_hit"] is False
        assert len(classifier.calls) == 2
        # Nothing was stored by the call that turned it off, and nothing it
        # set outlives its request: the next plain call hits the first answer.
        assert client.post("/v1/classify/choice", json=body).json()["cache_hit"]
        assert len(classifier.calls) == 2

    def test_cache_bypass_replaces_the_stored_answer(
        self, client: TestClient, classifier: FakeClassifier, pooled: Any
    ) -> None:
        body: dict[str, Any] = {"text": "it is down", "choices": CHOICES}
        client.post("/v1/classify/choice", json=body)
        again = client.post("/v1/classify/choice", json={**body, "cache": "bypass"})
        assert again.json()["cache_hit"] is False
        assert len(classifier.calls) == 2

    def test_an_unknown_cache_option_is_refused(self, client: TestClient) -> None:
        response = client.post(
            "/v1/classify/choice",
            json={"text": "x", "choices": CHOICES, "cache": "sometimes"},
        )
        assert response.status_code == 422

    def test_a_refusal_is_an_answer_not_an_error(self, client: TestClient) -> None:
        with patch(
            "ai_api_unified_http.routes_classify.get_classifier_client",
            return_value=FakeClassifier(refused=True),
        ):
            response = client.post(
                "/v1/classify/choice", json={"text": "x", "choices": CHOICES}
            )
        assert response.status_code == 200, response.text
        assert response.json()["refused"] is True
        assert response.json()["choice"] is None

    def test_repeated_values_are_the_callers_mistake(
        self, client: TestClient, classifier: FakeClassifier, pooled: Any
    ) -> None:
        response = client.post(
            "/v1/classify/choice",
            json={"text": "x", "choices": [{"value": "a"}, {"value": "a"}]},
        )
        assert response.status_code == 400
        assert "distinct" in response.json()["detail"]
        assert classifier.calls == []

    def test_more_options_than_the_engine_takes_is_a_400(
        self, client: TestClient
    ) -> None:
        with patch(
            "ai_api_unified_http.routes_classify.get_classifier_client",
            return_value=FakeClassifier(max_choices=2),
        ):
            response = client.post(
                "/v1/classify/choice",
                json={
                    "text": "x",
                    "choices": [{"value": "a"}, {"value": "b"}, {"value": "c"}],
                },
            )
        assert response.status_code == 400
        assert "at most 2" in response.json()["detail"]

    def test_one_option_is_refused_by_the_schema(self, client: TestClient) -> None:
        response = client.post(
            "/v1/classify/choice", json={"text": "x", "choices": [{"value": "a"}]}
        )
        assert response.status_code == 422

    def test_a_stated_purpose_and_tags_are_checked_first(
        self, client: TestClient, classifier: FakeClassifier, pooled: Any
    ) -> None:
        response = client.post(
            "/v1/classify/choice",
            json={"text": "x", "choices": CHOICES, "tags": {"team": "x"}},
        )
        assert response.status_code == 400
        assert response.json()["error"] == "invalid_tags"
        assert classifier.calls == []


class TestPredicate:
    def test_the_answer_is_a_probability(
        self, client: TestClient, classifier: FakeClassifier, pooled: Any
    ) -> None:
        response = client.post(
            "/v1/classify/predicate",
            json={"text": "refund me now", "instructions": "Is the writer angry?"},
        )
        assert response.status_code == 200, response.text
        body: dict[str, Any] = response.json()
        assert (body["question_type"], body["probability"]) == ("predicate", 0.8)
        assert body["choice"] is None
        assert classifier.calls[0]["instructions"] == "Is the writer angry?"

    def test_the_condition_is_required(self, client: TestClient) -> None:
        response = client.post("/v1/classify/predicate", json={"text": "x"})
        assert response.status_code == 422

    def test_an_engine_that_cannot_answer_it_is_a_400(self, client: TestClient) -> None:
        with patch(
            "ai_api_unified_http.routes_classify.get_classifier_client",
            return_value=FakeClassifier(supports_predicate=False),
        ):
            response = client.post(
                "/v1/classify/predicate",
                json={"text": "x", "instructions": "Is it?"},
            )
        assert response.status_code == 400
        assert "classify_predicate" in response.json()["detail"]


class TestScore:
    def test_the_answer_is_a_level_and_its_position(
        self, client: TestClient, classifier: FakeClassifier, pooled: Any
    ) -> None:
        response = client.post(
            "/v1/classify/score", json={"text": "the site is down", "levels": LEVELS}
        )
        assert response.status_code == 200, response.text
        body: dict[str, Any] = response.json()
        assert (body["question_type"], body["choice"], body["score"]) == (
            "score",
            "high",
            1.0,
        )
        assert [level.label for level in classifier.calls[0]["levels"]] == [
            "low",
            "medium",
            "high",
        ]


class TestCapabilities:
    def test_it_says_what_the_engine_answers(
        self, client: TestClient, classifier: FakeClassifier, pooled: Any
    ) -> None:
        response = client.get(
            "/v1/classify/capabilities", params={"engine": "openai-decisions"}
        )
        assert response.status_code == 200, response.text
        assert response.json() == {
            "engine": "openai-decisions",
            "model": "gpt-6-luna",
            "supports_choice": True,
            "supports_predicate": True,
            "supports_score": True,
            "supports_images": False,
            "max_choices": None,
            "max_input_chars": 6000,
            "pricing": None,
        }
        assert classifier.calls == []


class TestTheClient:
    def test_the_deployments_classifier_is_built_once(self) -> None:
        built: list[dict[str, Any]] = []

        def factory(**kwargs: Any) -> FakeClassifier:
            built.append(kwargs)
            return FakeClassifier()

        clients.reset_pools()
        with patch.object(
            clients.AIFactory, "get_ai_classifier_client", side_effect=factory
        ):
            first = clients.get_classifier_client(None, None)
            assert clients.get_classifier_client(None, None) is first
            assert clients.get_classifier_client("jev", None) is not first
        assert built == [
            {"classifier_engine": None, "model_name": None},
            {"classifier_engine": "jev", "model_name": None},
        ]
        clients.reset_pools()

    def test_an_engine_with_no_key_is_a_503_not_a_500(self, client: TestClient) -> None:
        clients.reset_pools()
        with patch.object(
            clients.AIFactory,
            "get_ai_classifier_client",
            side_effect=ValueError("OPENAI_API_KEY is not set"),
        ):
            response = client.post(
                "/v1/classify/choice", json={"text": "x", "choices": CHOICES}
            )
        assert response.status_code == 503, response.text
        assert response.json()["error"] == "provider_not_configured"


class TestWhoMayCall:
    def test_the_routes_take_a_model_profile(self) -> None:
        assert {
            "/v1/classify/choice",
            "/v1/classify/predicate",
            "/v1/classify/score",
            "/v1/classify/capabilities",
        } <= profiles.PROFILE_PATHS

    def test_a_user_token_needs_the_classification_capability(
        self, monkeypatch: pytest.MonkeyPatch, classifier: FakeClassifier, pooled: Any
    ) -> None:
        monkeypatch.setenv(USER_TOKEN_SECRETS_ENV, "classify-secret-0123456789abcdef")
        http = TestClient(create_app())
        admin: dict[str, str] = {"Authorization": f"Bearer {KEY}"}

        def mint(**fields: Any) -> dict[str, str]:
            minted = http.post(
                "/v1/user-tokens", json={"user_id": "user-7", **fields}, headers=admin
            )
            assert minted.status_code == 200, minted.text
            return {"Authorization": f"Bearer {minted.json()['token']}"}

        body: dict[str, Any] = {"text": "x", "choices": CHOICES}
        without = http.post(
            "/v1/classify/choice", json=body, headers=mint(capabilities=["completions"])
        )
        assert without.status_code == 403
        allowed = http.post(
            "/v1/classify/choice",
            json=body,
            headers=mint(capabilities=["classification"]),
        )
        assert allowed.status_code == 200, allowed.text

        # A token limited to a list of models names its engine, and the list
        # is checked.
        limited: dict[str, str] = mint(
            capabilities=["classification"], models=["openai-decisions"]
        )
        unnamed = http.post("/v1/classify/choice", json=body, headers=limited)
        assert unnamed.status_code == 403
        assert "must name its engine" in unnamed.json()["detail"]
        other = http.post(
            "/v1/classify/choice", json={**body, "engine": "claude"}, headers=limited
        )
        assert other.status_code == 403
        named = http.post(
            "/v1/classify/choice",
            json={**body, "engine": "openai-decisions"},
            headers=limited,
        )
        assert named.status_code == 200, named.text

    def test_the_capability_opens_only_its_own_routes(self) -> None:
        assert user_tokens.CAPABILITY_ROUTES["classification"] == {
            ("POST", "/v1/classify/choice"),
            ("POST", "/v1/classify/predicate"),
            ("POST", "/v1/classify/score"),
            ("GET", "/v1/classify/capabilities"),
        }
