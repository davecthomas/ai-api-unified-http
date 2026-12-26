# tests/test_difficulty_routing.py

"""
The difficulty router over HTTP, and the fields that report what it did.

A request that names no model (`engine: "auto"`, or an OpenAI-compatible
request with no model or `model: "auto"`) runs on the configured router. A
request that names a model must run on it, even when a router is configured.
Every completion reports the tier, the thinking level, and the full cost, in
the body and on a stream's last event.
"""

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest
from ai_api_unified import (
    AIFinishReason,
    AIPromptResult,
    AIRequestCostReport,
    AiRouterCompletions,
    AIThinkingLevel,
    AITokenUsage,
    AITurnResult,
)
from ai_api_unified.middleware.request_cost import AIRequestCostLineItem
from ai_api_unified.thinking import AIThinkingResolution
from fastapi.testclient import TestClient
from turn_stream_fake import wire_turn_stream

from ai_api_unified_http import clients
from ai_api_unified_http.app import create_app
from ai_api_unified_http.fallback import (
    outcome_fields,
    report_outcome_fields,
    served_route,
)
from ai_api_unified_http.openai_compat import OUTCOME_KEY, parse_model

# conftest.py's key; tests are not a package, so it is restated here.
TEST_API_KEY: str = "test-suite-key"

USAGE = AITokenUsage(input_tokens=10, output_tokens=5, total_tokens=15)
THINKING = AIThinkingResolution(
    requested=AIThinkingLevel.MEDIUM, applied=AIThinkingLevel.LOW, exact=False
)


def _report(
    *, tier: str | None = "easy", unpriced: int = 0, total: str = "0.0042"
) -> AIRequestCostReport:
    """A cost report for a routed call: a classifier call, then the answer."""
    return AIRequestCostReport(
        request_id="test",
        operation="asend_conversation",
        status="ok",
        started_at_utc=datetime.now(UTC),
        elapsed_ms=1.0,
        served_by_engine="openai",
        served_by_model="gpt-4.1-mini",
        served_by_tier=tier,
        served_by_method="classifier" if tier else None,
        total_usd=Decimal(total),
        classifier_usd=Decimal("0.0002"),
        unpriced_calls=unpriced,
        calls=[
            AIRequestCostLineItem(
                call_id="c1",
                provider="openai",
                provider_engine="openai-decisions",
                operation="classify",
                role="classifier",
                usd_cost=Decimal("0.0002"),
            ),
            AIRequestCostLineItem(
                call_id="c2",
                provider="openai",
                provider_engine="openai",
                model="gpt-4.1-mini",
                operation="asend_conversation",
                usd_cost=Decimal("0.004"),
                served=True,
            ),
        ],
    )


def _routed_turn() -> AITurnResult:
    return AITurnResult(
        text="four",
        finish_reason=AIFinishReason.COMPLETE,
        usage=USAGE,
        provider_engine="openai",
        model_name="gpt-4.1-mini",
        route_tier="easy",
        route_method="classifier",
        thinking=THINKING,
        cost=_report(),
    )


@pytest.fixture
def router_client() -> MagicMock:
    """A pooled router client that answers on the easy tier."""
    client = MagicMock(spec=AiRouterCompletions)
    client.asend_conversation = AsyncMock(return_value=_routed_turn())
    client.asend_prompt_with_result = AsyncMock(
        return_value=AIPromptResult(
            text="four",
            usage=USAGE,
            provider_engine="openai",
            model_name="gpt-4.1-mini",
            route_tier="easy",
            route_method="classifier",
            thinking=THINKING,
            cost=_report(),
        )
    )
    return wire_turn_stream(client)


@pytest.fixture
def priced_client() -> MagicMock:
    """The plain client for the model that answered, carrying no rates."""
    client = MagicMock()
    client.capabilities.pricing = None
    client.asend_conversation = AsyncMock(
        return_value=AITurnResult(
            text="hi", finish_reason=AIFinishReason.COMPLETE, usage=USAGE
        )
    )
    return wire_turn_stream(client)


@pytest.fixture
def pooled(router_client: MagicMock, priced_client: MagicMock) -> Iterator[MagicMock]:
    """Route `auto` to the router, and anything named to the plain client."""

    def getter(engine: str, model: str | None = None, **_: Any) -> MagicMock:
        return router_client if engine == "auto" else priced_client

    with patch(
        "ai_api_unified_http.routes_v1.get_completions_client", side_effect=getter
    ) as patched:
        yield patched


@pytest.fixture
def sdk() -> openai.OpenAI:
    return openai.OpenAI(
        base_url="http://testserver/openai/v1",
        api_key=TEST_API_KEY,
        http_client=TestClient(create_app()),
        max_retries=0,
    )


class TestParseModel:
    @pytest.mark.parametrize("model", [None, "", "auto", "AUTO"])
    def test_no_model_or_auto_routes_completions(self, model: str | None) -> None:
        assert parse_model(model, "completions") == ("auto", None)

    def test_embeddings_still_need_a_model(self) -> None:
        from ai_api_unified_http.openai_compat import OpenAIRequestError

        with pytest.raises(OpenAIRequestError):
            parse_model(None, "embeddings")


class TestCompatRouting:
    @pytest.mark.parametrize("model", [None, "auto"])
    def test_an_unnamed_model_runs_on_the_router(
        self,
        sdk: openai.OpenAI,
        pooled: MagicMock,
        router_client: MagicMock,
        model: str | None,
    ) -> None:
        kwargs: dict[str, Any] = {"model": model} if model else {"model": ""}
        response = sdk.chat.completions.create(
            messages=[{"role": "user", "content": "What is 2 + 2?"}], **kwargs
        )
        assert pooled.call_args_list[0].args[:2] == ("auto", None)
        router_client.asend_conversation.assert_awaited_once()
        # The caller is told the model that answered.
        assert response.model == "openai:gpt-4.1-mini"
        outcome: dict[str, Any] = response.model_extra[OUTCOME_KEY]
        assert outcome["engine"] == "openai"
        assert outcome["model"] == "gpt-4.1-mini"
        assert outcome["route_tier"] == "easy"
        assert outcome["route_method"] == "classifier"
        assert outcome["thinking"] == "low"
        assert outcome["usd_total"] == "0.0042"

    def test_a_routed_call_is_priced_at_the_model_that_answered(
        self, sdk: openai.OpenAI, pooled: MagicMock
    ) -> None:
        sdk.chat.completions.create(
            model="auto", messages=[{"role": "user", "content": "hi"}]
        )
        # The router's own capabilities are its default route's, so pricing
        # asks for a plain client on the answering model.
        assert any(
            call.args[:2] == ("openai", "gpt-4.1-mini")
            for call in pooled.call_args_list
        )

    def test_a_buffered_stream_carries_the_outcome_on_its_last_chunk(
        self, sdk: openai.OpenAI, pooled: MagicMock
    ) -> None:
        stream = sdk.chat.completions.create(
            model="auto",
            messages=[{"role": "user", "content": "hi"}],
            tools=[
                {
                    "type": "function",
                    "function": {"name": "f", "parameters": {"type": "object"}},
                }
            ],
            stream=True,
            stream_options={"include_usage": True},
        )
        chunks = list(stream)
        assert chunks[-1].usage is not None
        assert chunks[-1].model_extra[OUTCOME_KEY]["route_tier"] == "easy"
        assert all(OUTCOME_KEY not in (c.model_extra or {}) for c in chunks[:-1])

    def test_a_named_model_is_not_routed(
        self, sdk: openai.OpenAI, pooled: MagicMock
    ) -> None:
        sdk.chat.completions.create(
            model="claude:claude-sonnet-5-5",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert pooled.call_args_list[0].args[:2] == ("claude", "claude-sonnet-5-5")


class TestNativeRouting:
    def test_auto_completion_reports_tier_thinking_and_total(
        self, client: TestClient, pooled: MagicMock
    ) -> None:
        response = client.post(
            "/v1/completions", json={"engine": "auto", "prompt": "What is 2 + 2?"}
        )
        assert response.status_code == 200
        body = response.json()
        assert (body["engine"], body["model"]) == ("openai", "gpt-4.1-mini")
        assert body["served_by_fallback"] is False
        assert body["route_tier"] == "easy"
        assert body["route_method"] == "classifier"
        assert body["thinking"] == "low"
        assert body["usd_total"] == "0.0042"

    def test_auto_conversation_turn_reports_the_tier(
        self, client: TestClient, pooled: MagicMock
    ) -> None:
        response = client.post(
            "/v1/conversations/turn",
            json={
                "engine": "auto",
                "system_prompt": "Be brief.",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["route_tier"] == "easy"
        assert body["engine"] == "openai"

    def test_a_stream_reports_tier_and_cost_on_done(
        self, client: TestClient, router_client: MagicMock
    ) -> None:
        router_client.send_prompt_streaming = MagicMock(return_value=iter(["4"]))
        with (
            patch(
                "ai_api_unified_http.routes_v1.get_completions_client",
                return_value=router_client,
            ),
            patch(
                "ai_api_unified_http.streaming.report_outcome_fields",
                return_value=report_outcome_fields(_report()),
            ),
        ):
            response = client.post(
                "/v1/completions",
                json={"engine": "auto", "prompt": "hi", "stream": True},
            )
        done: dict[str, Any] = json.loads(
            response.text.strip().split("\n\n")[-1].split("data: ", 1)[1]
        )
        assert done["route_tier"] == "easy"
        assert done["usd_cost"] == "0.004"
        assert done["usd_total"] == "0.0042"


class TestStreamContext:
    """A routed stream sets a context variable at its start and resets it at
    its end. Found live: under a fresh context per step the reset raised."""

    @staticmethod
    def _tagging_stream(var: Any) -> Iterator[str]:
        token = var.set("routed")
        try:
            yield "a"
            yield "b"
        finally:
            var.reset(token)

    def test_a_stream_that_resets_its_own_variable_completes(self) -> None:
        import asyncio
        import contextvars

        from ai_api_unified_http.streaming import iterate_in_one_context

        var: contextvars.ContextVar[str] = contextvars.ContextVar("tag", default="")

        async def drain() -> list[str]:
            return [
                item async for item in iterate_in_one_context(self._tagging_stream(var))
            ]

        assert asyncio.run(drain()) == ["a", "b"]

    def test_per_step_contexts_are_what_broke(self) -> None:
        import asyncio
        import contextvars

        from starlette.concurrency import iterate_in_threadpool

        var: contextvars.ContextVar[str] = contextvars.ContextVar("tag", default="")

        async def drain() -> list[str]:
            return [
                item async for item in iterate_in_threadpool(self._tagging_stream(var))
            ]

        with pytest.raises(ValueError, match="different Context"):
            asyncio.run(drain())

    def test_closing_early_runs_cleanup_in_the_same_context(self) -> None:
        import asyncio
        import contextvars

        from ai_api_unified_http.streaming import iterate_in_one_context

        var: contextvars.ContextVar[str] = contextvars.ContextVar("tag", default="")

        async def first_only() -> str:
            stream = iterate_in_one_context(self._tagging_stream(var))
            item: str = await stream.__anext__()
            # A client disconnect closes the stream after one chunk.
            await stream.aclose()
            return item

        assert asyncio.run(first_only()) == "a"


class TestOutcomeFields:
    def test_a_result_without_the_fields_reads_as_unrouted(self) -> None:
        assert outcome_fields(MagicMock(spec=[])) == {
            "route_tier": None,
            "route_method": None,
            "route_confidence": None,
            "model_pin": None,
            "thinking": None,
            "thinking_resolution": None,
            "usd_total": None,
            # No record: outside an HTTP request there is no id either.
            "request_id": None,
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
            "config_id": None,
            "config_version": None,
        }

    def test_an_unpriced_call_leaves_the_total_null(self) -> None:
        turn: AITurnResult = _routed_turn().model_copy(
            update={"cost": _report(unpriced=1)}
        )
        assert outcome_fields(turn)["usd_total"] is None

    def test_a_cache_hit_costs_nothing(self) -> None:
        turn: AITurnResult = _routed_turn().model_copy(update={"cache_hit": True})
        assert outcome_fields(turn)["usd_total"] == "0"

    def test_a_stream_report_names_the_answering_calls_cost(self) -> None:
        fields: dict[str, Any] = report_outcome_fields(_report())
        assert fields["usd_cost"] == "0.004"
        assert fields["usd_total"] == "0.0042"
        assert fields["route_tier"] == "easy"


class TestServedRoute:
    def test_a_router_reports_the_answering_model(self) -> None:
        route = served_route(
            MagicMock(spec=AiRouterCompletions), "auto", None, "openai", "gpt-4.1"
        )
        assert (route.engine, route.model, route.routed) == ("openai", "gpt-4.1", True)
        assert route.served_by_fallback is False

    def test_auto_without_a_router_reports_the_default_model(self) -> None:
        # No router configured: `auto` runs on the default model, which the
        # result names.
        route = served_route(MagicMock(), "auto", None, "claude", "claude-opus-5")
        assert (route.engine, route.model) == ("claude", "claude-opus-5")


class TestClientBuilding:
    def test_auto_builds_the_configured_client_with_no_engine(self) -> None:
        clients.reset_pools()
        with patch.object(
            clients.AIFactory, "get_ai_completions_client", return_value=MagicMock()
        ) as factory:
            clients.get_completions_client("auto", None, fallback=True)
        kwargs: dict[str, Any] = factory.call_args.kwargs
        assert "completions_engine" not in kwargs
        assert "model_name" not in kwargs
        # None reads the configured chain, the router's default route.
        assert kwargs["fallbacks"] is None
        clients.reset_pools()

    def test_a_named_engine_is_built_without_the_configured_router(self) -> None:
        clients.reset_pools()
        document = MagicMock()
        settings = MagicMock()
        settings.get_setting.return_value = '{"tiers": []}'
        settings.get_models_config.return_value = document
        with (
            patch.object(clients, "EnvSettings", return_value=settings),
            patch.object(
                clients.AIFactory,
                "get_ai_completions_client",
                return_value=MagicMock(),
            ) as factory,
        ):
            clients.get_completions_client("claude", "claude-opus-5")
        document.model_copy.assert_called_once_with(update={"router": None})
        assert factory.call_args.kwargs["config"] is document.model_copy.return_value
        clients.reset_pools()

    def test_with_no_router_a_named_engine_reads_the_process_settings(self) -> None:
        clients.reset_pools()
        with patch.object(
            clients.AIFactory, "get_ai_completions_client", return_value=MagicMock()
        ) as factory:
            clients.get_completions_client("claude", "claude-opus-5")
        assert "config" not in factory.call_args.kwargs
        clients.reset_pools()

    def test_a_profile_routes_on_its_whole_document(self) -> None:
        clients.reset_pools()
        scope = MagicMock()
        scope.issuer, scope.content_hash, scope.credential_id = "app", "h", "c"
        with patch.object(
            clients.AIFactory, "get_ai_completions_client", return_value=MagicMock()
        ) as factory:
            clients.get_completions_client("auto", None, fallback=True, scope=scope)
        kwargs: dict[str, Any] = factory.call_args.kwargs
        # The router section is kept, unlike a pinned call's factory_config.
        assert kwargs["config"] is scope.config
        assert kwargs["api_keys"] is scope.api_keys
        scope.require_engine.assert_not_called()
        clients.reset_pools()
