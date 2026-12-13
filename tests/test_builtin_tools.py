# tests/test_builtin_tools.py

"""
Built-in tools: web search and web fetch, run by the provider.

The library decides whether a model has a kind and runs it; these tests
cover what the service adds around that. A deployment offers no kind until
HTTP_BUILTIN_TOOLS names it, a refused request never reaches a client, the
fee of the answering call joins `usd_cost`, and what the tools did (uses,
sources) reaches the caller on every path: buffered, streamed, completion
and conversation turn.
"""

import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from ai_api_unified import (
    AIBuiltinTool,
    AIBuiltinToolKind,
    AIBuiltinToolOption,
    AIFinishReason,
    AiProviderCapabilityUnsupportedError,
    AIRequestCostLineItem,
    AIRequestCostReport,
    AISource,
    AITokenUsage,
    AITurnResult,
)
from fastapi import HTTPException
from fastapi.testclient import TestClient
from turn_stream_fake import wire_turn_stream

from ai_api_unified_http.app import create_app
from ai_api_unified_http.builtin_tools import (
    BUILTIN_TOOLS_ENV,
    builtin_tool_fields,
    enabled_builtin_tools,
    requested_builtin_tools,
    with_builtin_fee,
)
from ai_api_unified_http.schemas import BuiltinToolKind, BuiltinToolOption

COMPLETIONS: str = "/v1/completions"
STRUCTURED: str = "/v1/structured"
TURN: str = "/v1/conversations/turn"
MODELS: str = "/v1/models"

USAGE = AITokenUsage(input_tokens=1000, output_tokens=100, total_tokens=1100)
TOKEN_COST: Decimal = Decimal("0.0042")
SEARCH_FEE: Decimal = Decimal("0.02")
SOURCES: list[AISource] = [
    AISource(url="https://pypi.org/project/ai-api-unified/", title="ai-api-unified"),
    AISource(url="https://example.com/notes"),
]


def _report(fee: Decimal | None) -> AIRequestCostReport:
    """The cost report of a call that searched twice."""
    return AIRequestCostReport(
        request_id="test",
        operation="asend_conversation",
        status="ok",
        started_at_utc=datetime.now(UTC),
        elapsed_ms=1.0,
        calls=[
            AIRequestCostLineItem(
                call_id="c1",
                provider="anthropic",
                provider_engine="claude",
                model="claude-sonnet-5-5",
                operation="asend_conversation",
                usd_cost=TOKEN_COST + (fee or Decimal(0)),
                served=True,
                builtin_tool_uses={"web_search": 2},
                builtin_tool_usd=fee,
            )
        ],
    )


def _searched_turn(
    fee: Decimal | None = SEARCH_FEE,
    finish_reason: AIFinishReason = AIFinishReason.COMPLETE,
) -> AITurnResult:
    return AITurnResult(
        text="ai-api-unified 4.15.0 is the latest release.",
        finish_reason=finish_reason,
        raw_content=[{"type": "text", "text": "ai-api-unified 4.15.0"}],
        usage=USAGE,
        builtin_tool_uses={"web_search": 2},
        sources=SOURCES,
        cost=_report(fee),
    )


@pytest.fixture
def offered(monkeypatch: pytest.MonkeyPatch) -> None:
    """A deployment that offers both kinds."""
    monkeypatch.setenv(BUILTIN_TOOLS_ENV, "web_search, web_fetch")


@pytest.fixture
def fake_client() -> MagicMock:
    client = MagicMock()
    client.model_name = "claude-sonnet-5-5"
    client.capabilities.pricing.token_rates = object()
    client.capabilities.pricing.compute_token_cost.return_value = TOKEN_COST
    client.capabilities.builtin_tools = (
        AIBuiltinToolKind.WEB_SEARCH,
        AIBuiltinToolKind.WEB_FETCH,
    )
    client.capabilities.builtin_tool_options = tuple(AIBuiltinToolOption)
    client.asend_conversation = AsyncMock(return_value=_searched_turn())
    client.extend_messages_with_turn.side_effect = lambda messages, turn: [
        *messages,
        {"role": "assistant", "content": turn.raw_content},
    ]
    return wire_turn_stream(client)


@pytest.fixture
def pooled(fake_client: MagicMock):
    with patch(
        "ai_api_unified_http.routes_v1.get_completions_client",
        return_value=fake_client,
    ) as getter:
        yield getter


def _events(body: str) -> list[tuple[str, dict[str, Any]]]:
    """An SSE body as (event, data) pairs, keepalive comments dropped."""
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        lines: list[str] = [line for line in block.splitlines() if line]
        name: str = next(
            (line[len("event: ") :] for line in lines if line.startswith("event: ")),
            "",
        )
        data: str = "".join(
            line[len("data: ") :] for line in lines if line.startswith("data: ")
        )
        if name:
            events.append((name, json.loads(data)))
    return events


def test_the_schema_names_the_librarys_kinds_and_options() -> None:
    assert set(BuiltinToolKind.__args__) == {kind.value for kind in AIBuiltinToolKind}
    assert set(BuiltinToolOption.__args__) == {
        option.value for option in AIBuiltinToolOption
    }


class TestTheSetting:
    def test_unset_offers_nothing(self) -> None:
        assert enabled_builtin_tools() == frozenset()

    def test_names_are_read_loosely(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(BUILTIN_TOOLS_ENV, " WEB_SEARCH ,, ")
        assert enabled_builtin_tools() == {AIBuiltinToolKind.WEB_SEARCH}

    def test_a_misspelled_kind_stops_startup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Left running, the misspelled tool would just be off, with nothing
        # to say why.
        monkeypatch.setenv(BUILTIN_TOOLS_ENV, "web-search")
        with pytest.raises(ValueError, match="web-search"), TestClient(create_app()):
            pass


class TestRefusals:
    def test_a_deployment_that_offers_none_refuses_before_any_client(
        self, client: TestClient, pooled: MagicMock
    ) -> None:
        response = client.post(
            COMPLETIONS,
            json={"engine": "claude", "prompt": "hi", "builtin_tools": ["web_search"]},
        )
        assert response.status_code == 400
        assert "does not offer the built-in tool 'web_search'" in response.text
        assert "It offers: none" in response.text
        pooled.assert_not_called()

    def test_only_the_offered_kinds_are_allowed(
        self,
        client: TestClient,
        pooled: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(BUILTIN_TOOLS_ENV, "web_search")
        response = client.post(
            TURN,
            json={
                "engine": "claude",
                "system_prompt": "s",
                "messages": [{"role": "user", "content": "read https://x.dev"}],
                "builtin_tools": ["web_fetch"],
            },
        )
        assert response.status_code == 400
        assert "It offers: web_search." in response.text

    def test_an_unknown_kind_is_a_validation_error(
        self, client: TestClient, pooled: MagicMock, offered: None
    ) -> None:
        response = client.post(
            COMPLETIONS,
            json={"engine": "claude", "prompt": "hi", "builtin_tools": ["code_exec"]},
        )
        assert response.status_code == 422

    @pytest.mark.parametrize(
        ("tools", "reason"),
        [
            (["web_search", {"kind": "web_search"}], "lists 'web_search' twice"),
            (
                [{"kind": "web_search", "allowed_domains": ["https://pypi.org"]}],
                "not a bare domain",
            ),
            (
                [
                    {
                        "kind": "web_search",
                        "allowed_domains": ["pypi.org"],
                        "blocked_domains": ["example.com"],
                    }
                ],
                "not both",
            ),
        ],
    )
    def test_the_librarys_rules_for_an_entry_are_a_400(
        self,
        client: TestClient,
        pooled: MagicMock,
        offered: None,
        tools: list[Any],
        reason: str,
    ) -> None:
        response = client.post(
            COMPLETIONS,
            json={"engine": "claude", "prompt": "hi", "builtin_tools": tools},
        )
        assert response.status_code == 400
        assert reason in response.json()["detail"]
        pooled.assert_not_called()

    @pytest.mark.parametrize("field", ["allowed_domains", "blocked_domains"])
    def test_an_empty_domain_list_is_refused(
        self, client: TestClient, pooled: MagicMock, offered: None, field: str
    ) -> None:
        # The library reads an empty list as no filter: an empty allow list
        # would search everywhere.
        response = client.post(
            COMPLETIONS,
            json={
                "engine": "claude",
                "prompt": "hi",
                "builtin_tools": [{"kind": "web_fetch", field: []}],
            },
        )
        assert response.status_code == 422
        pooled.assert_not_called()

    def test_structured_output_refuses_rather_than_ignores_them(
        self, client: TestClient, pooled: MagicMock, offered: None
    ) -> None:
        response = client.post(
            STRUCTURED,
            json={
                "engine": "claude",
                "prompt": "latest release?",
                "response_schema": {"type": "object"},
                "builtin_tools": ["web_search"],
            },
        )
        assert response.status_code == 400
        assert "runs no built-in tools" in response.json()["detail"]
        pooled.assert_not_called()

    def test_a_max_uses_below_one_is_a_validation_error(
        self, client: TestClient, offered: None
    ) -> None:
        response = client.post(
            COMPLETIONS,
            json={
                "engine": "claude",
                "prompt": "hi",
                "builtin_tools": [{"kind": "web_search", "max_uses": 0}],
            },
        )
        assert response.status_code == 422

    def test_a_model_without_the_kind_is_the_callers_400(
        self,
        client: TestClient,
        pooled: MagicMock,
        fake_client: MagicMock,
        offered: None,
    ) -> None:
        fake_client.asend_conversation.side_effect = (
            AiProviderCapabilityUnsupportedError(
                "AiOpenAICompletions model 'gpt-4.1' does not have the built-in "
                "tool web_fetch. Built-in tools this model has: none."
            )
        )
        response = client.post(
            COMPLETIONS,
            json={"engine": "openai", "prompt": "hi", "builtin_tools": ["web_fetch"]},
        )
        assert response.status_code == 400
        assert "Built-in tools this model has: none" in response.text

    def test_a_run_grant_is_refused(self, offered: None) -> None:
        with pytest.raises(HTTPException) as refused:
            requested_builtin_tools(["web_search"], grant=object())
        assert refused.value.status_code == 403


class TestCompletions:
    def test_the_tools_reach_the_library_and_the_answer_says_what_they_did(
        self,
        client: TestClient,
        pooled: MagicMock,
        fake_client: MagicMock,
        offered: None,
    ) -> None:
        response = client.post(
            COMPLETIONS,
            json={
                "engine": "claude",
                "prompt": "What is the latest ai-api-unified?",
                "builtin_tools": [
                    {
                        "kind": "web_search",
                        "max_uses": 3,
                        "allowed_domains": ["PyPI.org"],
                    }
                ],
            },
        )
        assert response.status_code == 200, response.text
        sent: dict[str, Any] = fake_client.asend_conversation.call_args.kwargs
        assert sent["builtin_tools"] == (
            AIBuiltinTool(
                kind=AIBuiltinToolKind.WEB_SEARCH,
                max_uses=3,
                allowed_domains=("pypi.org",),
            ),
        )
        body: dict[str, Any] = response.json()
        assert body["text"].startswith("ai-api-unified 4.15.0")
        assert body["builtin_tool_uses"] == {"web_search": 2}
        assert body["sources"] == [
            {
                "url": "https://pypi.org/project/ai-api-unified/",
                "title": "ai-api-unified",
            },
            {"url": "https://example.com/notes", "title": None},
        ]
        assert body["builtin_tool_usd"] == "0.02"
        # Tokens are priced here; the search fee is added to them.
        assert Decimal(body["usd_cost"]) == TOKEN_COST + SEARCH_FEE

    def test_an_image_travels_with_the_tools(
        self,
        client: TestClient,
        pooled: MagicMock,
        fake_client: MagicMock,
        offered: None,
    ) -> None:
        png: str = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGA"
            "hKmMIQAAAABJRU5ErkJggg=="
        )
        response = client.post(
            COMPLETIONS,
            json={
                "engine": "claude",
                "prompt": "Where is this sold?",
                "attachments": [{"mime_type": "image/png", "data": png}],
                "builtin_tools": ["web_search"],
            },
        )
        assert response.status_code == 200, response.text
        messages: list[dict[str, Any]] = fake_client.asend_conversation.call_args.args[
            1
        ]
        parts: list[dict[str, Any]] = messages[0]["content"]
        assert parts[0] == {"type": "text", "text": "Where is this sold?"}
        assert len(parts) == 2

    def test_a_completion_without_tools_keeps_the_prompt_call(
        self,
        client: TestClient,
        pooled: MagicMock,
        fake_client: MagicMock,
        offered: None,
    ) -> None:
        fake_client.asend_prompt_with_result = AsyncMock(
            return_value=MagicMock(text="hi", usage=USAGE, cache_hit=False)
        )
        response = client.post(COMPLETIONS, json={"engine": "claude", "prompt": "hi"})
        assert response.status_code == 200, response.text
        fake_client.asend_conversation.assert_not_called()
        body: dict[str, Any] = response.json()
        assert body["builtin_tool_uses"] == {}
        assert body["sources"] == []
        assert body["builtin_tool_usd"] is None

    def test_an_unpriced_fee_makes_the_cost_unknown(
        self,
        client: TestClient,
        pooled: MagicMock,
        fake_client: MagicMock,
        offered: None,
    ) -> None:
        fake_client.asend_conversation.return_value = _searched_turn(fee=None)
        response = client.post(
            COMPLETIONS,
            json={"engine": "bedrock", "prompt": "hi", "builtin_tools": ["web_search"]},
        )
        body: dict[str, Any] = response.json()
        assert body["builtin_tool_uses"] == {"web_search": 2}
        assert body["builtin_tool_usd"] is None
        assert body["usd_cost"] is None

    def test_a_paused_run_is_a_502_naming_the_turn_route(
        self,
        client: TestClient,
        pooled: MagicMock,
        fake_client: MagicMock,
        offered: None,
    ) -> None:
        fake_client.asend_conversation.return_value = _searched_turn(
            finish_reason=AIFinishReason.PAUSED
        )
        response = client.post(
            COMPLETIONS,
            json={"engine": "claude", "prompt": "hi", "builtin_tools": ["web_search"]},
        )
        assert response.status_code == 502
        assert "/v1/conversations/turn" in response.json()["detail"]

    def test_a_stream_ends_with_the_sources(
        self, client: TestClient, pooled: MagicMock, offered: None
    ) -> None:
        response = client.post(
            COMPLETIONS,
            json={
                "engine": "claude",
                "prompt": "hi",
                "builtin_tools": ["web_search"],
                "stream": True,
            },
        )
        events = _events(response.text)
        assert [name for name, _ in events] == ["chunk", "done"]
        done: dict[str, Any] = events[-1][1]
        assert done["builtin_tool_uses"] == {"web_search": 2}
        assert len(done["sources"]) == 2

    def test_a_paused_stream_ends_with_an_error_event(
        self,
        client: TestClient,
        pooled: MagicMock,
        fake_client: MagicMock,
        offered: None,
    ) -> None:
        fake_client.asend_conversation.return_value = _searched_turn(
            finish_reason=AIFinishReason.PAUSED
        )
        response = client.post(
            COMPLETIONS,
            json={
                "engine": "claude",
                "prompt": "hi",
                "builtin_tools": ["web_search"],
                "stream": True,
            },
        )
        name, data = _events(response.text)[-1]
        assert name == "error"
        assert data["error"] == "builtin_tools_paused"
        assert data["chunks_delivered"] == 1


class TestConversationTurns:
    def test_the_tools_ride_with_the_callers_own(
        self,
        client: TestClient,
        pooled: MagicMock,
        fake_client: MagicMock,
        offered: None,
    ) -> None:
        response = client.post(
            TURN,
            json={
                "engine": "claude",
                "system_prompt": "s",
                "messages": [{"role": "user", "content": "latest release?"}],
                "tools": [
                    {"name": "lookup", "description": "d", "input_schema": {}},
                ],
                "builtin_tools": ["web_search", "web_fetch"],
            },
        )
        assert response.status_code == 200, response.text
        sent: dict[str, Any] = fake_client.asend_conversation.call_args.kwargs
        assert [tool.kind for tool in sent["builtin_tools"]] == [
            AIBuiltinToolKind.WEB_SEARCH,
            AIBuiltinToolKind.WEB_FETCH,
        ]
        assert [tool.name for tool in sent["tools"]] == ["lookup"]
        body: dict[str, Any] = response.json()
        assert body["builtin_tool_uses"] == {"web_search": 2}
        assert body["sources"][0]["title"] == "ai-api-unified"
        assert Decimal(body["usd_cost"]) == TOKEN_COST + SEARCH_FEE

    def test_a_turn_without_tools_sends_no_builtin_keyword(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        response = client.post(
            TURN, json={"engine": "claude", "system_prompt": "s", "messages": []}
        )
        assert response.status_code == 200
        assert "builtin_tools" not in fake_client.asend_conversation.call_args.kwargs

    def test_a_paused_turn_comes_back_with_a_token_to_continue_it(
        self,
        client: TestClient,
        pooled: MagicMock,
        fake_client: MagicMock,
        offered: None,
    ) -> None:
        fake_client.asend_conversation.return_value = _searched_turn(
            finish_reason=AIFinishReason.PAUSED
        )
        response = client.post(
            TURN,
            json={
                "engine": "claude",
                "system_prompt": "s",
                "messages": [{"role": "user", "content": "research this"}],
                "builtin_tools": ["web_search"],
            },
        )
        assert response.status_code == 200
        body: dict[str, Any] = response.json()
        assert body["finish_reason"] == "paused"
        assert body["conversation_token"]

    def test_a_streamed_turn_ends_with_the_sources(
        self, client: TestClient, pooled: MagicMock, offered: None
    ) -> None:
        response = client.post(
            TURN,
            json={
                "engine": "claude",
                "system_prompt": "s",
                "messages": [{"role": "user", "content": "latest release?"}],
                "builtin_tools": ["web_search"],
                "stream": True,
            },
        )
        name, done = _events(response.text)[-1]
        assert name == "done"
        assert done["builtin_tool_uses"] == {"web_search": 2}
        assert done["builtin_tool_usd"] == "0.02"


class TestModelCapabilities:
    @pytest.fixture
    def listed(self, pooled: MagicMock):
        with patch(
            "ai_api_unified_http.routes_v1.AIFactory.list_completion_models",
            return_value=["claude-sonnet-5-5"],
        ):
            yield pooled

    def test_the_default_model_is_described(
        self, client: TestClient, listed: MagicMock, offered: None
    ) -> None:
        body: dict[str, Any] = client.get(MODELS, params={"engine": "claude"}).json()
        assert body["model"] == "claude-sonnet-5-5"
        assert body["capabilities"]["builtin_tools"] == ["web_search", "web_fetch"]
        assert body["capabilities"]["builtin_tool_options"] == [
            "max_uses",
            "domain_filters",
            "with_own_tools",
        ]

    def test_a_named_model_gets_its_own_client(
        self, client: TestClient, listed: MagicMock, offered: None
    ) -> None:
        client.get(MODELS, params={"engine": "claude", "model": "claude-haiku-5"})
        assert listed.call_args.args == ("claude", "claude-haiku-5")

    def test_the_deployment_setting_filters_the_models_kinds(
        self,
        client: TestClient,
        listed: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv(BUILTIN_TOOLS_ENV, "web_fetch")
        body: dict[str, Any] = client.get(MODELS, params={"engine": "claude"}).json()
        assert body["capabilities"]["builtin_tools"] == ["web_fetch"]

    def test_a_deployment_that_offers_none_lists_none(
        self, client: TestClient, listed: MagicMock
    ) -> None:
        body: dict[str, Any] = client.get(MODELS, params={"engine": "claude"}).json()
        assert body["capabilities"]["builtin_tools"] == []
        # An option with no tool to apply to is not offered either.
        assert body["capabilities"]["builtin_tool_options"] == []


class TestTheFee:
    @staticmethod
    def _item(
        call_id: str,
        uses: dict[str, int],
        fee: str | None,
        *,
        served: bool = False,
        model: str = "claude-sonnet-5-5",
        outcome: str = "ok",
        role: str = "attempt",
    ) -> AIRequestCostLineItem:
        return AIRequestCostLineItem(
            call_id=call_id,
            provider="anthropic",
            provider_engine="claude",
            model=model,
            operation="asend_conversation",
            role=role,
            outcome=outcome,
            served=served,
            builtin_tool_uses=uses,
            builtin_tool_usd=Decimal(fee) if fee is not None else None,
        )

    def _fee(self, items: list[AIRequestCostLineItem]) -> str | None:
        report: AIRequestCostReport = _report(SEARCH_FEE).model_copy(
            update={"calls": items}
        )
        turn: AITurnResult = _searched_turn().model_copy(update={"cost": report})
        return builtin_tool_fields(turn)["builtin_tool_usd"]

    def test_a_resumed_turn_counts_every_resumes_fee(self) -> None:
        # Claude resumes a paused turn as further calls, and only the last
        # is marked served, while the turn's uses add up all of them.
        assert (
            self._fee(
                [
                    self._item("c1", {"web_search": 1}, "0.01"),
                    self._item("c2", {"web_search": 1}, "0.01"),
                    self._item("c3", {}, None, served=True),
                ]
            )
            == "0.02"
        )

    def test_a_failed_attempt_and_another_model_are_not_the_answers(
        self,
    ) -> None:
        assert (
            self._fee(
                [
                    self._item("c1", {"web_search": 3}, "0.03", model="other"),
                    self._item("c2", {"web_search": 1}, "0.01", outcome="error"),
                    self._item("c3", {"web_search": 1}, "0.01", served=True),
                ]
            )
            == "0.01"
        )

    def test_an_unpriced_resume_makes_the_fee_unknown(self) -> None:
        assert (
            self._fee(
                [
                    self._item("c1", {"web_search": 1}, None),
                    self._item("c2", {"web_search": 1}, "0.01", served=True),
                ]
            )
            is None
        )

    def test_no_uses_leave_the_cost_alone(self) -> None:
        fields: dict[str, Any] = {"builtin_tool_uses": {}, "builtin_tool_usd": None}
        assert with_builtin_fee("0.01", fields) == "0.01"

    def test_an_unpriced_model_stays_unpriced(self) -> None:
        fields: dict[str, Any] = {
            "builtin_tool_uses": {"web_search": 1},
            "builtin_tool_usd": "0.01",
        }
        assert with_builtin_fee(None, fields) is None

    def test_a_fetch_costs_tokens_only(self) -> None:
        fields: dict[str, Any] = {
            "builtin_tool_uses": {"web_fetch": 3},
            "builtin_tool_usd": "0",
        }
        assert with_builtin_fee("0.003", fields) == "0.003"
