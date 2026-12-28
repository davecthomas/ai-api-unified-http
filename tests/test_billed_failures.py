# tests/test_billed_failures.py

"""
What a request cost when it gave no answer, and what an answer nobody bills
costs (library 4.28.0 to 4.30.0).

A provider can bill a request that failed: an answer cut off at the token
limit, one that is not the JSON asked for, a refusal after Claude had started
answering. The error body says so. A cost the library does not know is null
with `unpriced_calls` above zero, and "0" means the provider charged nothing.

The Claude tests run the library's own engine with only the Anthropic client
replaced, so the record is the one the library writes. Nothing reaches a
provider.
"""

import json
import logging
import uuid
from collections.abc import Iterator
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import AsyncMock, MagicMock, patch

import anthropic
import httpx
import pytest
from ai_api_unified import (
    AiProviderRefusalError,
    AiProviderRequestError,
    AIRequestCostReport,
    AITokenUsage,
    StructuredResponseTokenLimitError,
)
from ai_api_unified.completions.ai_anthropic_completions import AiAnthropicCompletions
from ai_api_unified.middleware.request_cost import (
    AIRequestCostLineItem,
    request_cost_scope,
)
from fastapi.testclient import TestClient

from ai_api_unified_http import cost, request_record
from ai_api_unified_http.app import create_app
from ai_api_unified_http.auth import AUTH_DISABLED_ENV
from ai_api_unified_http.cost_rollup import entry_from_fields
from ai_api_unified_http.request_record import (
    billed_usage_of,
    failed_request_fields,
    media_outcome_fields,
)
from ai_api_unified_http.schemas import ErrorResponse

MODEL: str = "claude-haiku-4-5"
COST_FIELDS: set[str] = {
    "usage",
    "usd_total",
    "billed_calls",
    "failed_calls",
    "unpriced_calls",
    "estimated_calls",
    "calls",
}
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"label": {"type": "string"}},
    "required": ["label"],
}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv(AUTH_DISABLED_ENV, "1")
    return TestClient(create_app())


def _message(
    text: str = "",
    stop: str = "end_turn",
    category: str | None = None,
    usage: bool = True,
) -> SimpleNamespace:
    """A Messages response as the Anthropic SDK gives it."""
    return SimpleNamespace(
        id="msg_01",
        type="message",
        role="assistant",
        model=f"{MODEL}-20251001",
        stop_reason=stop,
        stop_sequence=None,
        stop_details=(
            SimpleNamespace(category=category) if category is not None else None
        ),
        content=(
            [SimpleNamespace(type="text", text=text, citations=None)] if text else []
        ),
        usage=(
            SimpleNamespace(
                input_tokens=1000,
                output_tokens=100,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
                cache_creation=None,
                server_tool_use=None,
            )
            if usage
            else None
        ),
    )


@pytest.fixture
def claude(monkeypatch: pytest.MonkeyPatch) -> Iterator[MagicMock]:
    """The library's Claude engine, answering what the test sets.

    Yields:
        MagicMock: Set `return_value` to the message every call answers.
    """
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-placeholder-not-a-key")
    engine: AiAnthropicCompletions = AiAnthropicCompletions(model=MODEL)
    answer: MagicMock = MagicMock()
    sync_client: MagicMock = MagicMock()
    sync_client.messages.create = answer
    sync_client.messages.count_tokens.return_value = SimpleNamespace(input_tokens=7)
    sync_client.with_options.return_value = sync_client
    async_client: MagicMock = MagicMock()
    async_client.messages.create = AsyncMock(side_effect=lambda **kw: answer(**kw))
    async_client.with_options.return_value = async_client
    engine.client = sync_client
    # A property that builds the client on first use, so it is replaced on
    # the class for the length of the test.
    monkeypatch.setattr(AiAnthropicCompletions, "async_client", async_client)
    with patch(
        "ai_api_unified_http.routes_v1.get_completions_client", return_value=engine
    ):
        yield answer


# 1,000 tokens in and 100 out on Claude Haiku 4.5, at $1 and $5 per million.
FULL_PRICE: Decimal = Decimal("0.0015")


class TestRefusals:
    BODY: ClassVar[dict[str, Any]] = {
        "engine": "claude",
        "model": MODEL,
        "prompt": "hi",
    }

    @pytest.mark.parametrize(
        ("text", "category"),
        [("Here is", "cyber"), ("", "bio"), ("", "one_added_next_year")],
    )
    def test_a_billed_refusal_says_what_it_cost(
        self, client: TestClient, claude: MagicMock, text: str, category: str
    ) -> None:
        claude.return_value = _message(text, "refusal", category)
        response = client.post("/v1/completions", json=self.BODY)
        assert response.status_code == 422, response.text
        body: dict[str, Any] = response.json()
        assert body["error"] == "provider_refused"
        assert Decimal(body["usd_total"]) == FULL_PRICE
        assert (body["usage"]["input_tokens"], body["usage"]["output_tokens"]) == (
            1000,
            100,
        )
        assert (body["billed_calls"], body["unpriced_calls"]) == (1, 0)
        [call] = body["calls"]
        assert (call["billed"], call["outcome"]) == (True, "error")

    def test_a_refusal_nobody_bills_is_zero_and_has_no_usage(
        self, client: TestClient, claude: MagicMock
    ) -> None:
        claude.return_value = _message("", "refusal", "cyber")
        body: dict[str, Any] = client.post("/v1/completions", json=self.BODY).json()
        assert body["error"] == "provider_refused"
        assert Decimal(body["usd_total"]) == 0
        assert body["usage"] is None
        assert body["billed_calls"] == 0

    @pytest.mark.parametrize(
        ("category", "cost"), [("cyber", Decimal(0)), ("bio", FULL_PRICE)]
    )
    def test_a_declined_turn_is_priced_as_the_provider_bills_it(
        self, client: TestClient, claude: MagicMock, category: str, cost: Decimal
    ) -> None:
        # A turn answers 200 with finish_reason "refusal", and Claude counts
        # its tokens whether or not it bills them. The service prices a turn
        # itself, so it must not price the ones nobody bills.
        claude.return_value = _message("", "refusal", category)
        response = client.post(
            "/v1/conversations/turn",
            json={
                "engine": "claude",
                "model": MODEL,
                "system_prompt": "be brief",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert response.status_code == 200, response.text
        body: dict[str, Any] = response.json()
        assert body["usage"]["input_tokens"] == 1000
        assert Decimal(body["usd_cost"]) == cost
        assert Decimal(body["usd_total"]) == cost


class TestStructuredFailures:
    BODY: ClassVar[dict[str, Any]] = {
        "engine": "claude",
        "model": MODEL,
        "prompt": "label this",
        "response_schema": SCHEMA,
    }

    def test_a_token_limit_failure_says_what_it_cost(self, client: TestClient) -> None:
        # Claude's own cut-off answer is a 200 with finish_reason "length".
        # Other paths raise, classification among them.
        def fail(*args: Any, **kwargs: Any) -> Any:
            raise _failing(
                _item(
                    outcome="error",
                    usd_cost=Decimal("0.004"),
                    input_tokens=700,
                    output_tokens=16,
                ),
                error=StructuredResponseTokenLimitError(
                    message="cut off",
                    provider_name="openai",
                    model_name="gpt-6-luna",
                    max_response_tokens=16,
                    minimum_supported_tokens=256,
                    usage=AITokenUsage(input_tokens=700, output_tokens=16),
                ),
            )

        fake = MagicMock()
        fake.asend_structured_output = AsyncMock(side_effect=fail)
        with patch(
            "ai_api_unified_http.routes_v1.get_completions_client", return_value=fake
        ):
            response = client.post("/v1/structured", json=self.BODY)
        assert response.status_code == 422, response.text
        body: dict[str, Any] = response.json()
        assert body["error"] == "structured_response_token_limit"
        assert Decimal(body["usd_total"]) == Decimal("0.004")
        assert body["usage"]["output_tokens"] == 16

    def test_an_answer_that_could_not_be_used_was_still_billed(
        self, client: TestClient, claude: MagicMock
    ) -> None:
        claude.return_value = _message("not json at all")
        response = client.post("/v1/structured", json=self.BODY)
        assert response.status_code == 502, response.text
        body: dict[str, Any] = response.json()
        assert body["fallback_reason"] == "invalid_output"
        # Every answer that was billed, retries included.
        answers: int = claude.call_count
        assert Decimal(body["usd_total"]) == FULL_PRICE * answers
        assert body["usage"]["input_tokens"] == 1000
        assert body["billed_calls"] >= 1
        assert body["unpriced_calls"] == 0


class TestNoReportedUsage:
    def test_an_answer_with_no_usage_is_unknown_and_never_free(
        self, client: TestClient, claude: MagicMock
    ) -> None:
        claude.return_value = _message("hello", usage=False)
        response = client.post("/v1/completions", json=TestRefusals.BODY)
        assert response.status_code == 200, response.text
        body: dict[str, Any] = response.json()
        assert body["usd_cost"] is None
        assert body["usd_total"] is None
        assert (body["billed_calls"], body["unpriced_calls"]) == (1, 1)


class TestTokenCount:
    def test_it_is_free_and_writes_no_call_cost(
        self, client: TestClient, claude: MagicMock
    ) -> None:
        events: list[dict[str, Any]] = []

        class Sink(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                events.append(cost._structured_fields(record))

        topic = logging.getLogger(cost.DEFAULT_COST_TOPIC)
        sink, level = Sink(), topic.level
        topic.addHandler(sink)
        topic.setLevel(logging.INFO)
        try:
            claude.return_value = _message("hello")
            assert client.post("/v1/completions", json=TestRefusals.BODY).is_success
            # The sink sees a call that costs money, so its silence counts.
            assert "ai_api_call_cost" in {row.get("event") for row in events}
            events.clear()
            response = client.post("/v1/tokens/count", json=TestRefusals.BODY)
        finally:
            topic.removeHandler(sink)
            topic.setLevel(level)
        assert response.status_code == 200, response.text
        assert response.json()["token_count"] == 7
        [row] = [row for row in events if str(row.get("event")).endswith("_cost")]
        assert row["event"] == "ai_api_request_cost"
        assert (Decimal(row["total_usd"]), row["billed_calls"]) == (0, 0)
        # Measured, not used, so a rollup must not add them up.
        entry = entry_from_fields(row)
        assert entry is not None
        assert (entry.input_tokens, entry.usd_pico) == (0, 0)


# --- The fields themselves ---------------------------------------------------------


def _item(**fields: Any) -> AIRequestCostLineItem:
    return AIRequestCostLineItem(
        **{
            "call_id": uuid.uuid4().hex,
            "provider": "anthropic",
            "provider_engine": "claude",
            "model": MODEL,
            "operation": "send_prompt",
            **fields,
        }
    )


def _failing(*items: AIRequestCostLineItem, error: Exception) -> Exception:
    """The error as it leaves a library request that made these calls."""
    with (
        pytest.raises(type(error)) as caught,
        request_cost_scope("send_prompt") as scope,
    ):
        for item in items:
            scope.record(item)
        raise error
    return caught.value


class TestFields:
    def test_a_request_that_made_no_call_adds_nothing(self) -> None:
        assert failed_request_fields(ValueError("no")) == {}
        assert failed_request_fields() == {}
        assert not COST_FIELDS & set(ErrorResponse(error="x", detail="y").model_dump())

    def test_one_unpriced_charge_makes_the_total_unknown(self) -> None:
        error = _failing(
            _item(usd_cost=Decimal("0.01"), input_tokens=5),
            _item(outcome="ok"),
            error=AiProviderRequestError("no"),
        )
        fields = failed_request_fields(error)
        assert fields["usd_total"] is None
        assert (fields["billed_calls"], fields["unpriced_calls"]) == (2, 1)

    def test_a_call_that_never_got_an_answer_cost_nothing(self) -> None:
        error = _failing(
            _item(outcome="error", error_type="APIConnectionError"),
            error=AiProviderRequestError("no"),
        )
        fields = failed_request_fields(error)
        assert Decimal(fields["usd_total"]) == 0
        assert (fields["billed_calls"], fields["failed_calls"]) == (0, 1)

    def test_the_cost_is_found_behind_the_error_a_route_raises(self) -> None:
        cause = _failing(
            _item(usd_cost=Decimal("0.01"), input_tokens=5), error=ValueError("no")
        )
        try:
            raise RuntimeError("answered 502") from cause
        except RuntimeError as wrapped:
            assert Decimal(failed_request_fields(wrapped)["usd_total"]) == Decimal(
                "0.01"
            )

    def test_a_record_seen_twice_is_counted_once(self) -> None:
        # Buffered, the record reaches the error both ways: the request's own
        # list, and the exception that carries it.
        error = _failing(
            _item(usd_cost=Decimal("0.01"), input_tokens=5), error=ValueError("no")
        )
        report: AIRequestCostReport = error.cost  # type: ignore[attr-defined]
        token = request_record._NOTES.set({request_record._REPORTS_NOTE: [report]})
        try:
            fields = failed_request_fields(error)
        finally:
            request_record._NOTES.reset(token)
        assert Decimal(fields["usd_total"]) == Decimal("0.01")
        assert len(fields["calls"]) == 1

    def test_a_served_call_nobody_bills_costs_zero(self) -> None:
        with request_cost_scope("get_batch_results") as scope:
            scope.record(_item(served=True, uncharged=True))
        fields = media_outcome_fields(scope.report)
        assert (fields["usd_cost"], Decimal(fields["usd_total"])) == ("0", 0)
        assert fields["calls"][0]["billed"] is False

    def test_a_batch_is_named_only_by_the_id_its_caller_holds(self) -> None:
        with request_cost_scope("get_batch_results") as scope:
            scope.record(_item(served=True, batch_id="claude:msgbatch_1"))
        assert "batch_id" not in media_outcome_fields(scope.report)["calls"][0]

    def test_usage_is_only_what_was_billed(self) -> None:
        usage = AITokenUsage(input_tokens=3)
        error = AiProviderRefusalError("no")
        assert billed_usage_of(error) is None
        error.usage = usage
        assert billed_usage_of(error) is usage
        assert billed_usage_of(SimpleNamespace(usage=AITokenUsage())) is None


# --- Streams and the OpenAI-compatible routes ----------------------------------------


def _breaks_after_text(error: Exception) -> MagicMock:
    """A completions client whose text stream is billed, then fails."""

    def stream(*args: Any, **kwargs: Any) -> Iterator[str]:
        with request_cost_scope("send_prompt_streaming") as scope:
            yield "partial "
            scope.record(
                _item(
                    outcome="error",
                    error_type=type(error).__name__,
                    usd_cost=Decimal("0.002"),
                    input_tokens=10,
                    output_tokens=2,
                )
            )
            raise error

    fake = MagicMock()
    fake.send_prompt_streaming = MagicMock(side_effect=stream)
    fake.capabilities.supports_streaming = True
    return fake


class TestStreams:
    def test_a_streams_error_event_says_what_it_cost(self, client: TestClient) -> None:
        error = AiProviderRefusalError("The provider declined the request.")
        error.usage = AITokenUsage(input_tokens=10, output_tokens=2)
        with patch(
            "ai_api_unified_http.routes_v1.get_completions_client",
            return_value=_breaks_after_text(error),
        ):
            text: str = client.post(
                "/v1/completions",
                json={"engine": "claude", "prompt": "hi", "stream": True},
            ).text
        [frame] = [part for part in text.split("\n\n") if "event: error" in part]
        event: dict[str, Any] = json.loads(frame.split("data: ", 1)[1])
        assert event["error"] == "provider_refused"
        assert Decimal(event["usd_total"]) == Decimal("0.002")
        assert event["usage"]["output_tokens"] == 2
        assert event["billed_calls"] == 1


class TestOpenAICompatible:
    BODY: ClassVar[dict[str, Any]] = {
        "model": f"claude:{MODEL}",
        "messages": [{"role": "user", "content": "hi"}],
    }

    def test_the_route_says_what_a_failure_cost(
        self, client: TestClient, claude: MagicMock
    ) -> None:
        request = httpx.Request("POST", "https://provider.test")
        claude.side_effect = anthropic.BadRequestError(
            "no", response=httpx.Response(400, request=request), body=None
        )
        response = client.post("/openai/v1/chat/completions", json=self.BODY)
        assert response.status_code >= 400, response.text
        body: dict[str, Any] = response.json()
        assert set(body) == {"error", "ai_api_unified"}
        cost: dict[str, Any] = body["ai_api_unified"]
        assert Decimal(cost["usd_total"]) == 0
        assert (cost["billed_calls"], cost["failed_calls"]) == (0, 1)

    def test_a_failure_carries_its_cost_beside_openais_error(self) -> None:
        from ai_api_unified_http.openai_compat import OUTCOME_KEY, to_openai_error

        body: dict[str, Any] = ErrorResponse(
            error="structured_response_token_limit",
            detail="cut off",
            usage={"input_tokens": 10},
            usd_total="0.002",
            billed_calls=1,
            failed_calls=1,
            unpriced_calls=0,
            calls=[
                {
                    "call_id": "c",
                    "role": "attempt",
                    "provider_engine": "claude",
                    "outcome": "error",
                }
            ],
        ).model_dump()
        converted = to_openai_error(422, body)
        assert converted["error"]["code"] == "structured_response_token_limit"
        assert converted[OUTCOME_KEY]["usd_total"] == "0.002"
        assert converted[OUTCOME_KEY]["usage"]["input_tokens"] == 10
        assert "calls" not in converted[OUTCOME_KEY]

    def test_an_error_with_no_call_stays_openais_alone(self) -> None:
        from ai_api_unified_http.openai_compat import to_openai_error

        assert set(to_openai_error(401, {"error": "unauthorized", "detail": "no"})) == {
            "error"
        }

    def test_audio_tokens_are_where_openai_puts_them(self) -> None:
        from ai_api_unified_http.openai_compat import openai_usage

        body = openai_usage(
            AITokenUsage(
                input_tokens=100,
                output_tokens=5,
                cached_input_tokens=20,
                audio_input_tokens=60,
            )
        )
        assert body["prompt_tokens_details"] == {
            "cached_tokens": 20,
            "audio_tokens": 60,
        }
