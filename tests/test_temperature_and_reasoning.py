# tests/test_temperature_and_reasoning.py

"""
Library 4.0.0's temperature and reasoning text, as the service exposes them:
`temperature` goes to the library's own argument and the response records
what it became; reasoning text is returned only when the request asks.
"""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest
from ai_api_unified import (
    AIFinishReason,
    AIStructuredOutputResult,
    AITemperatureResolution,
    AITokenUsage,
    AITurnResult,
)
from fastapi.testclient import TestClient
from turn_stream_fake import wire_turn_stream

from ai_api_unified_http.app import create_app

TEST_API_KEY: str = "test-suite-key"
USAGE = AITokenUsage(input_tokens=10, output_tokens=5, total_tokens=15)
DROPPED = AITemperatureResolution(
    requested=0.3, applied=None, reason="api_version_rejects_temperature"
)
TURN = AITurnResult(
    text="hello",
    finish_reason=AIFinishReason.COMPLETE,
    raw_content=[{"type": "text", "text": "hello"}],
    usage=USAGE,
    thinking_text="I should greet them.",
    temperature=DROPPED,
)
MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "hi"}]


@pytest.fixture
def fake_client() -> MagicMock:
    client = MagicMock()
    client.capabilities.pricing = None
    client.asend_conversation = AsyncMock(return_value=TURN)
    client.asend_structured_output = AsyncMock(
        return_value=AIStructuredOutputResult(
            data={"a": 1},
            finish_reason=AIFinishReason.COMPLETE,
            usage=USAGE,
            raw_text='{"a": 1}',
            temperature=AITemperatureResolution(requested=0.7, applied=0.7),
        )
    )
    client.extend_messages_with_turn.side_effect = lambda messages, turn: [
        *messages,
        {"role": "assistant", "content": turn.raw_content},
    ]
    return wire_turn_stream(client)


@pytest.fixture
def pooled(fake_client: MagicMock):
    with patch(
        "ai_api_unified_http.routes_v1.get_completions_client", return_value=fake_client
    ):
        yield


@pytest.fixture
def sdk() -> openai.OpenAI:
    return openai.OpenAI(
        base_url="http://testserver/openai/v1",
        api_key=TEST_API_KEY,
        http_client=TestClient(create_app()),
        max_retries=0,
    )


class TestNativeTurn:
    def test_temperature_goes_to_the_library_and_comes_back_resolved(
        self, client: TestClient, pooled: None, fake_client: MagicMock
    ) -> None:
        response = client.post(
            "/v1/conversations/turn",
            json={
                "engine": "claude",
                "system_prompt": "s",
                "messages": MESSAGES,
                "temperature": 0.3,
            },
        )
        assert response.status_code == 200, response.text
        assert fake_client.asend_conversation.call_args.kwargs["temperature"] == 0.3
        assert response.json()["temperature"] == {
            "requested": 0.3,
            "applied": None,
            "reason": "api_version_rejects_temperature",
        }

    def test_reasoning_text_only_when_asked(
        self, client: TestClient, pooled: None, fake_client: MagicMock
    ) -> None:
        body: dict[str, Any] = {
            "engine": "claude",
            "system_prompt": "s",
            "messages": MESSAGES,
        }
        plain = client.post("/v1/conversations/turn", json=body).json()
        # The engine filled it unasked; the service does not pass it on.
        assert plain["thinking_text"] is None
        assert (
            fake_client.asend_conversation.call_args.kwargs["provider_options"] is None
        )
        asked = client.post(
            "/v1/conversations/turn", json={**body, "include_thinking": True}
        ).json()
        assert asked["thinking_text"] == "I should greet them."
        assert fake_client.asend_conversation.call_args.kwargs["provider_options"] == {
            "include_thinking": True
        }

    @pytest.mark.parametrize("value", [-0.1, 2.5])
    def test_a_temperature_out_of_range_is_refused_unsent(
        self, client: TestClient, pooled: None, fake_client: MagicMock, value: float
    ) -> None:
        response = client.post(
            "/v1/conversations/turn",
            json={
                "engine": "claude",
                "system_prompt": "s",
                "messages": MESSAGES,
                "temperature": value,
            },
        )
        assert response.status_code in (400, 422)
        fake_client.asend_conversation.assert_not_called()

    def test_a_turn_without_temperature_sends_none(
        self, client: TestClient, pooled: None, fake_client: MagicMock
    ) -> None:
        client.post(
            "/v1/conversations/turn",
            json={"engine": "claude", "system_prompt": "s", "messages": MESSAGES},
        )
        assert "temperature" not in fake_client.asend_conversation.call_args.kwargs


class TestNativeStructured:
    def test_temperature_round_trip(
        self, client: TestClient, pooled: None, fake_client: MagicMock
    ) -> None:
        response = client.post(
            "/v1/structured",
            json={
                "engine": "claude",
                "prompt": "x",
                "response_schema": {"type": "object"},
                "temperature": 0.7,
            },
        )
        assert response.status_code == 200, response.text
        assert (
            fake_client.asend_structured_output.call_args.kwargs["temperature"] == 0.7
        )
        assert response.json()["temperature"] == {
            "requested": 0.7,
            "applied": 0.7,
            "reason": None,
        }


class TestOpenAICompatible:
    def test_temperature_and_its_resolution(
        self, sdk: openai.OpenAI, pooled: None, fake_client: MagicMock
    ) -> None:
        response = sdk.chat.completions.create(
            model="claude", messages=MESSAGES, temperature=0.3
        )
        assert fake_client.asend_conversation.call_args.kwargs["temperature"] == 0.3
        assert response.model_extra["ai_api_unified"]["temperature"] == {
            "requested": 0.3,
            "applied": None,
            "reason": "api_version_rejects_temperature",
        }
        # Without include_reasoning no reasoning is returned.
        assert "reasoning_content" not in response.choices[0].message.model_extra

    def test_a_temperature_out_of_range_is_refused_unsent(
        self, sdk: openai.OpenAI, pooled: None, fake_client: MagicMock
    ) -> None:
        # 422, as for every schema violation on these routes.
        with pytest.raises(openai.UnprocessableEntityError):
            sdk.chat.completions.create(
                model="claude", messages=MESSAGES, temperature=2.5
            )
        fake_client.asend_conversation.assert_not_called()

    def test_a_streamed_request_with_temperature_takes_the_conversation_call(
        self, sdk: openai.OpenAI, pooled: None, fake_client: MagicMock
    ) -> None:
        text = "".join(
            chunk.choices[0].delta.content or ""
            for chunk in sdk.chat.completions.create(
                model="claude", messages=MESSAGES, temperature=0.3, stream=True
            )
            if chunk.choices
        )
        assert text == "hello"
        fake_client.send_prompt_streaming.assert_not_called()
        assert fake_client.asend_conversation.call_args.kwargs["temperature"] == 0.3

    def test_include_reasoning_returns_reasoning_content(
        self, sdk: openai.OpenAI, pooled: None, fake_client: MagicMock
    ) -> None:
        response = sdk.chat.completions.create(
            model="claude", messages=MESSAGES, extra_body={"include_reasoning": True}
        )
        assert fake_client.asend_conversation.call_args.kwargs["provider_options"] == {
            "include_thinking": True
        }
        message = response.choices[0].message
        assert message.model_extra["reasoning_content"] == "I should greet them."

    def test_a_responses_reasoning_summary_returns_a_reasoning_item(
        self, sdk: openai.OpenAI, pooled: None, fake_client: MagicMock
    ) -> None:
        response = sdk.responses.create(
            model="claude", input="hi", reasoning={"summary": "auto"}
        )
        assert response.output[0].type == "reasoning"
        assert response.output[0].summary[0].text == "I should greet them."
        assert response.output_text == "hello"
        plain = sdk.responses.create(model="claude", input="hi")
        assert [item.type for item in plain.output] == ["message"]
