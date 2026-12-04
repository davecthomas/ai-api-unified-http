# tests/test_openai_responses.py

"""
OpenAI's Responses API, driven through the official `openai` SDK.

The route runs on the chat route, so these tests check the translation both
ways: what the library is asked for, and what the SDK reads back, including
the function call round trip and the stream's events.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest
from ai_api_unified import (
    AIFinishReason,
    AIStructuredOutputResult,
    AITokenUsage,
    AIToolCall,
    AITurnResult,
)
from fastapi.testclient import TestClient
from turn_stream_fake import wire_turn_stream

from ai_api_unified_http.app import create_app
from ai_api_unified_http.run_grants import GRANT_KEY_PATHS

# conftest.py's key; tests are not a package, so it is restated here.
TEST_API_KEY: str = "test-suite-key"

USAGE = AITokenUsage(
    input_tokens=10, output_tokens=5, cached_input_tokens=4, total_tokens=15
)
TEXT_TURN = AITurnResult(
    text="hello",
    finish_reason=AIFinishReason.COMPLETE,
    raw_content=[{"type": "text", "text": "hello"}],
    usage=USAGE,
)
TOOL_TURN = AITurnResult(
    text=None,
    tool_calls=[AIToolCall(id="toolu_1", name="lookup", input={"q": "x"})],
    finish_reason=AIFinishReason.TOOL_USE,
    raw_content=[
        {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "x"}}
    ],
    usage=USAGE,
)
TOOLS = [
    {
        "type": "function",
        "name": "lookup",
        "description": "Look a thing up.",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
    }
]


@pytest.fixture
def fake_client() -> MagicMock:
    client = MagicMock()
    client.capabilities.pricing = None
    client.asend_conversation = AsyncMock(return_value=TEXT_TURN)
    client.asend_structured_output = AsyncMock(
        return_value=AIStructuredOutputResult(
            data={"name": "Jane"},
            finish_reason=AIFinishReason.COMPLETE,
            usage=USAGE,
            raw_text='{"name": "Jane"}',
        )
    )
    client.extend_messages_with_turn.side_effect = lambda messages, turn: [
        *messages,
        {"role": "assistant", "content": turn.raw_content},
    ]
    client.build_tool_result_message.side_effect = (
        lambda tool_call_id, result, is_error: {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": tool_call_id, "content": result}
            ],
        }
    )
    return wire_turn_stream(client)


@pytest.fixture
def pooled(fake_client: MagicMock):
    with patch(
        "ai_api_unified_http.routes_v1.get_completions_client", return_value=fake_client
    ) as getter:
        yield getter


@pytest.fixture
def sdk() -> openai.OpenAI:
    return openai.OpenAI(
        base_url="http://testserver/openai/v1",
        api_key=TEST_API_KEY,
        http_client=TestClient(create_app()),
        max_retries=0,
    )


class TestBuffered:
    def test_text_input(
        self, sdk: openai.OpenAI, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        response = sdk.responses.create(
            model="claude:claude-sonnet-5-5",
            instructions="Be brief.",
            input="hi",
            max_output_tokens=50,
            reasoning={"effort": "low"},
        )
        assert response.object == "response"
        assert response.status == "completed"
        assert response.output_text == "hello"
        assert response.model == "claude:claude-sonnet-5-5"
        assert response.usage.input_tokens == 10
        assert response.usage.output_tokens == 5
        assert response.usage.input_tokens_details.cached_tokens == 4
        assert response.model_extra["ai_api_unified"]["engine"] == "claude"
        args, kwargs = fake_client.asend_conversation.call_args
        assert args == ("Be brief.", [{"role": "user", "content": "hi"}])
        assert kwargs["max_response_tokens"] == 50
        assert kwargs["provider_options"] == {"thinking_level": "low"}

    def test_function_call_round_trip(
        self, sdk: openai.OpenAI, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        fake_client.asend_conversation = AsyncMock(return_value=TOOL_TURN)
        first = sdk.responses.create(model="claude", input="find x", tools=TOOLS)
        call = first.output[0]
        assert call.type == "function_call"
        assert call.name == "lookup"
        assert json.loads(call.arguments) == {"q": "x"}
        assert call.call_id.startswith("toolu_1~")

        fake_client.asend_conversation = AsyncMock(return_value=TEXT_TURN)
        second = sdk.responses.create(
            model="claude",
            input=[
                {"role": "user", "content": "find x"},
                call.model_dump(exclude_none=True),
                {
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": "found",
                },
            ],
            tools=TOOLS,
        )
        assert second.output_text == "hello"
        history = fake_client.asend_conversation.call_args.args[1]
        # The turn is replayed exactly, and the result names the provider id.
        assert history[1] == {"role": "assistant", "content": TOOL_TURN.raw_content}
        assert history[2]["content"][0]["tool_use_id"] == "toolu_1"

    def test_structured_output(
        self, sdk: openai.OpenAI, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        response = sdk.responses.create(
            model="claude",
            input="who",
            text={
                "format": {
                    "type": "json_schema",
                    "name": "person",
                    "schema": {"type": "object"},
                }
            },
        )
        assert json.loads(response.output_text) == {"name": "Jane"}
        assert fake_client.asend_structured_output.call_args.kwargs[
            "response_schema"
        ] == {"type": "object"}

    def test_a_cut_off_answer_is_incomplete(
        self, sdk: openai.OpenAI, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        fake_client.asend_conversation = AsyncMock(
            return_value=TEXT_TURN.model_copy(
                update={"finish_reason": AIFinishReason.LENGTH}
            )
        )
        response = sdk.responses.create(
            model="claude", input="long", max_output_tokens=5
        )
        assert response.status == "incomplete"
        assert response.incomplete_details.reason == "max_output_tokens"

    def test_input_images_and_files_reach_the_conversation_call(
        self, sdk: openai.OpenAI, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        response = sdk.responses.create(
            model="claude",
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "What is this?"},
                        {
                            "type": "input_image",
                            "image_url": "data:image/png;base64,iVBORw0KGgo=",
                        },
                        {
                            "type": "input_file",
                            "filename": "a.pdf",
                            "file_data": "data:application/pdf;base64,JVBERg==",
                        },
                    ],
                }
            ],
        )
        assert response.output_text == "hello"
        messages = fake_client.asend_conversation.call_args.args[1]
        assert messages[-1]["content"] == [
            {"type": "text", "text": "What is this?"},
            {"type": "media", "mime_type": "image/png", "data": "iVBORw0KGgo="},
            {
                "type": "media",
                "mime_type": "application/pdf",
                "data": "JVBERg==",
                "filename": "a.pdf",
            },
        ]


class TestRefusals:
    @pytest.mark.parametrize(
        ("extra", "param"),
        [
            ({"previous_response_id": "resp_1"}, "previous_response_id"),
            ({"background": True}, "background"),
            ({"tools": [{"type": "web_search"}]}, "tools[0]"),
        ],
    )
    def test_what_needs_state_or_openai_tools_is_named(
        self, sdk: openai.OpenAI, pooled: MagicMock, extra: dict, param: str
    ) -> None:
        with pytest.raises(openai.BadRequestError) as caught:
            sdk.responses.create(model="claude", input="hi", **extra)
        assert caught.value.param == param

    def test_a_chat_error_names_the_responses_field(
        self, sdk: openai.OpenAI, pooled: MagicMock
    ) -> None:
        with pytest.raises(openai.BadRequestError) as caught:
            sdk.responses.create(
                model="claude", input="hi", reasoning={"effort": "extreme"}
            )
        assert caught.value.param == "reasoning.effort"

    def test_an_unknown_role_is_a_400(
        self, sdk: openai.OpenAI, pooled: MagicMock
    ) -> None:
        with pytest.raises(openai.BadRequestError) as caught:
            sdk.responses.create(
                model="claude", input=[{"role": "narrator", "content": "hi"}]
            )
        assert caught.value.param == "input"


class TestStreaming:
    def test_a_live_text_stream(
        self, sdk: openai.OpenAI, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        fake_client.send_prompt_streaming.return_value = iter(["he", "llo"])
        events = list(sdk.responses.create(model="claude", input="hi", stream=True))
        kinds = [event.type for event in events]
        assert kinds[0] == "response.created"
        deltas = [e.delta for e in events if e.type == "response.output_text.delta"]
        assert deltas == ["he", "llo"]
        assert kinds[-1] == "response.completed"
        final = events[-1].response
        assert final.output_text == "hello"
        assert "ai_api_unified" in final.model_extra
        assert [e.sequence_number for e in events] == list(range(len(events)))
        fake_client.asend_conversation.assert_not_called()

    def test_a_tool_turn_streams_its_function_call(
        self, sdk: openai.OpenAI, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        fake_client.asend_conversation = AsyncMock(return_value=TOOL_TURN)
        events = list(
            sdk.responses.create(
                model="claude", input="find x", tools=TOOLS, stream=True
            )
        )
        added = [e.item for e in events if e.type == "response.output_item.added"]
        assert [item.type for item in added] == ["function_call"]
        final = events[-1].response
        assert final.output[0].name == "lookup"
        assert final.usage.total_tokens == 15

    def test_a_failed_stream_ends_with_response_failed(
        self, sdk: openai.OpenAI, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        def broken():
            yield "par"
            raise RuntimeError("provider went away")

        fake_client.send_prompt_streaming.return_value = broken()
        events = list(sdk.responses.create(model="claude", input="hi", stream=True))
        kinds = [event.type for event in events]
        assert "response.output_text.delta" in kinds
        assert kinds[-2:] == ["error", "response.failed"]
        assert events[-1].response.status == "failed"
        # The frame names the exception type, never its message.
        assert "provider went away" not in events[-2].message


def test_grant_keys_and_the_spec_reach_the_route() -> None:
    assert "/openai/v1/responses" in GRANT_KEY_PATHS
    spec = TestClient(create_app()).get("/openapi.json").json()
    assert spec["paths"]["/openai/v1/responses"]["post"]["tags"] == [
        "openai-compatible"
    ]
