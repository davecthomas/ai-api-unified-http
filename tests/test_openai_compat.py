# tests/test_openai_compat.py

"""
The OpenAI-compatible surface, driven through the official `openai` SDK so the
tests check what a real client sees: request and response shapes, streaming,
errors, and the tool loop's round trip through the conversation token.
"""

import base64
import struct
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

from ai_api_unified_http.app import create_app

# conftest.py's key; tests are not a package, so it is restated here.
TEST_API_KEY: str = "test-suite-key"

USAGE = AITokenUsage(
    input_tokens=10, output_tokens=5, cached_input_tokens=4, total_tokens=15
)
TEXT_TURN = AITurnResult(
    text="hello",
    tool_calls=[],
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
        "function": {
            "name": "lookup",
            "description": "Look a thing up.",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        },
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
    # The Anthropic shapes.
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
    return client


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


class TestChat:
    def test_text_turn(
        self, sdk: openai.OpenAI, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        response = sdk.chat.completions.create(
            model="claude:claude-sonnet-5-5",
            messages=[
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            ],
            max_completion_tokens=50,
            temperature=0.2,
        )
        assert response.object == "chat.completion"
        assert response.model == "claude:claude-sonnet-5-5"
        assert response.choices[0].message.content == "hello"
        assert response.choices[0].finish_reason == "stop"
        assert response.usage.prompt_tokens == 10
        assert response.usage.completion_tokens == 5
        assert response.usage.prompt_tokens_details.cached_tokens == 4
        pooled.assert_called_with("claude", "claude-sonnet-5-5", fallback=True)
        args, kwargs = fake_client.asend_conversation.call_args
        assert args == ("Be brief.", [{"role": "user", "content": "hi"}])
        assert kwargs["max_response_tokens"] == 50
        assert kwargs["provider_options"] == {"temperature": 0.2}

    def test_tool_loop_round_trips_the_turn(
        self, sdk: openai.OpenAI, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        fake_client.asend_conversation = AsyncMock(return_value=TOOL_TURN)
        first = sdk.chat.completions.create(
            model="claude",
            messages=[{"role": "user", "content": "find x"}],
            tools=TOOLS,
        )
        call = first.choices[0].message.tool_calls[0]
        assert first.choices[0].finish_reason == "tool_calls"
        assert call.function.name == "lookup"
        assert call.function.arguments == '{"q":"x"}'
        assert call.id.startswith("toolu_1~")

        fake_client.asend_conversation = AsyncMock(return_value=TEXT_TURN)
        sdk.chat.completions.create(
            model="claude",
            messages=[
                {"role": "user", "content": "find x"},
                first.choices[0].message.model_dump(exclude_none=True),
                {"role": "tool", "tool_call_id": call.id, "content": "found"},
            ],
            tools=TOOLS,
        )
        history = fake_client.asend_conversation.call_args.args[1]
        # The turn is replayed exactly, and the result names the provider id.
        assert history[1] == {"role": "assistant", "content": TOOL_TURN.raw_content}
        assert history[2]["content"][0]["tool_use_id"] == "toolu_1"
        assert history[2]["content"][0]["content"] == {"output": "found"}

    def test_foreign_tool_history_is_refused_off_openai(
        self, sdk: openai.OpenAI, pooled: MagicMock
    ) -> None:
        with pytest.raises(openai.BadRequestError) as caught:
            sdk.chat.completions.create(
                model="claude",
                messages=[
                    {"role": "user", "content": "find x"},
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_9",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": "{}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_9", "content": "x"},
                ],
            )
        assert caught.value.code == "unsupported_tool_history"

    def test_structured_output(
        self, sdk: openai.OpenAI, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        response = sdk.chat.completions.create(
            model="claude",
            messages=[{"role": "user", "content": "who"}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "person", "schema": {"type": "object"}},
            },
        )
        assert response.choices[0].message.content == '{"name": "Jane"}'
        assert fake_client.asend_structured_output.call_args.kwargs[
            "response_schema"
        ] == {"type": "object"}

    def test_buffered_stream_with_usage(
        self, sdk: openai.OpenAI, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        fake_client.asend_conversation = AsyncMock(return_value=TOOL_TURN)
        chunks = list(
            sdk.chat.completions.create(
                model="claude",
                messages=[{"role": "user", "content": "find x"}],
                tools=TOOLS,
                stream=True,
                stream_options={"include_usage": True},
            )
        )
        assert chunks[1].choices[0].delta.tool_calls[0].function.name == "lookup"
        assert chunks[-2].choices[0].finish_reason == "tool_calls"
        assert chunks[-1].choices == [] and chunks[-1].usage.total_tokens == 15

    def test_live_stream(
        self, sdk: openai.OpenAI, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        fake_client.send_prompt_streaming.return_value = iter(["he", "", "llo"])
        text = "".join(
            chunk.choices[0].delta.content or ""
            for chunk in sdk.chat.completions.create(
                model="claude",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )
            if chunk.choices
        )
        assert text == "hello"
        assert fake_client.send_prompt_streaming.call_args.args == ("hi",)
        fake_client.asend_conversation.assert_not_called()


class TestErrors:
    def test_unsupported_field_is_named(
        self, sdk: openai.OpenAI, pooled: MagicMock
    ) -> None:
        with pytest.raises(openai.BadRequestError) as caught:
            sdk.chat.completions.create(
                model="claude",
                messages=[{"role": "user", "content": "hi"}],
                logprobs=True,
            )
        assert caught.value.code == "unsupported_parameter"
        assert caught.value.param == "logprobs"

    def test_unknown_engine_is_model_not_found(self, sdk: openai.OpenAI) -> None:
        with pytest.raises(openai.NotFoundError) as caught:
            sdk.chat.completions.create(
                model="nope:thing", messages=[{"role": "user", "content": "hi"}]
            )
        assert caught.value.code == "model_not_found"

    def test_bad_key_is_an_openai_authentication_error(self) -> None:
        sdk = openai.OpenAI(
            base_url="http://testserver/openai/v1",
            api_key="wrong",
            http_client=TestClient(create_app()),
            max_retries=0,
        )
        with pytest.raises(openai.AuthenticationError) as caught:
            sdk.models.list()
        assert caught.value.body["type"] == "authentication_error"

    def test_validation_error_names_the_param(self, sdk: openai.OpenAI) -> None:
        with pytest.raises(openai.UnprocessableEntityError) as caught:
            sdk.chat.completions.create(model="claude", messages=[])
        assert caught.value.param == "messages"


class TestEmbeddingsAndModels:
    @pytest.fixture
    def embedder(self) -> MagicMock:
        client = MagicMock()
        client.agenerate_embeddings_batch = AsyncMock(
            return_value=[{"embedding": [0.5, -1.0]}, {"values": [0.25, 2.0]}]
        )
        with patch(
            "ai_api_unified_http.openai_compat.get_embeddings_client",
            return_value=client,
        ):
            yield client

    def test_float_and_base64(self, sdk: openai.OpenAI, embedder: MagicMock) -> None:
        response = sdk.embeddings.create(
            model="openai:text-embedding-3-small",
            input=["a", "b"],
            encoding_format="float",
        )
        assert [item.embedding for item in response.data] == [[0.5, -1.0], [0.25, 2.0]]
        raw = sdk.embeddings.with_raw_response.create(
            model="openai:text-embedding-3-small", input="a", encoding_format="base64"
        ).http_response.json()
        packed = base64.b64decode(raw["data"][0]["embedding"])
        assert struct.unpack("<2f", packed) == (0.5, -1.0)

    def test_token_arrays_are_refused(
        self, sdk: openai.OpenAI, embedder: MagicMock
    ) -> None:
        with pytest.raises(openai.BadRequestError):
            sdk.embeddings.create(model="openai", input=[[1, 2, 3]])

    def test_models_list(self, sdk: openai.OpenAI) -> None:
        ids = [model.id for model in sdk.models.list()]
        assert "claude" in ids and "openai" in ids


PNG: bytes = b"\x89PNG\r\n\x1a\n-fake-image"
PNG_URL: str = "data:image/png;base64," + base64.b64encode(PNG).decode()


def _image_message(url: str = PNG_URL) -> dict:
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": url}},
        ],
    }


class TestMedia:
    @pytest.fixture
    def prompted(self, fake_client: MagicMock) -> MagicMock:
        from datetime import UTC, datetime

        from ai_api_unified import AIPromptResult, AIRequestCostReport

        fake_client.asend_prompt_with_result = AsyncMock(
            return_value=AIPromptResult(
                text="a cat",
                usage=USAGE,
                cost=AIRequestCostReport(
                    request_id="t",
                    operation="x",
                    status="ok",
                    started_at_utc=datetime.now(UTC),
                    elapsed_ms=1.0,
                ),
            )
        )
        return fake_client

    def test_an_image_goes_on_the_prompt_call(
        self, sdk: openai.OpenAI, pooled: MagicMock, prompted: MagicMock
    ) -> None:
        response = sdk.chat.completions.create(
            model="claude",
            messages=[{"role": "system", "content": "Be brief."}, _image_message()],
            reasoning_effort="low",
        )
        assert response.choices[0].message.content == "a cat"
        assert response.choices[0].finish_reason == "stop"
        args, kwargs = prompted.asend_prompt_with_result.call_args
        assert args == ("What is this?",)
        params = kwargs["other_params"]
        assert params.included_data == [PNG]
        assert params.included_mime_types == ["image/png"]
        assert params.system_prompt == "Be brief."
        assert params.thinking.value == "low"
        prompted.asend_conversation.assert_not_called()

    def test_an_image_streams_live(
        self, sdk: openai.OpenAI, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        fake_client.send_prompt_streaming.return_value = iter(["a ", "cat"])
        text = "".join(
            chunk.choices[0].delta.content or ""
            for chunk in sdk.chat.completions.create(
                model="claude", messages=[_image_message()], stream=True
            )
            if chunk.choices
        )
        assert text == "a cat"
        params = fake_client.send_prompt_streaming.call_args.kwargs["other_params"]
        assert params.included_data == [PNG]

    @pytest.mark.parametrize(
        ("extra", "param"),
        [
            ({"tools": TOOLS}, "tools"),
            ({"temperature": 0.2}, "temperature"),
            ({"response_format": {"type": "json_object"}}, "response_format"),
        ],
    )
    def test_what_cannot_go_with_media_is_named(
        self, sdk: openai.OpenAI, pooled: MagicMock, extra: dict, param: str
    ) -> None:
        with pytest.raises(openai.BadRequestError) as caught:
            sdk.chat.completions.create(
                model="claude", messages=[_image_message()], **extra
            )
        assert caught.value.param == param

    def test_media_in_a_multi_turn_request_is_refused(
        self, sdk: openai.OpenAI, pooled: MagicMock
    ) -> None:
        with pytest.raises(openai.BadRequestError) as caught:
            sdk.chat.completions.create(
                model="claude",
                messages=[
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                    _image_message(),
                ],
            )
        assert caught.value.param == "messages"

    def test_a_remote_image_url_is_not_fetched(
        self, sdk: openai.OpenAI, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        with pytest.raises(openai.BadRequestError) as caught:
            sdk.chat.completions.create(
                model="claude",
                messages=[_image_message("http://169.254.169.254/latest/meta-data")],
            )
        assert caught.value.code == "unsupported_content"
        fake_client.asend_prompt_with_result.assert_not_called()

    def test_a_file_id_is_refused_and_file_data_reaches_the_library(
        self, sdk: openai.OpenAI, pooled: MagicMock, prompted: MagicMock
    ) -> None:
        with pytest.raises(openai.BadRequestError):
            sdk.chat.completions.create(
                model="claude",
                messages=[
                    {
                        "role": "user",
                        "content": [{"type": "file", "file": {"file_id": "file-1"}}],
                    }
                ],
            )
        pdf: str = "data:application/pdf;base64," + base64.b64encode(b"%PDF").decode()
        # Which types a model takes is the library's decision. It takes
        # images only today, so a PDF is refused with its own reason, and
        # widening the library widens this route with no change here.
        with pytest.raises(openai.BadRequestError) as caught:
            sdk.chat.completions.create(
                model="claude",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Summarize."},
                            {"type": "file", "file": {"file_data": pdf}},
                        ],
                    }
                ],
            )
        assert "PDF" in caught.value.message
        prompted.asend_prompt_with_result.assert_not_called()

    def test_an_image_outside_a_user_message_is_refused(
        self, sdk: openai.OpenAI, pooled: MagicMock
    ) -> None:
        with pytest.raises(openai.BadRequestError) as caught:
            sdk.chat.completions.create(
                model="claude",
                messages=[
                    {"role": "system", "content": _image_message()["content"]},
                    {"role": "user", "content": "hi"},
                ],
            )
        assert caught.value.code == "unsupported_content"


TWO_TOOLS = [
    TOOLS[0],
    {
        "type": "function",
        "function": {"name": "other", "parameters": {"type": "object"}},
    },
]


class TestRequiredToolChoice:
    def test_one_tool_is_forced_by_name(
        self, sdk: openai.OpenAI, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        sdk.chat.completions.create(
            model="claude",
            messages=[{"role": "user", "content": "hi"}],
            tools=TOOLS,
            tool_choice="required",
        )
        assert fake_client.asend_conversation.call_args.kwargs["tool_choice"] == (
            "lookup"
        )

    def test_several_tools_use_the_librarys_any_choice(
        self,
        sdk: openai.OpenAI,
        pooled: MagicMock,
        fake_client: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import ai_api_unified

        monkeypatch.setattr(ai_api_unified, "AI_TOOL_CHOICE_ANY", "*", raising=False)
        sdk.chat.completions.create(
            model="claude",
            messages=[{"role": "user", "content": "hi"}],
            tools=TWO_TOOLS,
            tool_choice="required",
        )
        assert fake_client.asend_conversation.call_args.kwargs["tool_choice"] == "*"

    def test_several_tools_are_refused_on_a_library_without_it(
        self, sdk: openai.OpenAI, pooled: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import ai_api_unified

        monkeypatch.delattr(ai_api_unified, "AI_TOOL_CHOICE_ANY", raising=False)
        with pytest.raises(openai.BadRequestError) as caught:
            sdk.chat.completions.create(
                model="claude",
                messages=[{"role": "user", "content": "hi"}],
                tools=TWO_TOOLS,
                tool_choice="required",
            )
        assert caught.value.param == "tool_choice"


def test_the_routes_are_listed_in_the_openapi_document() -> None:
    # A caller reading /openapi.json should find the compatible surface and
    # its request shape without reading the README.
    spec = TestClient(create_app()).get("/openapi.json").json()
    chat = spec["paths"]["/openai/v1/chat/completions"]["post"]
    assert chat["tags"] == ["openai-compatible"]
    assert "requestBody" in chat
    assert "/openai/v1/embeddings" in spec["paths"]
    assert "/openai/v1/models" in spec["paths"]
