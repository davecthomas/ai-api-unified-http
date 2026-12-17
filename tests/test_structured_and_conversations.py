# tests/test_structured_and_conversations.py

"""
The two endpoints that return typed results.

Both carry usage and a finish reason natively, so the tests care about what
the service does with them: surfacing a null `data` honestly, converting tool
schemas without executing anything, and round-tripping provider content
through an opaque token the caller never has to understand.
"""

import base64
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from ai_api_unified import (
    AIFinishReason,
    AIPromptCacheHint,
    AIPromptCacheRetention,
    AiProviderCapabilityUnsupportedError,
    AIStructuredOutputResult,
    AITokenUsage,
    AIToolCall,
    AITurnResult,
)
from fastapi.testclient import TestClient

from ai_api_unified_http.conversation_token import (
    InvalidConversationTokenError,
    decode_conversation_token,
    encode_conversation_token,
    encode_turn_messages,
    output_redaction_on,
    replay_messages,
)

STRUCTURED: str = "/v1/structured"
TURN: str = "/v1/conversations/turn"

USAGE = AITokenUsage(
    input_tokens=10, output_tokens=5, cached_input_tokens=0, total_tokens=15
)

# A Bedrock turn whose reasoning came back encrypted. boto3 hands
# `redactedContent` over as bytes, and Bedrock wants the same bytes back on
# the next turn.
BEDROCK_REDACTED_TURN: dict[str, Any] = {
    "role": "assistant",
    "content": [
        {"reasoningContent": {"redactedContent": b"\x00\x9f encrypted \xff"}},
        {"text": "hello"},
    ],
}


@pytest.fixture
def fake_client() -> MagicMock:
    client = MagicMock()
    client.asend_structured_output = AsyncMock(
        return_value=AIStructuredOutputResult(
            data={"name": "Jane"},
            finish_reason=AIFinishReason.COMPLETE,
            usage=USAGE,
            raw_text='{"name": "Jane"}',
        )
    )
    client.asend_conversation = AsyncMock(
        return_value=AITurnResult(
            text="hello",
            tool_calls=[],
            finish_reason=AIFinishReason.COMPLETE,
            raw_content=[{"type": "text", "text": "hello"}],
            usage=USAGE,
        )
    )
    # The Anthropic shape: the engine wraps its content blocks in a message.
    client.extend_messages_with_turn.side_effect = lambda messages, turn: [
        *messages,
        {"role": "assistant", "content": turn.raw_content},
    ]
    return client


@pytest.fixture
def pooled(fake_client: MagicMock):
    with patch(
        "ai_api_unified_http.routes_v1.get_completions_client", return_value=fake_client
    ) as getter:
        yield getter


class TestStructured:
    def test_returns_parsed_data_with_usage(
        self, client: TestClient, pooled: MagicMock
    ) -> None:
        response = client.post(
            STRUCTURED,
            json={
                "engine": "openai",
                "prompt": "Extract the name: Jane",
                "response_schema": {"type": "object"},
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["data"] == {"name": "Jane"}
        assert body["finish_reason"] == "complete"
        assert body["usage"]["input_tokens"] == 10
        assert body["raw_text"] == '{"name": "Jane"}'

    @pytest.mark.parametrize("reason", [AIFinishReason.LENGTH, AIFinishReason.REFUSAL])
    def test_null_data_is_reported_with_its_reason(
        self, client: TestClient, fake_client: MagicMock, reason: AIFinishReason
    ) -> None:
        # A truncated or refused response must not read as an empty result.
        # raw_text stays populated so the caller can see what came back.
        fake_client.asend_structured_output.return_value = AIStructuredOutputResult(
            data=None, finish_reason=reason, usage=USAGE, raw_text='{"partial'
        )
        with patch(
            "ai_api_unified_http.routes_v1.get_completions_client",
            return_value=fake_client,
        ):
            response = client.post(
                STRUCTURED,
                json={
                    "engine": "openai",
                    "prompt": "x",
                    "response_schema": {"type": "object"},
                },
            )
        body = response.json()
        assert response.status_code == 200
        assert body["data"] is None
        assert body["finish_reason"] == reason.value
        assert body["raw_text"] == '{"partial'

    def test_neither_prompt_nor_messages_is_400(
        self, client: TestClient, pooled: MagicMock
    ) -> None:
        response = client.post(
            STRUCTURED, json={"engine": "openai", "response_schema": {}}
        )
        assert response.status_code == 400

    def test_messages_alone_is_accepted(
        self, client: TestClient, pooled: MagicMock
    ) -> None:
        response = client.post(
            STRUCTURED,
            json={
                "engine": "openai",
                "messages": [{"role": "user", "content": "hi"}],
                "response_schema": {},
            },
        )
        assert response.status_code == 200

    def test_omitted_token_budget_does_not_override_the_library_default(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        # asend_structured_output defaults max_response_tokens to 2048, not
        # None. Forwarding None would replace a working default with an
        # invalid value.
        client.post(
            STRUCTURED,
            json={"engine": "openai", "prompt": "x", "response_schema": {}},
        )
        _, kwargs = fake_client.asend_structured_output.call_args
        assert "max_response_tokens" not in kwargs

    def test_explicit_token_budget_is_forwarded(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        client.post(
            STRUCTURED,
            json={
                "engine": "openai",
                "prompt": "x",
                "response_schema": {},
                "max_response_tokens": 512,
            },
        )
        _, kwargs = fake_client.asend_structured_output.call_args
        assert kwargs["max_response_tokens"] == 512

    def test_a_cache_request_is_forwarded(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        client.post(
            STRUCTURED,
            json={
                "engine": "claude",
                "prompt": "x",
                "response_schema": {},
                "prompt_cache": {"retention": "extended"},
            },
        )
        _, kwargs = fake_client.asend_structured_output.call_args
        assert kwargs["prompt_cache"] == AIPromptCacheHint(
            retention=AIPromptCacheRetention.EXTENDED
        )


class TestConversationTurn:
    def test_returns_text_usage_and_a_token(
        self, client: TestClient, pooled: MagicMock
    ) -> None:
        response = client.post(
            TURN, json={"engine": "claude", "system_prompt": "s", "messages": []}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["text"] == "hello"
        assert body["finish_reason"] == "complete"
        assert body["usage"]["total_tokens"] == 15
        assert body["conversation_token"]

    def test_tool_calls_are_surfaced_for_the_caller_to_execute(
        self, client: TestClient, fake_client: MagicMock
    ) -> None:
        # The service never runs a tool. It reports what the model asked for
        # and the caller executes it inside their own trust boundary.
        fake_client.asend_conversation.return_value = AITurnResult(
            text=None,
            tool_calls=[AIToolCall(id="call_1", name="lookup", input={"q": "weather"})],
            finish_reason=AIFinishReason.TOOL_USE,
            raw_content=[{"type": "tool_use", "id": "call_1"}],
            usage=USAGE,
        )
        with patch(
            "ai_api_unified_http.routes_v1.get_completions_client",
            return_value=fake_client,
        ):
            response = client.post(
                TURN, json={"engine": "claude", "system_prompt": "s", "messages": []}
            )
        body = response.json()
        assert body["finish_reason"] == "tool_use"
        assert body["tool_calls"] == [
            {
                "id": "call_1",
                "name": "lookup",
                "input": {"q": "weather"},
                "builtin_tool": None,
            }
        ]

    def test_tool_schemas_are_converted_without_being_executed(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        client.post(
            TURN,
            json={
                "engine": "claude",
                "system_prompt": "s",
                "messages": [],
                "tools": [
                    {
                        "name": "lookup",
                        "description": "look something up",
                        "input_schema": {"type": "object"},
                    }
                ],
                "tool_choice": "auto",
            },
        )
        _, kwargs = fake_client.asend_conversation.call_args
        assert [tool.name for tool in kwargs["tools"]] == ["lookup"]
        assert kwargs["tool_choice"] == "auto"

    def test_no_tools_sends_none_rather_than_an_empty_list(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        client.post(
            TURN, json={"engine": "claude", "system_prompt": "s", "messages": []}
        )
        _, kwargs = fake_client.asend_conversation.call_args
        assert kwargs["tools"] is None

    def test_a_token_is_decoded_in_the_position_the_caller_placed_it(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        # Ordering is the caller's, because only they know where a new user
        # message belongs relative to the previous assistant turn. Appending
        # for them would produce [user, user, assistant] and reorder the
        # conversation.
        content = [{"type": "text", "text": "earlier reply"}]
        token = encode_conversation_token(content)

        client.post(
            TURN,
            json={
                "engine": "claude",
                "system_prompt": "s",
                "messages": [
                    {"role": "user", "content": "first"},
                    {"role": "assistant", "content": token},
                    {"role": "user", "content": "follow up"},
                ],
            },
        )
        args, _ = fake_client.asend_conversation.call_args
        sent = args[1]
        assert sent[0] == {"role": "user", "content": "first"}
        assert sent[1] == {"role": "assistant", "content": content}
        assert sent[2] == {"role": "user", "content": "follow up"}

    def test_a_v2_token_is_replaced_by_the_messages_it_carries(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        # OpenAI's turn is a whole message, not content to wrap. A v1 token
        # nested it inside the caller's message, which OpenAI rejected.
        openai_turn = {"role": "assistant", "content": "Blue.", "annotations": []}
        token = encode_turn_messages([openai_turn])

        client.post(
            TURN,
            json={
                "engine": "openai",
                "system_prompt": "s",
                "messages": [
                    {"role": "user", "content": "first"},
                    {"role": "assistant", "content": token},
                    {"role": "user", "content": "follow up"},
                ],
            },
        )
        args, _ = fake_client.asend_conversation.call_args
        assert args[1] == [
            {"role": "user", "content": "first"},
            openai_turn,
            {"role": "user", "content": "follow up"},
        ]

    def test_the_token_carries_the_serving_engines_own_shape(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        gemini_turn = {"role": "model", "parts": [{"text": "hello"}]}
        fake_client.extend_messages_with_turn.side_effect = lambda messages, turn: [
            *messages,
            gemini_turn,
        ]
        token = client.post(
            TURN, json={"engine": "google-gemini", "system_prompt": "s", "messages": []}
        ).json()["conversation_token"]

        assert token.startswith("v2.")
        assert decode_conversation_token(token) == {"messages": [gemini_turn]}

    def test_a_model_without_tool_use_gets_a_v1_token(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        # extend_messages_with_turn refuses on such a model; the turn still
        # has to come back replayable.
        fake_client.extend_messages_with_turn.side_effect = (
            AiProviderCapabilityUnsupportedError("no tool use")
        )
        token = client.post(
            TURN, json={"engine": "claude", "system_prompt": "s", "messages": []}
        ).json()["conversation_token"]

        assert token.startswith("v1.")
        assert decode_conversation_token(token) == [{"type": "text", "text": "hello"}]

    def test_a_model_without_tool_use_keeps_its_bytes(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        # v1 is plain JSON, so content holding bytes goes out as a v3 token of
        # the message v1 replay would have built.
        fake_client.extend_messages_with_turn.side_effect = (
            AiProviderCapabilityUnsupportedError("no tool use")
        )
        content: list[dict[str, Any]] = BEDROCK_REDACTED_TURN["content"]
        fake_client.asend_conversation.return_value = AITurnResult(
            text="hello",
            tool_calls=[],
            finish_reason=AIFinishReason.COMPLETE,
            raw_content=content,
            usage=USAGE,
        )
        token: str = client.post(
            TURN, json={"engine": "bedrock", "system_prompt": "s", "messages": []}
        ).json()["conversation_token"]
        assert token.startswith("v3.")

        client.post(
            TURN,
            json={
                "engine": "bedrock",
                "system_prompt": "s",
                "messages": [
                    {"role": "user", "content": "first"},
                    {"role": "assistant", "content": token},
                ],
            },
        )
        args, _ = fake_client.asend_conversation.call_args
        assert args[1][1] == {"role": "assistant", "content": content}

    def test_output_redaction_withholds_the_token(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        # The library redacts the turn's text, not its raw content, and the
        # token would hand that raw content to the caller.
        with patch(
            "ai_api_unified_http.routes_v1.output_redaction_on", return_value=True
        ):
            response = client.post(
                TURN, json={"engine": "claude", "system_prompt": "s", "messages": []}
            )
        assert response.status_code == 200
        assert response.json()["text"] == "hello"
        assert response.json()["conversation_token"] is None
        fake_client.extend_messages_with_turn.assert_not_called()

    def test_a_bedrock_turn_with_encrypted_reasoning_replays_its_bytes(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        # Plain JSON cannot carry bytes, so packing this turn was a 500 after
        # the provider call had been paid for. A v3 token tags them.
        fake_client.extend_messages_with_turn.side_effect = lambda messages, turn: [
            *messages,
            BEDROCK_REDACTED_TURN,
        ]
        first = client.post(
            TURN, json={"engine": "bedrock", "system_prompt": "s", "messages": []}
        )
        assert first.status_code == 200
        token: str = first.json()["conversation_token"]
        assert token.startswith("v3.")

        client.post(
            TURN,
            json={
                "engine": "bedrock",
                "system_prompt": "s",
                "messages": [
                    {"role": "user", "content": "first"},
                    {"role": "assistant", "content": token},
                    {"role": "user", "content": "follow up"},
                ],
            },
        )
        args, _ = fake_client.asend_conversation.call_args
        assert args[1] == [
            {"role": "user", "content": "first"},
            BEDROCK_REDACTED_TURN,
            {"role": "user", "content": "follow up"},
        ]

    def test_a_turn_the_token_cannot_carry_still_returns(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        # The turn is already paid for: its text goes back without a token
        # rather than as a 500.
        fake_client.extend_messages_with_turn.side_effect = lambda messages, turn: [
            *messages,
            {"role": "assistant", "content": {"not", "json"}},
        ]
        response = client.post(
            TURN, json={"engine": "bedrock", "system_prompt": "s", "messages": []}
        )
        assert response.status_code == 200
        assert response.json()["text"] == "hello"
        assert response.json()["conversation_token"] is None

    def test_a_v2_token_without_a_turn_is_refused(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        from ai_api_unified_http.conversation_token import _pack

        response = client.post(
            TURN,
            json={
                "engine": "claude",
                "system_prompt": "s",
                "messages": [{"role": "assistant", "content": _pack("v2", [1, 2])}],
            },
        )
        assert response.status_code == 400
        fake_client.asend_conversation.assert_not_called()

    def test_ordinary_assistant_text_is_left_alone(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        client.post(
            TURN,
            json={
                "engine": "claude",
                "system_prompt": "s",
                "messages": [{"role": "assistant", "content": "just text"}],
            },
        )
        args, _ = fake_client.asend_conversation.call_args
        assert args[1][0]["content"] == "just text"

    def test_a_token_shaped_user_message_is_not_decoded(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        # Only assistant turns carry tokens. A user quoting one is text.
        token = encode_conversation_token([{"type": "text", "text": "x"}])
        client.post(
            TURN,
            json={
                "engine": "claude",
                "system_prompt": "s",
                "messages": [{"role": "user", "content": token}],
            },
        )
        args, _ = fake_client.asend_conversation.call_args
        assert args[1][0]["content"] == token

    @pytest.mark.parametrize(
        "bad_token",
        ["v1.!!!not-base64!!!", "v99.eyJhIjogMX0=", "v1.", "v3.!!!not-base64!!!"],
    )
    def test_an_unusable_token_is_400_not_a_provider_call(
        self, client: TestClient, pooled: MagicMock, bad_token: str
    ) -> None:
        # Caller-fixable, and it must fail before spending money on a provider
        # call built from content the service could not decode. A v99 token is
        # rejected rather than passed through as literal assistant text.
        response = client.post(
            TURN,
            json={
                "engine": "claude",
                "system_prompt": "s",
                "messages": [{"role": "assistant", "content": bad_token}],
            },
        )
        assert response.status_code == 400
        pooled.assert_not_called()

    def test_a_turn_with_no_content_omits_the_token(
        self, client: TestClient, fake_client: MagicMock
    ) -> None:
        fake_client.asend_conversation.return_value = AITurnResult(
            text="hi",
            tool_calls=[],
            finish_reason=AIFinishReason.COMPLETE,
            raw_content=None,
            usage=USAGE,
        )
        with patch(
            "ai_api_unified_http.routes_v1.get_completions_client",
            return_value=fake_client,
        ):
            response = client.post(
                TURN, json={"engine": "claude", "system_prompt": "s", "messages": []}
            )
        assert response.json()["conversation_token"] is None

    def test_a_cache_request_is_forwarded(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        client.post(
            TURN,
            json={
                "engine": "claude",
                "system_prompt": "s",
                "messages": [],
                "prompt_cache": {"retention": "default"},
            },
        )
        _, kwargs = fake_client.asend_conversation.call_args
        assert kwargs["prompt_cache"] == AIPromptCacheHint()

    def test_no_cache_request_sends_none(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        client.post(
            TURN, json={"engine": "claude", "system_prompt": "s", "messages": []}
        )
        _, kwargs = fake_client.asend_conversation.call_args
        assert kwargs["prompt_cache"] is None

    def test_a_refused_forced_tool_choice_is_400(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        # Claude Opus 5.5 and Fable 5.1 refuse any forced choice. The library
        # says so with a bare ValueError before the network call, which would
        # otherwise leave as a 500 the caller cannot act on.
        fake_client.asend_conversation.side_effect = ValueError(
            "claude-opus-5-5 does not accept a forced tool_choice. Pass "
            "tool_choice=None and name the tool in the prompt instead."
        )
        response = client.post(
            TURN,
            json={
                "engine": "claude",
                "model": "claude-opus-5-5",
                "system_prompt": "s",
                "messages": [{"role": "user", "content": "hi"}],
                "tool_choice": "lookup",
            },
        )
        assert response.status_code == 400
        assert "forced tool_choice" in response.json()["detail"]

    def test_an_unrelated_value_error_is_still_a_500(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        fake_client.asend_conversation.side_effect = ValueError("Empty response")
        response = client.post(
            TURN,
            json={
                "engine": "claude",
                "system_prompt": "s",
                "messages": [],
                "tool_choice": "lookup",
            },
        )
        assert response.status_code == 500


class TestConversationToken:
    def test_round_trips_provider_content(self) -> None:
        content = [{"type": "text", "text": "hi"}, {"type": "tool_use", "id": "x"}]
        assert decode_conversation_token(encode_conversation_token(content)) == content

    def test_none_content_produces_no_token(self) -> None:
        assert encode_conversation_token(None) is None

    def test_token_is_opaque_rather_than_readable_json(self) -> None:
        # If the token were plain JSON, clients would parse it and a provider's
        # internal shape would become this service's public contract.
        token = encode_conversation_token([{"type": "text", "text": "secret-ish"}])
        assert "text" not in token
        assert token.startswith("v1.")

    def test_a_future_version_is_rejected_clearly(self) -> None:
        # The version prefix exists so an old token fails with a message
        # instead of being replayed to a provider as malformed content.
        with pytest.raises(InvalidConversationTokenError) as caught:
            decode_conversation_token("v99.eyJhIjogMX0=")
        assert "new conversation" in str(caught.value)

    @pytest.mark.parametrize(
        "bad", ["no-separator", "v1.@@@", "v1.aGVsbG8=", "v3.@@@", "v3.aGVsbG8="]
    )
    def test_malformed_tokens_raise(self, bad: str) -> None:
        with pytest.raises(InvalidConversationTokenError):
            decode_conversation_token(bad)

    @pytest.mark.parametrize(
        ("direction", "expected"),
        [
            ("input_only", False),
            ("output_only", True),
            ("input_output", True),
        ],
    )
    def test_output_redaction_follows_the_direction(
        self, direction: str, expected: bool
    ) -> None:
        settings = MagicMock(direction=direction)
        with patch("ai_api_unified_http.conversation_token.MiddlewareConfig") as config:
            config.return_value.get_pii_redaction_settings.return_value = settings
            assert output_redaction_on() is expected

    def test_redaction_off_redacts_no_output(self) -> None:
        with patch("ai_api_unified_http.conversation_token.MiddlewareConfig") as config:
            config.return_value.get_pii_redaction_settings.return_value = None
            assert output_redaction_on() is False

    def test_the_shipped_profile_redacts_no_output(self) -> None:
        # Read through the real library: the shipped models.json has
        # redaction off, so tokens are issued.
        assert output_redaction_on() is False

    def test_bytes_survive_the_round_trip(self) -> None:
        token: str | None = encode_turn_messages([BEDROCK_REDACTED_TURN])
        assert token is not None and token.startswith("v3.")
        assert decode_conversation_token(token) == {"messages": [BEDROCK_REDACTED_TURN]}
        assert replay_messages({"role": "assistant", "content": token}) == [
            BEDROCK_REDACTED_TURN
        ]

    def test_a_plain_json_turn_stays_v2(self) -> None:
        # Tokens already in callers' hands are v2; a turn without bytes keeps
        # that encoding.
        turn: dict[str, Any] = {"role": "assistant", "content": "Blue."}
        token: str | None = encode_turn_messages([turn])
        assert token is not None and token.startswith("v2.")
        assert decode_conversation_token(token) == {"messages": [turn]}

    def test_a_v3_token_with_corrupt_bytes_raises(self) -> None:
        body: dict[str, Any] = {
            "messages": [{"role": "assistant", "content": [{"__bytes__": "!!"}]}]
        }
        token: str = "v3." + base64.urlsafe_b64encode(json.dumps(body).encode()).decode(
            "ascii"
        )
        with pytest.raises(InvalidConversationTokenError) as caught:
            decode_conversation_token(token)
        assert "Echo the token back" in str(caught.value)

    def test_content_json_cannot_carry_produces_no_token(self) -> None:
        assert encode_conversation_token({"not", "json"}) is None
        assert (
            encode_turn_messages([{"role": "assistant", "content": {"not", "json"}}])
            is None
        )
