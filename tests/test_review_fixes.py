# tests/test_review_fixes.py

"""
Fixes from the 2026-12-04 adversarial review: a guardrail-checked
deployment never takes the unchecked prompt stream; a chunked body is held
to the general limit before authentication; and the media routes' larger
limit is for images and PDFs, not text.
"""

import base64
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest
from ai_api_unified import (
    AIFinishReason,
    AIPromptResult,
    AIRequestCostReport,
    AITokenUsage,
    AITurnResult,
)
from fastapi.testclient import TestClient
from turn_stream_fake import wire_turn_stream

from ai_api_unified_http import openai_compat, request_limits, routes_v1
from ai_api_unified_http.app import create_app

TEST_API_KEY: str = "test-suite-key"
USAGE = AITokenUsage(input_tokens=10, output_tokens=5, total_tokens=15)
TURN = AITurnResult(
    text="checked answer",
    finish_reason=AIFinishReason.COMPLETE,
    raw_content=[{"type": "text", "text": "checked answer"}],
    usage=USAGE,
)
MIB: int = 1_048_576


@pytest.fixture
def fake_client() -> MagicMock:
    from datetime import UTC, datetime

    client = MagicMock()
    client.capabilities.pricing = None
    client.asend_conversation = AsyncMock(return_value=TURN)
    client.asend_prompt_with_result = AsyncMock(
        return_value=AIPromptResult(
            text="checked answer",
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
    client.send_prompt_streaming = MagicMock(
        side_effect=AssertionError("the unchecked prompt stream was used")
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
def output_checked():
    with (
        patch.object(routes_v1, "output_checks_configured", return_value=True),
        patch.object(openai_compat, "output_checks_configured", return_value=True),
    ):
        yield


class TestOutputChecksCloseTheLiveStream:
    def test_completions_stream_is_served_checked(
        self,
        client: TestClient,
        pooled: None,
        fake_client: MagicMock,
        output_checked: None,
    ) -> None:
        response = client.post(
            "/v1/completions",
            json={"engine": "claude", "prompt": "hi", "stream": True},
        )
        assert response.status_code == 200
        assert 'event: chunk\ndata: {"text":"checked answer"}' in response.text
        assert "event: done" in response.text
        fake_client.asend_prompt_with_result.assert_awaited()

    def test_compat_single_message_stream_is_served_checked(
        self, pooled: None, fake_client: MagicMock, output_checked: None
    ) -> None:
        sdk = openai.OpenAI(
            base_url="http://testserver/openai/v1",
            api_key=TEST_API_KEY,
            http_client=TestClient(create_app()),
            max_retries=0,
        )
        text = "".join(
            chunk.choices[0].delta.content or ""
            for chunk in sdk.chat.completions.create(
                model="claude",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )
            if chunk.choices
        )
        assert text == "checked answer"
        fake_client.asend_conversation.assert_awaited()


class TestChunkedBodiesBeforeAuth:
    def test_a_chunked_body_on_a_media_route_gets_the_general_limit(
        self, anonymous_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(request_limits.MAX_REQUEST_BYTES_ENV, "1000")

        def _chunks():
            for _ in range(10):
                yield b"x" * 500

        response = anonymous_client.post(
            "/v1/completions",
            content=_chunks(),
            headers={"content-type": "application/json"},
        )
        # Refused for size before authentication ever reads it.
        assert response.status_code == 413
        assert request_limits.MAX_REQUEST_BYTES_ENV in response.json()["detail"]

    def test_a_declared_media_body_still_gets_the_media_limit(
        self, anonymous_client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(request_limits.MAX_REQUEST_BYTES_ENV, "1000")
        response = anonymous_client.post(
            "/v1/completions", json={"engine": "claude", "prompt": "x" * 5000}
        )
        # Past the size check; refused by authentication instead.
        assert response.status_code == 401


class TestTextKeepsTheGeneralLimit:
    def test_a_text_only_turn_over_the_general_limit_is_413(
        self, client: TestClient, pooled: None, fake_client: MagicMock
    ) -> None:
        response = client.post(
            "/v1/conversations/turn",
            json={
                "engine": "claude",
                "system_prompt": "s",
                "messages": [{"role": "user", "content": "x" * (2 * MIB)}],
            },
        )
        assert response.status_code == 413
        assert "images and PDFs" in response.json()["detail"]
        fake_client.asend_conversation.assert_not_called()

    def test_an_image_over_the_general_limit_is_allowed(
        self, client: TestClient, pooled: None, fake_client: MagicMock
    ) -> None:
        image: str = base64.b64encode(b"\x89PNG" + b"x" * (2 * MIB)).decode()
        response = client.post(
            "/v1/conversations/turn",
            json={
                "engine": "claude",
                "system_prompt": "s",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "what is this?"},
                            {"type": "media", "mime_type": "image/png", "data": image},
                        ],
                    }
                ],
            },
        )
        assert response.status_code == 200, response.text[:200]

    def test_a_text_file_counts_as_text(
        self, client: TestClient, pooled: None, fake_client: MagicMock
    ) -> None:
        text_file: str = base64.b64encode(b"a" * (2 * MIB)).decode()
        response = client.post(
            "/v1/completions",
            json={
                "engine": "claude",
                "prompt": "summarize",
                "attachments": [{"mime_type": "text/plain", "data": text_file}],
            },
        )
        assert response.status_code == 413

    def test_compat_text_over_the_limit_is_an_openai_413(
        self, pooled: None, fake_client: MagicMock
    ) -> None:
        sdk = openai.OpenAI(
            base_url="http://testserver/openai/v1",
            api_key=TEST_API_KEY,
            http_client=TestClient(create_app()),
            max_retries=0,
        )
        with pytest.raises(openai.APIStatusError) as raised:
            sdk.chat.completions.create(
                model="claude", messages=[{"role": "user", "content": "x" * (2 * MIB)}]
            )
        assert raised.value.status_code == 413
        fake_client.asend_conversation.assert_not_called()

    def test_text_bytes_skips_only_binary_media(self) -> None:
        from ai_api_unified_http.media_limits import text_bytes

        big: str = "x" * 10_000
        assert (
            text_bytes({"type": "media", "mime_type": "image/png", "data": big}) < 100
        )
        assert text_bytes({"mime_type": "application/pdf", "data": big}) < 100
        assert text_bytes({"url": f"data:image/png;base64,{big}"}) < 100
        assert text_bytes({"file_data": f"data:application/pdf;base64,{big}"}) < 100
        assert (
            text_bytes({"type": "media", "mime_type": "text/plain", "data": big})
            > 10_000
        )
        assert text_bytes({"url": f"data:text/plain;base64,{big}"}) > 10_000

    def test_the_check_is_off_when_the_limit_is(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ai_api_unified_http.media_limits import check_text_within_limit

        monkeypatch.setenv(request_limits.MAX_REQUEST_BYTES_ENV, "0")
        check_text_within_limit({"prompt": "x" * (3 * MIB)})


# ── Second round: items 9, 14, 19, 20, 21 ──────────────────────────────────


def _sdk() -> openai.OpenAI:
    return openai.OpenAI(
        base_url="http://testserver/openai/v1",
        api_key=TEST_API_KEY,
        http_client=TestClient(create_app()),
        max_retries=0,
    )


REASONED = AITurnResult(
    text="answer",
    finish_reason=AIFinishReason.COMPLETE,
    raw_content=[{"type": "text", "text": "answer"}],
    usage=USAGE,
    thinking_text="my reasoning",
)


class TestStreamErrorsKeepTheirStatus:
    def test_a_refused_tool_choice_on_a_stream_is_a_400(
        self, pooled: None, fake_client: MagicMock
    ) -> None:
        fake_client.asend_conversation = AsyncMock(
            side_effect=ValueError(
                f"claude-opus-5-5 {routes_v1._FORCED_TOOL_CHOICE} instead."
            )
        )
        with pytest.raises(openai.BadRequestError) as raised:
            list(
                _sdk().chat.completions.create(
                    model="claude",
                    messages=[{"role": "user", "content": "hi"}],
                    tools=[
                        {
                            "type": "function",
                            "function": {"name": "f", "parameters": {"type": "object"}},
                        }
                    ],
                    tool_choice={"type": "function", "function": {"name": "f"}},
                    stream=True,
                )
            )
        assert raised.value.code == "unsupported_parameter"

    def test_a_blocked_input_on_a_stream_is_a_422(
        self, pooled: None, fake_client: MagicMock
    ) -> None:
        from ai_api_unified import AiGuardrailBlockedError

        fake_client.asend_conversation = AsyncMock(
            side_effect=AiGuardrailBlockedError(
                "blocked", check="prompt_injection", direction="input", backend="rules"
            )
        )
        with pytest.raises(openai.APIStatusError) as raised:
            list(
                _sdk().chat.completions.create(
                    model="claude",
                    messages=[{"role": "user", "content": "hi"}],
                    temperature=0.2,
                    stream=True,
                )
            )
        assert raised.value.status_code == 422

    def test_a_slow_first_event_still_streams(
        self, pooled: None, fake_client: MagicMock
    ) -> None:
        import asyncio

        from ai_api_unified import AIConversationStreamEvent

        from ai_api_unified_http import turn_streaming

        async def _slow(*args: Any, **kwargs: Any) -> Any:
            await asyncio.sleep(0.05)
            yield AIConversationStreamEvent(text="late")
            yield AIConversationStreamEvent(turn=TURN)

        async def _fast_peek(events: Any) -> Any:
            return await turn_streaming.peek_first_event(events, seconds=0.001)

        fake_client.asend_conversation_streaming = _slow
        with patch.object(openai_compat, "peek_first_event", _fast_peek):
            text = "".join(
                c.choices[0].delta.content or ""
                for c in _sdk().chat.completions.create(
                    model="claude",
                    messages=[{"role": "user", "content": "hi"}],
                    temperature=0.2,
                    stream=True,
                )
                if c.choices
            )
        assert text == "late"


class TestReasoning:
    def test_include_reasoning_must_be_true(
        self, pooled: None, fake_client: MagicMock
    ) -> None:
        fake_client.asend_conversation = AsyncMock(return_value=REASONED)
        response = _sdk().chat.completions.create(
            model="claude",
            messages=[{"role": "user", "content": "hi"}],
            extra_body={"include_reasoning": "false"},
        )
        assert "reasoning_content" not in (
            response.choices[0].message.model_extra or {}
        )

    def test_a_buffered_stream_carries_reasoning(
        self, pooled: None, fake_client: MagicMock, output_checked: None
    ) -> None:
        fake_client.asend_conversation = AsyncMock(return_value=REASONED)
        chunks = list(
            _sdk().chat.completions.create(
                model="claude",
                messages=[{"role": "user", "content": "hi"}],
                temperature=0.2,
                stream=True,
                extra_body={"include_reasoning": True},
            )
        )
        reasoning = [
            (c.choices[0].delta.model_extra or {}).get("reasoning_content")
            for c in chunks
            if c.choices
        ]
        assert "my reasoning" in reasoning

    def test_a_streamed_responses_summary_is_a_reasoning_item(
        self, pooled: None, fake_client: MagicMock
    ) -> None:
        fake_client.asend_conversation = AsyncMock(return_value=REASONED)
        events = list(
            _sdk().responses.create(
                model="claude", input="hi", reasoning={"summary": "auto"}, stream=True
            )
        )
        kinds = [event.type for event in events]
        assert "response.reasoning_summary_text.delta" in kinds
        completed = events[-1].response
        assert completed.output[0].type == "reasoning"
        assert completed.output[0].summary[0].text == "my reasoning"
        assert completed.output_text == "answer"


class TestRoutedStreamNamesItsModel:
    def test_the_closing_chunks_name_the_routed_model(
        self, pooled: None, fake_client: MagicMock
    ) -> None:
        from ai_api_unified_http.fallback import ServedRoute

        routed = ServedRoute("claude", "claude-haiku-5-5", routed=True)
        with patch.object(openai_compat, "served_route_of_result", return_value=routed):
            chunks = list(
                _sdk().chat.completions.create(
                    model="auto",
                    messages=[{"role": "user", "content": "hi"}],
                    temperature=0.2,
                    stream=True,
                )
            )
        assert chunks[-1].model == "claude:claude-haiku-5-5"


class TestDocumentStreamGuardrail:
    def test_a_block_after_output_carries_the_guardrail_fields(
        self, client: TestClient, pooled: None, fake_client: MagicMock
    ) -> None:
        from ai_api_unified import AIConversationStreamEvent, AiGuardrailBlockedError

        async def _blocked(*args: Any, **kwargs: Any) -> Any:
            yield AIConversationStreamEvent(text="part")
            raise AiGuardrailBlockedError(
                "blocked", check="custom_rule", direction="input", backend="rules"
            )

        fake_client.asend_conversation_streaming = _blocked
        pdf: str = base64.b64encode(b"%PDF-1.4 x").decode()
        response = client.post(
            "/v1/completions",
            json={
                "engine": "claude",
                "prompt": "summarize",
                "stream": True,
                "attachments": [{"mime_type": "application/pdf", "data": pdf}],
            },
        )
        assert '"error": "guardrail_blocked"' in response.text.replace('":"', '": "')
        assert "custom_rule" in response.text
