# tests/test_streamed_turns.py

"""
Streamed conversation turns: the native SSE stream and the OpenAI chunk
stream, the cases that stay buffered (grant keys, output guardrails), the
keepalive on a silent stream, and closing the provider stream when the
client goes away.
"""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest
from ai_api_unified import (
    AIConversationStreamEvent,
    AIFinishReason,
    AiProviderRequestError,
    AITokenUsage,
    AIToolCall,
    AITurnResult,
)
from fastapi.testclient import TestClient
from turn_stream_fake import wire_turn_stream

from ai_api_unified_http import openai_compat, routes_v1, turn_streaming
from ai_api_unified_http.app import create_app

TEST_API_KEY: str = "test-suite-key"
USAGE = AITokenUsage(input_tokens=10, output_tokens=5, total_tokens=15)
TURN = AITurnResult(
    text="hello there",
    finish_reason=AIFinishReason.COMPLETE,
    raw_content=[{"type": "text", "text": "hello there"}],
    usage=USAGE,
    thinking_text="greet",
)
TOOL_TURN = AITurnResult(
    text=None,
    tool_calls=[AIToolCall(id="toolu_1", name="lookup", input={"q": "x"})],
    finish_reason=AIFinishReason.TOOL_USE,
    raw_content=[{"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}],
    usage=USAGE,
)
TURN_BODY: dict[str, Any] = {
    "engine": "claude",
    "system_prompt": "s",
    "messages": [{"role": "user", "content": "hi"}],
    "stream": True,
}


def _events(body: str) -> list[tuple[str, Any]]:
    """The SSE events in a body, as (name, data); comments as (':', text)."""
    out: list[tuple[str, Any]] = []
    for frame in body.split("\n\n"):
        if not frame.strip():
            continue
        if frame.startswith(":"):
            out.append((":", frame))
            continue
        lines: dict[str, str] = dict(
            line.split(": ", 1) for line in frame.splitlines() if ": " in line
        )
        out.append((lines.get("event", ""), json.loads(lines.get("data", "null"))))
    return out


@pytest.fixture
def fake_client() -> MagicMock:
    client = MagicMock()
    client.capabilities.pricing = None
    client.asend_conversation = AsyncMock(return_value=TURN)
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


class TestNativeTurn:
    def test_chunks_then_done_with_the_buffered_body(
        self, client: TestClient, pooled: None
    ) -> None:
        response = client.post("/v1/conversations/turn", json=TURN_BODY)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = _events(response.text)
        assert events[0] == ("chunk", {"text": "hello there"})
        name, done = events[-1]
        assert name == "done"
        assert done["text"] == "hello there"
        assert done["finish_reason"] == "complete"
        assert done["usage"]["input_tokens"] == 10
        assert done["conversation_token"]
        # Reasoning only when asked for.
        assert done["thinking_text"] is None
        assert all(name != "thinking" for name, _ in events)

    def test_thinking_pieces_when_asked(self, client: TestClient, pooled: None) -> None:
        response = client.post(
            "/v1/conversations/turn", json={**TURN_BODY, "include_thinking": True}
        )
        events = _events(response.text)
        assert ("thinking", {"text": "greet"}) in events
        assert events[-1][1]["thinking_text"] == "greet"

    def test_a_failure_before_any_output_is_an_http_error(
        self, client: TestClient, pooled: None, fake_client: MagicMock
    ) -> None:
        # Raised while the route waits for the first event, so it is
        # answered as the buffered call's failure, not as a 200 stream.
        fake_client.asend_conversation = AsyncMock(side_effect=RuntimeError("boom"))
        response = client.post("/v1/conversations/turn", json=TURN_BODY)
        assert response.status_code >= 500
        assert not response.headers["content-type"].startswith("text/event-stream")

    def test_a_refused_tool_choice_before_any_output_is_a_400(
        self, client: TestClient, pooled: None, fake_client: MagicMock
    ) -> None:
        fake_client.asend_conversation = AsyncMock(
            side_effect=ValueError(
                f"claude-opus-5-5 {routes_v1._FORCED_TOOL_CHOICE} instead."
            )
        )
        response = client.post(
            "/v1/conversations/turn",
            json={
                **TURN_BODY,
                "tool_choice": "lookup",
                "tools": [
                    {
                        "name": "lookup",
                        "description": "d",
                        "input_schema": {"type": "object"},
                    }
                ],
            },
        )
        assert response.status_code == 400

    def test_a_failure_after_output_is_one_error_event(
        self, client: TestClient, pooled: None, fake_client: MagicMock
    ) -> None:
        async def _fails_midway(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            yield AIConversationStreamEvent(text="hello")
            raise RuntimeError("boom")

        fake_client.asend_conversation_streaming = _fails_midway
        events = _events(client.post("/v1/conversations/turn", json=TURN_BODY).text)
        assert events[0] == ("chunk", {"text": "hello"})
        assert events[-1][0] == "error"
        assert events[-1][1]["error"] == "stream_failed"
        # The type only, never the message, which can quote the prompt.
        assert "boom" not in events[-1][1]["detail"]

    def test_a_provider_failure_after_output_says_what_it_was(
        self, client: TestClient, pooled: None, fake_client: MagicMock
    ) -> None:
        """From library 4.16.0 every engine can fail after text, as Claude
        could: a stream cut short, a tool call stopped partway. The detail
        is the provider's message, as the buffered error body has it."""

        async def _cut_short(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            yield AIConversationStreamEvent(text="hello")
            raise AiProviderRequestError(
                "The stream ended before the turn finished.", status_code=None
            )

        fake_client.asend_conversation_streaming = _cut_short
        events = _events(client.post("/v1/conversations/turn", json=TURN_BODY).text)
        assert events[-1][0] == "error"
        assert events[-1][1]["error"] == "stream_failed"
        assert events[-1][1]["detail"] == "The stream ended before the turn finished."
        assert events[-1][1]["chunks_delivered"] == 1

    def test_output_guardrails_keep_it_buffered_and_checked(
        self, client: TestClient, pooled: None, fake_client: MagicMock
    ) -> None:
        fake_client.asend_conversation_streaming = MagicMock(
            side_effect=AssertionError("must not stream")
        )
        with patch.object(routes_v1, "output_checks_configured", return_value=True):
            response = client.post("/v1/conversations/turn", json=TURN_BODY)
        events = _events(response.text)
        assert [name for name, _ in events] == ["chunk", "done"]
        fake_client.asend_conversation.assert_awaited()

    def test_without_stream_the_response_is_json(
        self, client: TestClient, pooled: None
    ) -> None:
        response = client.post(
            "/v1/conversations/turn", json={**TURN_BODY, "stream": False}
        )
        assert response.json()["text"] == "hello there"


class TestOpenAICompatible:
    @pytest.fixture
    def sdk(self) -> openai.OpenAI:
        return openai.OpenAI(
            base_url="http://testserver/openai/v1",
            api_key=TEST_API_KEY,
            http_client=TestClient(create_app()),
            max_retries=0,
        )

    def test_a_tool_turn_streams_its_tool_calls_and_outcome(
        self, sdk: openai.OpenAI, pooled: None, fake_client: MagicMock
    ) -> None:
        fake_client.asend_conversation = AsyncMock(return_value=TOOL_TURN)
        chunks = list(
            sdk.chat.completions.create(
                model="claude",
                messages=[
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                    {"role": "user", "content": "look it up"},
                ],
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "parameters": {"type": "object"},
                        },
                    }
                ],
                stream=True,
                stream_options={"include_usage": True},
            )
        )
        calls = [
            call
            for chunk in chunks
            if chunk.choices
            for call in chunk.choices[0].delta.tool_calls or []
        ]
        assert calls[0].function.name == "lookup"
        assert json.loads(calls[0].function.arguments) == {"q": "x"}
        finishes = [c.choices[0].finish_reason for c in chunks if c.choices]
        assert finishes[-1] == "tool_calls"
        assert chunks[-1].usage.prompt_tokens == 10
        assert chunks[-1].model_extra["ai_api_unified"]["engine"]

    def test_reasoning_deltas_when_asked(
        self, sdk: openai.OpenAI, pooled: None
    ) -> None:
        chunks = list(
            sdk.chat.completions.create(
                model="claude",
                messages=[{"role": "user", "content": "hi"}],
                temperature=0.2,
                stream=True,
                extra_body={"include_reasoning": True},
            )
        )
        reasoning = [
            c.choices[0].delta.model_extra.get("reasoning_content")
            for c in chunks
            if c.choices and c.choices[0].delta.model_extra
        ]
        assert "greet" in reasoning

    def test_a_responses_stream_survives_a_keepalive(
        self, sdk: openai.OpenAI, pooled: None, fake_client: MagicMock
    ) -> None:
        async def _slow(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            await asyncio.sleep(0.05)
            yield AIConversationStreamEvent(text="hello there")
            yield AIConversationStreamEvent(turn=TURN)

        fake_client.asend_conversation_streaming = _slow
        with patch.object(openai_compat, "with_keepalive", _fast_keepalive):
            stream = sdk.responses.create(
                model="claude", input="hi", temperature=0.2, stream=True
            )
            kinds = [event.type for event in stream]
        assert kinds[-1] == "response.completed"


def _fast_keepalive(events: AsyncIterator[Any]) -> AsyncIterator[Any]:
    return turn_streaming.with_keepalive(events, heartbeat_seconds=0.01)


async def _fast_peek(events: AsyncIterator[Any]) -> AsyncIterator[Any]:
    return await turn_streaming.peek_first_event(events, seconds=0.001)


class TestKeepaliveAndDisconnect:
    def test_a_silent_stream_gets_keepalives(
        self, client: TestClient, pooled: None, fake_client: MagicMock
    ) -> None:
        async def _slow(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            # Silent for 50 heartbeats, so a slow CI runner that takes a
            # while to start the stream still sees a keepalive first.
            await asyncio.sleep(0.5)
            yield AIConversationStreamEvent(turn=TURN)

        fake_client.asend_conversation_streaming = _slow
        with (
            patch.object(routes_v1, "with_keepalive", _fast_keepalive),
            patch.object(routes_v1, "peek_first_event", _fast_peek),
        ):
            events = _events(client.post("/v1/conversations/turn", json=TURN_BODY).text)
        assert events[0] == (":", ": keepalive")
        assert events[-1][0] == "done"

    def test_stopping_early_closes_the_provider_stream(self) -> None:
        closed: list[str] = []

        async def _provider() -> AsyncIterator[str]:
            try:
                yield "first"
                await asyncio.sleep(30)  # a stalled provider
                yield "never"
            finally:
                closed.append("closed")

        async def _consume() -> None:
            stream = turn_streaming.with_keepalive(_provider(), heartbeat_seconds=0.01)
            async for item in stream:
                if item == "first":
                    break
            await stream.aclose()

        asyncio.run(asyncio.wait_for(_consume(), 5))
        assert closed == ["closed"]

    def test_a_cancelled_consumer_cancels_the_pending_read(self) -> None:
        closed: list[str] = []

        async def _provider() -> AsyncIterator[str]:
            try:
                await asyncio.sleep(30)
                yield "never"
            finally:
                closed.append("closed")

        async def _consume() -> None:
            # As Starlette does when the client disconnects: the task reading
            # the stream is cancelled while the provider has sent nothing.
            stream = turn_streaming.with_keepalive(_provider(), heartbeat_seconds=0.01)

            async def _read_all() -> None:
                async for _ in stream:
                    pass

            task = asyncio.ensure_future(_read_all())
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(asyncio.wait_for(_consume(), 5))
        assert closed == ["closed"]


class TestClosedEarly:
    """A stream closed before its final event is logged: from library 4.16.0
    OpenAI and Bedrock stream as they write but report tokens only at the
    end, so the cost events of such a turn show nothing."""

    @staticmethod
    async def _first_then_close(stream: AsyncIterator[str]) -> list[str]:
        frames: list[str] = []
        async for frame in stream:
            frames.append(frame)
            if "hello" in frame:
                break
        await stream.aclose()  # as Starlette does when the client goes away
        return frames

    @staticmethod
    async def _events() -> AsyncIterator[Any]:
        yield AIConversationStreamEvent(text="hello")
        await asyncio.sleep(30)
        yield AIConversationStreamEvent(text="never")

    def test_a_turn_closed_after_text_is_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        stream: AsyncIterator[str] = routes_v1._streamed_turn(
            MagicMock(),
            None,
            "openai",
            "gpt-test",
            MagicMock(include_thinking=False),
            self._events(),
            "caller",
        )
        with caplog.at_level("WARNING", logger="ai_api_unified_http.turn_streaming"):
            asyncio.run(asyncio.wait_for(self._first_then_close(stream), 5))
        lines: list[str] = [
            r.getMessage()
            for r in caplog.records
            if "before its final event" in r.getMessage()
        ]
        assert len(lines) == 1
        assert "engine=openai" in lines[0] and "chunks=1" in lines[0]

    def test_an_openai_compatible_turn_closed_after_text_is_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        stream: AsyncIterator[str] = openai_compat._turn_stream(
            self._events(),
            client=MagicMock(),
            scope=None,
            engine="bedrock",
            model="nova",
            model_id="bedrock:nova",
            include_usage=False,
            include_reasoning=False,
        )
        with caplog.at_level("WARNING", logger="ai_api_unified_http.turn_streaming"):
            asyncio.run(asyncio.wait_for(self._first_then_close(stream), 5))
        assert any(
            "before its final event" in r.getMessage()
            and "engine=bedrock" in r.getMessage()
            for r in caplog.records
        )

    def test_a_turn_that_fails_is_not_logged_as_closed(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def _fails() -> AsyncIterator[Any]:
            yield AIConversationStreamEvent(text="hello")
            raise RuntimeError("boom")

        async def _read_all(stream: AsyncIterator[str]) -> list[str]:
            return [frame async for frame in stream]

        stream: AsyncIterator[str] = routes_v1._streamed_turn(
            MagicMock(),
            None,
            "openai",
            "gpt-test",
            MagicMock(include_thinking=False),
            _fails(),
            "caller",
        )
        with caplog.at_level("WARNING", logger="ai_api_unified_http.turn_streaming"):
            frames: list[str] = asyncio.run(asyncio.wait_for(_read_all(stream), 5))
        assert "stream_failed" in frames[-1]
        assert not any(
            "before its final event" in r.getMessage() for r in caplog.records
        )


class TestOutputChecks:
    def test_reads_the_library_settings(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from ai_api_unified.middleware.middleware_config import GuardrailsSettingsModel

        on = GuardrailsSettingsModel()  # harmful_content reads output by default
        off = GuardrailsSettingsModel(
            harmful_content={"enabled": False},
            # A configured check reads both sides unless told otherwise.
            prompt_injection={"enabled": True, "direction": "input_only"},
        )
        monkeypatch.setattr(turn_streaming, "get_guardrails_settings", lambda: on)
        assert turn_streaming.output_checks_configured()
        monkeypatch.setattr(turn_streaming, "get_guardrails_settings", lambda: off)
        assert not turn_streaming.output_checks_configured()
        monkeypatch.setattr(turn_streaming, "get_guardrails_settings", lambda: None)
        assert not turn_streaming.output_checks_configured()
