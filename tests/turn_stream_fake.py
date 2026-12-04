# tests/turn_stream_fake.py

"""
A fake client's asend_conversation_streaming, built from its
asend_conversation: the turn's text as one piece, then the turn, as the
library streams an engine without a native stream. It reads
asend_conversation when called, so a test that replaces it still applies,
and assertions on asend_conversation's arguments still hold.
"""

from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import MagicMock

from ai_api_unified import AIConversationStreamEvent


def wire_turn_stream(client: MagicMock) -> MagicMock:
    """Give a fake client a conversation stream; returns the client."""

    async def _stream(
        system_prompt: str, messages: list[dict[str, Any]], **kwargs: Any
    ) -> AsyncIterator[AIConversationStreamEvent]:
        turn: Any = await client.asend_conversation(system_prompt, messages, **kwargs)
        thinking: Any = getattr(turn, "thinking_text", None)
        if isinstance(thinking, str) and thinking:
            yield AIConversationStreamEvent(thinking=thinking)
        if turn.text:
            yield AIConversationStreamEvent(text=turn.text)
        yield AIConversationStreamEvent(turn=turn)

    client.asend_conversation_streaming = _stream
    return client
