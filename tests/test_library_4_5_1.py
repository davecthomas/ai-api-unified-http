"""Library 4.5.1: a long Claude answer is streamed, not refused.

The Anthropic SDK refuses a request without streaming whose output budget
could take longer than ten minutes ("Streaming is required..."). Before
4.5.1 a conversation turn with a large `max_response_tokens` failed with it.
The library now streams such a request and returns the final message, so the
gateway answers as it does for a short one. A real Claude engine runs here,
with the SDK mocked: nothing reaches Anthropic.
"""

from collections.abc import Iterator
from typing import Any, Self
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

TURN: str = "/v1/conversations/turn"


def _block(**fields: Any) -> Any:
    block = MagicMock(spec=list(fields))
    for name, value in fields.items():
        setattr(block, name, value)
    return block


RESPONSE: Any = MagicMock(
    content=[_block(type="text", text="A long answer.")],
    stop_reason="end_turn",
    usage=MagicMock(
        input_tokens=20,
        output_tokens=7,
        cache_read_input_tokens=None,
        cache_creation_input_tokens=None,
    ),
)


class _Stream:
    """What `async with client.messages.stream(...)` yields."""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> bool:
        return False

    async def get_final_message(self) -> Any:
        return RESPONSE


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch) -> Iterator[MagicMock]:
    """A real Claude engine on a mocked Anthropic SDK, served for every turn."""
    # No configured-model probe: it would call Anthropic.
    monkeypatch.setenv("AI_MODEL_CHECK", "off")
    from ai_api_unified import AIFactory

    engine: Any = AIFactory.get_ai_completions_client(
        completions_engine="claude",
        model_name="claude-sonnet-5-5",
        api_keys={"anthropic": "sk-test"},
        credential_id="t",
    )
    mocked = MagicMock()
    mocked.messages.create = AsyncMock(return_value=RESPONSE)
    mocked.messages.stream = MagicMock(return_value=_Stream())
    mocked.with_options.return_value = mocked
    engine._async_client = mocked
    with patch(
        "ai_api_unified_http.routes_v1.get_completions_client", return_value=engine
    ):
        yield mocked


def _turn(client: TestClient, max_response_tokens: int) -> Any:
    return client.post(
        TURN,
        json={
            "engine": "claude",
            "model": "claude-sonnet-5-5",
            "system_prompt": "You are thorough.",
            "messages": [{"role": "user", "content": "Tell me everything."}],
            "max_response_tokens": max_response_tokens,
        },
    )


def test_a_large_output_budget_streams_and_answers(
    client: TestClient, sdk: MagicMock
) -> None:
    response = _turn(client, 32_000)
    assert response.status_code == 200, response.text
    assert response.json()["text"] == "A long answer."
    sdk.messages.stream.assert_called_once()
    assert sdk.messages.stream.call_args.kwargs["max_tokens"] == 32_000
    sdk.messages.create.assert_not_called()


def test_a_small_output_budget_needs_no_stream(
    client: TestClient, sdk: MagicMock
) -> None:
    response = _turn(client, 1_000)
    assert response.status_code == 200, response.text
    sdk.messages.create.assert_awaited_once()
    sdk.messages.stream.assert_not_called()
