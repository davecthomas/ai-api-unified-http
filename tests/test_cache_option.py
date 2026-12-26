# tests/test_cache_option.py

"""
The per-call response cache option.

The library reads the option from the context a call is made in. These
tests read it there, inside the call each route makes, so they hold for the
library's own lookup. That the option then changes what the cache does is
the library's, and tests/test_classify.py checks it end to end on a route
whose call runs the library's own cache code.
"""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from ai_api_unified import (
    AIFinishReason,
    AIPromptResult,
    AIStructuredOutputResult,
    AITokenUsage,
    AITurnResult,
)
from ai_api_unified.middleware.request_cost import request_cost_scope
from ai_api_unified.middleware.response_cache import CACHE_MODE_OVERRIDE
from fastapi.testclient import TestClient

USAGE = AITokenUsage(input_tokens=10, output_tokens=5, total_tokens=15)


@pytest.fixture
def seen() -> list[str | None]:
    return []


@pytest.fixture
def completer(seen: list[str | None]) -> Any:
    """A pooled completions client that notes the option each call saw."""

    def noting(result: Any) -> AsyncMock:
        async def call(*args: Any, **kwargs: Any) -> Any:
            seen.append(CACHE_MODE_OVERRIDE.get())
            return result

        return AsyncMock(side_effect=call)

    fake = MagicMock()
    fake.capabilities.pricing = None
    # A prompt result must carry its request's record; this is the library's
    # own, from a request that made no call.
    with request_cost_scope("asend_prompt") as scope:
        pass
    fake.asend_prompt_with_result = noting(
        AIPromptResult(text="four", usage=USAGE, cost=scope.report)
    )
    fake.asend_structured_output = noting(
        AIStructuredOutputResult(
            data={"n": 4}, finish_reason=AIFinishReason.COMPLETE, usage=USAGE
        )
    )
    fake.asend_conversation = noting(
        AITurnResult(
            text="four",
            finish_reason=AIFinishReason.COMPLETE,
            raw_content=[{"type": "text", "text": "four"}],
            usage=USAGE,
        )
    )
    fake.extend_messages_with_turn.side_effect = lambda messages, turn: [
        *messages,
        {"role": "assistant", "content": turn.raw_content},
    ]
    with patch(
        "ai_api_unified_http.routes_v1.get_completions_client", return_value=fake
    ):
        yield fake


REQUESTS: list[tuple[str, dict[str, Any]]] = [
    ("/v1/completions", {"engine": "claude", "prompt": "2+2"}),
    (
        "/v1/structured",
        {
            "engine": "claude",
            "prompt": "2+2",
            "response_schema": {
                "type": "object",
                "properties": {"n": {"type": "integer"}},
            },
        },
    ),
    (
        "/v1/conversations/turn",
        {
            "engine": "claude",
            "system_prompt": "s",
            "messages": [{"role": "user", "content": "2+2"}],
        },
    ),
]


@pytest.mark.parametrize(("path", "body"), REQUESTS)
@pytest.mark.parametrize("mode", ["on", "off", "bypass"])
def test_the_call_runs_with_the_requests_option(
    client: TestClient,
    completer: Any,
    seen: list[str | None],
    path: str,
    body: dict[str, Any],
    mode: str,
) -> None:
    response = client.post(path, json={**body, "cache": mode})
    assert response.status_code == 200, response.text
    assert seen == [mode]


@pytest.mark.parametrize(("path", "body"), REQUESTS)
def test_a_request_that_sets_none_leaves_the_deployments(
    client: TestClient,
    completer: Any,
    seen: list[str | None],
    path: str,
    body: dict[str, Any],
) -> None:
    assert client.post(path, json=body).status_code == 200
    assert seen == [None]


def test_embeddings_take_it_too(client: TestClient, seen: list[str | None]) -> None:
    async def embed(inputs: list[str], input_type: str | None = None) -> Any:
        seen.append(CACHE_MODE_OVERRIDE.get())
        return [{"embedding": [0.1, 0.2]} for _ in inputs]

    fake = MagicMock()
    fake.agenerate_embeddings_batch = AsyncMock(side_effect=embed)
    with patch(
        "ai_api_unified_http.routes_v1.get_embeddings_client", return_value=fake
    ):
        response = client.post(
            "/v1/embeddings",
            json={"engine": "openai", "inputs": ["one"], "cache": "off"},
        )
    assert response.status_code == 200, response.text
    assert seen == ["off"]


def test_one_requests_option_does_not_reach_the_next(
    client: TestClient, completer: Any, seen: list[str | None]
) -> None:
    body: dict[str, Any] = {"engine": "claude", "prompt": "2+2"}
    client.post("/v1/completions", json={**body, "cache": "off"})
    client.post("/v1/completions", json=body)
    assert seen == ["off", None]


def test_an_unknown_option_is_refused(client: TestClient, completer: Any) -> None:
    response = client.post(
        "/v1/completions", json={"engine": "claude", "prompt": "x", "cache": "maybe"}
    )
    assert response.status_code == 422
