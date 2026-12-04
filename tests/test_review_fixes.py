# tests/test_review_fixes.py

"""
Fixes from the 2026-12-04 adversarial review: a guardrail-checked
deployment never takes the unchecked prompt stream; a chunked body is held
to the general limit before authentication; and the media routes' larger
limit is for images and PDFs, not text.
"""

import base64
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
