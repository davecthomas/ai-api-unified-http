"""What a stream's error event says once text has gone out.

From library 4.16.0 every engine streams turns as the model writes them, so
a provider failure can follow text on any of them. Its message goes to the
caller as a buffered error body would carry it, except where that body never
carries the message either.
"""

from __future__ import annotations

import pytest
from ai_api_unified import (
    AiFallbackReason,
    AiGuardrailBlockedError,
    AiProviderRequestError,
)

from ai_api_unified_http.streaming import stream_error_detail


def test_a_provider_failure_says_what_it_was() -> None:
    error: AiProviderRequestError = AiProviderRequestError(
        "The stream ended before the turn finished.", status_code=None
    )
    assert stream_error_detail(error, "The turn") == str(error)


@pytest.mark.parametrize(
    "error",
    [
        AiProviderRequestError(
            "Incorrect API key provided: sk-ab***wxyz", status_code=401
        ),
        AiProviderRequestError("key sk-ab***wxyz is not allowed", status_code=403),
        AiProviderRequestError(
            "sk-ab***wxyz has no credit",
            status_code=429,
            fallback_reason=AiFallbackReason.QUOTA_EXHAUSTED,
        ),
    ],
    ids=["refused key", "forbidden key", "no quota"],
)
def test_a_refused_key_never_reaches_the_caller(error: AiProviderRequestError) -> None:
    """Its message can quote part of the key, the deployment's or a profile's."""
    detail: str = stream_error_detail(error, "The turn")
    assert "sk-" not in detail
    assert detail.startswith("The provider")


def test_a_guardrail_block_is_described_from_its_fields() -> None:
    blocked: AiGuardrailBlockedError = AiGuardrailBlockedError(
        "blocked: the text said my secret plan",
        check="pii",
        direction="output",
        backend="local",
    )
    detail: str = stream_error_detail(blocked, "The stream")
    assert "secret plan" not in detail
    assert "pii" in detail


def test_the_services_own_failure_names_only_its_type() -> None:
    detail: str = stream_error_detail(RuntimeError("the prompt said boom"), "The turn")
    assert detail == "The turn failed: RuntimeError."
