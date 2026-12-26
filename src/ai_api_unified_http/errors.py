# src/ai_api_unified_http/errors.py

"""
Library exception to HTTP status mapping.

The service adds no retry layer of its own — retries stay owned by the library
and the provider SDKs, so a failure arriving here is already final. The job of
this module is to classify it for the caller.

The governing distinction is whose fault the failure is. A caller who sent a
retired model or an unsupported capability gets a 4xx and can fix the request.
A provider that rate-limited or rejected *our* credentials produces a 5xx,
because the caller can do nothing about either: provider keys live only in the
service environment, so a provider auth failure is a service misconfiguration
wearing a provider's status code.

`AiProviderRequestError` carries the provider's own `status_code`, so the
classification reads it directly instead of matching on message text.
"""

import json
import logging
import os
import re
import uuid
from collections.abc import Awaitable, Callable
from typing import Any, Final, cast

import ai_api_unified
from ai_api_unified import (
    AiBuiltinToolDeniedError,
    AiFallbackReason,
    AiGuardrailBlockedError,
    AiModelDeniedError,
    AiProviderCapabilityUnsupportedError,
    AiProviderConfigurationValueError,
    AiProviderRefusalError,
    AiProviderRequestError,
    AiProviderTurnPausedError,
    StructuredResponseTokenLimitError,
)
from ai_api_unified.ai_provider_exceptions import (
    AiProviderConfigurationError,
    AiProviderDependencyUnavailableError,
    AiProviderError,
)
from fastapi import Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import HTTPConnection
from starlette.responses import Response

from .profiles import (
    InvalidProfileError,
    ProfileCredentialError,
    ProfileNotFoundError,
    ProfileScope,
    ProfileVersionGoneError,
)
from .request_record import current_request_id, failed_request_fields
from .request_tags import InvalidTagsError
from .run_grants import (
    RunGrantConflictError,
    RunGrantSpendLimitError,
    RunGrantStoreUnavailableError,
)
from .schemas import ErrorResponse
from .secret_store import (
    CredentialUnavailableError,
    InvalidCredentialRefError,
    SecretStoreNotConfiguredError,
    SecretStoreUnavailableError,
)

logger: Final[logging.Logger] = logging.getLogger(__name__)

# Provider SDKs report missing credentials as a plain ValueError naming the
# variable, e.g. "ANTHROPIC_API_KEY environment variable must be set." The name
# is the actionable part, so it is lifted out and put in the response.
_ENV_VAR_PATTERN: Final[re.Pattern[str]] = re.compile(r"\b([A-Z][A-Z0-9_]{4,})\b")


class ModelRetiredError(ValueError):
    """A model the caller named that its provider has withdrawn.

    From library 4.16.1 a retired model is refused when its client is built,
    and the library's message names the replacement. The caller chose it, so
    it is theirs to change: a 400, where a retired model the deployment's own
    config names stays the deployment's 503.
    """

    def __init__(self, message: str, *, engine: str | None) -> None:
        super().__init__(message)
        self.engine: str | None = engine


class ProviderNotConfiguredError(RuntimeError):
    """Raised when a provider client cannot be built from the environment.

    Distinct from `AiProviderConfigurationError`, which the library raises for
    a bad request (a retired model). This one means the deployment is missing
    configuration, so it is a 503 rather than a 4xx: the caller did nothing
    wrong and retrying the same request will not help until an operator acts.
    """

    def __init__(self, message: str, *, engine: str, missing_variable: str | None):
        super().__init__(message)
        self.engine: str = engine
        self.missing_variable: str | None = missing_variable


def missing_variable_from(error: Exception) -> str | None:
    """Extract the environment variable name a provider error complains about."""
    match = _ENV_VAR_PATTERN.search(str(error))
    return match.group(1) if match else None


# Provider statuses the service re-raises as themselves rather than remapping.
_RATE_LIMITED: Final[int] = 429
# Provider auth failures. The caller never holds provider credentials, so these
# describe a service misconfiguration and must not read as the caller's error.
_PROVIDER_AUTH_STATUSES: Final[frozenset[int]] = frozenset({401, 403})
_BAD_GATEWAY: Final[int] = 502
_GATEWAY_TIMEOUT: Final[int] = 504


def _classify_provider_status(provider_status: int | None) -> tuple[int, str]:
    """Map a provider's HTTP status onto this service's status and error code.

    Args:
        provider_status: Status the provider reported, or None when the call
            failed before it had one.

    Returns:
        tuple[int, str]: HTTP status to return, and the machine-readable
            error code for the response body.
    """
    if provider_status is None:
        # No status means the call failed before one existed: a connection
        # error or a client-side timeout. Both are upstream faults.
        return _BAD_GATEWAY, "provider_unavailable"
    if provider_status == _RATE_LIMITED:
        return _RATE_LIMITED, "provider_rate_limited"
    if provider_status in _PROVIDER_AUTH_STATUSES:
        return _BAD_GATEWAY, "provider_auth_failed"
    if provider_status >= 500:
        return _BAD_GATEWAY, "provider_error"
    # Remaining 4xx: the provider rejected the request we built from caller
    # input, so the caller can act on it (unknown model, oversized prompt).
    return 400, "provider_rejected_request"


def _status_for_request_error(error: AiProviderRequestError) -> tuple[int, str]:
    """Classify a library provider failure, which carries the provider's status.

    A call that ran out of time has no status, like a refused connection, but
    from library 2.34.0 it says so in `fallback_reason`. It is answered with
    504 so a caller can tell "the provider is slow" from "the provider is
    down" and decide for itself whether a longer deadline would help.
    """
    if error.status_code is None and error.fallback_reason is AiFallbackReason.TIMEOUT:
        return _GATEWAY_TIMEOUT, "provider_timeout"
    return _classify_provider_status(error.status_code)


def provider_status_of(error: Exception) -> int | None:
    """Return the HTTP status a raw provider SDK exception carries, if any.

    The library wraps provider failures into its own hierarchy on the paths it
    was designed around, and does not on all of them — a bad batch id surfaces
    as `anthropic.BadRequestError`, which no handler here matches, so it would
    reach the caller as a 500 for what is plainly their own 400.

    Detection is by shape rather than by type, because the provider SDKs are
    optional extras: importing them to catch them would make this module fail
    on a deployment that installed only some of them. Every SDK in use raises
    HTTP failures as an exception carrying both a status and the response it
    came from, and that pair is specific enough not to match an ordinary bug.

    Args:
        error: The exception that escaped.

    Returns:
        int | None: The provider's HTTP status, or None when this is not a
            provider HTTP failure and should stay a 500.
    """
    status: object = getattr(error, "status_code", None)
    if not isinstance(status, int) or not hasattr(error, "response"):
        return None
    return status


def _error_response(
    status_code: int,
    error_code: str,
    detail: str,
    engine: str | None = None,
    provider_status: int | None = None,
    fallback_reason: str | None = None,
    account_wide: bool | None = None,
    guardrail_check: str | None = None,
    guardrail_direction: str | None = None,
    guardrail_source: str | None = None,
    guardrail_tool_call_ids: list[str] | None = None,
    profile_id: str | None = None,
    credential_ref: str | None = None,
    tag: str | None = None,
    builtin_tool: str | None = None,
    denial_reason: str | None = None,
    failure: BaseException | None = None,
) -> JSONResponse:
    """Build the uniform error body shared by every failure path.

    `failure` is the exception being answered. What the request cost before
    it is read from the request's records, and from the exception where the
    records did not reach them (a WebSocket frame).

    Every detail passes through `scrub_secrets`: a provider message can
    quote the service's key, and this is the one place every HTTP and
    WebSocket error body is built.
    """
    body = ErrorResponse(
        error=error_code,
        detail=scrub_secrets(detail),
        engine=engine,
        tag=tag,
        provider_status=provider_status,
        profile_id=profile_id,
        credential_ref=credential_ref,
        fallback_reason=fallback_reason,
        account_wide=account_wide,
        guardrail_check=guardrail_check,
        guardrail_direction=guardrail_direction,
        guardrail_source=guardrail_source,
        guardrail_tool_call_ids=list(guardrail_tool_call_ids or []),
        builtin_tool=builtin_tool,
        denial_reason=denial_reason,
        **failed_request_fields(failure),
    )
    return JSONResponse(status_code=status_code, content=body.model_dump())


def guardrail_block_detail(exc: AiGuardrailBlockedError) -> str:
    """Describe a guardrail block without the text the check read.

    The library's record names the check and never the content, and this
    detail is built from those fields alone rather than the exception's
    message, so nothing a caller sent or a model answered can leak into an
    error body or a log line through it.
    """
    tuple_ids: tuple[str, ...] = tuple(getattr(exc, "tool_call_ids", ()) or ())
    str_what: str = (
        f"the results of tool calls {', '.join(tuple_ids)}"
        if getattr(exc, "source", None) == "tool_result" and tuple_ids
        else f"the {exc.direction}"
    )
    detail: str = (
        f"guardrail {exc.check!r} blocked {str_what} (decided by {exc.backend}"
    )
    if exc.score is not None:
        detail += f", score {exc.score:.2f}"
    if exc.categories:
        detail += f", categories {', '.join(exc.categories)}"
    return detail + ")"


async def handle_guardrail_blocked(request: Request, exc: Exception) -> JSONResponse:
    """Map a guardrail block onto 422 naming the check and the direction.

    A block is a policy decision about this request or its answer, not a
    provider failure: no fallback moves it to another model, and retrying it
    unchanged will block again. 422 says the request was understood and
    refused; the body says which check and which side, so a caller can tell
    an input policy hit (their text) from an output one (the model's).
    """
    assert isinstance(exc, AiGuardrailBlockedError)
    logger.info(
        "guardrail blocked a call: check=%s direction=%s backend=%s source=%s",
        exc.check,
        exc.direction,
        exc.backend,
        exc.source,
    )
    return _error_response(
        status_code=422,
        error_code="guardrail_blocked",
        detail=guardrail_block_detail(exc),
        guardrail_check=exc.check,
        guardrail_direction=exc.direction,
        guardrail_source=exc.source,
        guardrail_tool_call_ids=list(exc.tool_call_ids),
        failure=exc,
    )


# Reasons that say the provider refused the key itself, or the account behind
# it. Under a model profile that key is the caller's own.
_CREDENTIAL_REASONS: Final[dict[AiFallbackReason, str]] = {
    AiFallbackReason.AUTH_REJECTED: "credential_rejected",
    AiFallbackReason.QUOTA_EXHAUSTED: "credential_quota_exhausted",
}
_FAILED_DEPENDENCY: Final[int] = 424


# The service's words for a refused key and an exhausted account, keyed by
# the library's AiFallbackReason value.
_CREDENTIAL_SENTENCES: Final[dict[str, str]] = {
    AiFallbackReason.AUTH_REJECTED.value: "The provider refused the credentials.",
    AiFallbackReason.QUOTA_EXHAUSTED.value: (
        "The provider reported no quota or credit left on the account."
    ),
}


def credential_failure_detail(exc: AiProviderRequestError) -> str | None:
    """The detail for a refused key or an exhausted account, else None.

    The provider's own message can quote part of the key (OpenAI's 401
    does), so a response describes these failures in the service's words;
    its error code and fallback_reason still say which it was.
    """
    if exc.fallback_reason is AiFallbackReason.QUOTA_EXHAUSTED:
        return _CREDENTIAL_SENTENCES[AiFallbackReason.QUOTA_EXHAUSTED.value]
    if (
        exc.fallback_reason is AiFallbackReason.AUTH_REJECTED
        or exc.status_code in _PROVIDER_AUTH_STATUSES
    ):
        return _CREDENTIAL_SENTENCES[AiFallbackReason.AUTH_REJECTED.value]
    return None


# Text shaped like a provider key or token, wherever it came from. OpenAI's
# 401 quotes the key with its middle starred out, so `*` counts as key text.
_SECRET_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\bsk-[A-Za-z0-9_*\-]{8,}"),  # OpenAI, Anthropic
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"),  # Google API keys
    re.compile(r"\bya29\.[0-9A-Za-z_.\-]+"),  # Google OAuth access tokens
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),  # AWS access key ids
    re.compile(r"\bxai-[A-Za-z0-9]{20,}"),  # xAI
    re.compile(r"(?i)(?<=bearer )[A-Za-z0-9._~+/\-]{8,}=*"),
)
# Environment variables holding provider keys, by name. Their values are
# masked exactly, which catches a key whose shape no pattern above knows.
# Settings whose values are keys or secrets: every provider's `*_API_KEY`,
# Azure's `*_KEY`, AWS's pair and session token, and the service's own
# `HTTP_API_KEYS`, `HTTP_ADMIN_KEYS` and `HTTP_USER_TOKEN_SECRETS`.
_SECRET_NAME_SUFFIXES: Final[tuple[str, ...]] = (
    "_KEY",
    "_KEYS",
    "_KEY_ID",
    "_SECRET",
    "_SECRETS",
    "_TOKEN",
)
_MIN_SECRET_LENGTH: Final[int] = 8
REDACTED: Final[str] = "[redacted]"


def _secret_parts(value: str) -> list[str]:
    """The secrets in one setting's value.

    A list setting holds several, comma-separated, and an entry of
    `HTTP_API_KEYS` or `HTTP_ADMIN_KEYS` may carry a `label:` in front of its
    key. The label is not secret, so only the key is masked.
    """
    parts: list[str] = []
    for entry in value.split(","):
        cleaned: str = entry.strip()
        _, colon, after = cleaned.partition(":")
        key: str = after.strip() if colon else cleaned
        if len(key) >= _MIN_SECRET_LENGTH:
            parts.append(key)
        if len(cleaned) >= _MIN_SECRET_LENGTH:
            parts.append(cleaned)
    return parts


def _configured_secrets() -> list[str]:
    """The keys and secrets this process holds, longest first."""
    values: set[str] = {
        part
        for name, value in os.environ.items()
        if name.endswith(_SECRET_NAME_SUFFIXES)
        for part in _secret_parts(value)
    }
    return sorted(values, key=len, reverse=True)


def scrub_secrets(text: str) -> str:
    """Mask provider keys and key-shaped text in a message bound for a caller.

    Provider messages can quote the key a call used, and that key is the
    service's, shared by every caller. Masked are the provider keys in this
    process's environment, by value, and any text shaped like a key or a
    bearer token.

    Args:
        text: A message about to leave the process.

    Returns:
        str: The message with each secret replaced by "[redacted]".
    """
    if not text:
        return text
    for secret in _configured_secrets():
        text = text.replace(secret, REDACTED)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return text


def public_error_text(error: BaseException) -> str:
    """The message a caller may see for a failure: never a key.

    A refused key or an exhausted account anywhere in the error's chain is
    described in the service's words, as completions errors are; any other
    message has its secrets masked.

    Args:
        error: The failure.
    """
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, AiProviderRequestError):
            detail: str | None = credential_failure_detail(current)
            if detail is not None:
                return detail
        current = current.__cause__ or current.__context__
    return scrub_secrets(str(error))


def public_attempt_message(
    message: str, fallback_reason: str | None, status_code: int | None = None
) -> str:
    """One failed attempt's message, as a caller may see it.

    A refused key or an exhausted account gets the fixed sentence. A 401 or
    403 counts as a refused key even when the library set no reason, as it
    does for a completion. Any other message is scrubbed.

    Args:
        message: The library's message for the attempt.
        fallback_reason: The library's AiFallbackReason value for it, if any.
        status_code: The provider's HTTP status for it, if any.
    """
    reason: str = fallback_reason or ""
    if not reason and status_code in _PROVIDER_AUTH_STATUSES:
        reason = AiFallbackReason.AUTH_REJECTED.value
    sentence: str | None = _CREDENTIAL_SENTENCES.get(reason)
    return sentence if sentence is not None else scrub_secrets(message)


def _profile_credential_failure(
    request: Request, exc: AiProviderRequestError
) -> JSONResponse | None:
    """Answer a provider's refusal of a profile's own key with 424.

    With the service's own keys, a provider that rejects the key or reports
    an exhausted account is the deployment's problem and answers 502. Under a
    model profile the key is the caller's, so the same failure is theirs to
    fix, and the response names the `credential_ref`. The detail is written
    here and never taken from the provider's message, which can quote part
    of a key.

    Returns:
        JSONResponse | None: The 424, or None when the call ran on the
            service's own keys or failed for another reason.
    """
    scope: ProfileScope | None = getattr(request.state, "profile_scope", None)
    if scope is None:
        return None
    reason: AiFallbackReason | None = exc.fallback_reason
    error_code: str | None = _CREDENTIAL_REASONS.get(reason) if reason else None
    if error_code is None and exc.status_code in _PROVIDER_AUTH_STATUSES:
        error_code = "credential_rejected"
    if error_code is None:
        return None
    credential_ref: str | None = scope.credential_ref_for(exc.provider_engine)
    what: str = (
        "is out of quota or credit"
        if error_code == "credential_quota_exhausted"
        else "was rejected by the provider"
    )
    logger.warning(
        "profile credential failure: profile=%s credential_ref=%s engine=%s "
        "provider_status=%s -> %s",
        scope.profile_id,
        credential_ref,
        exc.provider_engine,
        exc.status_code,
        error_code,
    )
    return _error_response(
        status_code=_FAILED_DEPENDENCY,
        error_code=error_code,
        detail=(
            f"The provider key named by credential_ref {credential_ref!r} in "
            f"model profile {scope.profile_id!r} {what}."
        ),
        engine=exc.provider_engine,
        provider_status=exc.status_code,
        fallback_reason=reason.value if reason else None,
        account_wide=exc.account_wide if reason else None,
        profile_id=scope.profile_id,
        credential_ref=credential_ref,
        failure=exc,
    )


async def handle_profile_credential_error(
    request: Request, exc: Exception
) -> JSONResponse:
    """Map a profile's unusable key or engine onto 424."""
    assert isinstance(exc, ProfileCredentialError)
    logger.warning(
        "profile %s cannot serve a call: %s (credential_ref=%s engine=%s)",
        exc.profile_id,
        exc.code,
        exc.credential_ref,
        exc.engine,
    )
    return _error_response(
        status_code=_FAILED_DEPENDENCY,
        error_code=exc.code,
        detail=str(exc),
        engine=exc.engine,
        provider_status=exc.provider_status,
        profile_id=exc.profile_id,
        credential_ref=exc.credential_ref,
        failure=exc,
    )


async def handle_credential_unavailable(
    request: Request, exc: Exception
) -> JSONResponse:
    """Map a key the secret store does not hold, or will not release, onto 424.

    The call fails. The service's own key is never used in its place.
    """
    assert isinstance(exc, CredentialUnavailableError)
    scope_profile: str | None = getattr(request.state, "model_profile_id", None)
    logger.warning(
        "credential unavailable: credential_ref=%s reason=%s",
        exc.credential_ref,
        exc.reason,
    )
    return _error_response(
        status_code=_FAILED_DEPENDENCY,
        error_code="credential_unavailable",
        detail=str(exc),
        profile_id=scope_profile,
        credential_ref=exc.credential_ref,
        failure=exc,
    )


async def handle_profile_not_found(request: Request, exc: Exception) -> JSONResponse:
    """Map an unknown profile onto 404."""
    assert isinstance(exc, ProfileNotFoundError)
    return _error_response(
        status_code=404,
        error_code="model_profile_not_found",
        detail=str(exc),
        profile_id=exc.profile_id,
        failure=exc,
    )


async def handle_profile_version_gone(request: Request, exc: Exception) -> JSONResponse:
    """Map a grant whose profile version is no longer stored onto 409."""
    assert isinstance(exc, ProfileVersionGoneError)
    return _error_response(
        status_code=409,
        error_code="model_profile_unavailable",
        detail=str(exc),
        profile_id=exc.profile_id,
        failure=exc,
    )


async def handle_invalid_profile(request: Request, exc: Exception) -> JSONResponse:
    """Map a document or reference the service will not accept onto 400."""
    return _error_response(
        status_code=400,
        error_code="invalid_model_profile",
        detail=str(exc),
        failure=exc,
    )


async def handle_secret_store_not_configured(
    request: Request, exc: Exception
) -> JSONResponse:
    """Map a deployment with no secret backend onto 503."""
    return _error_response(
        status_code=503,
        error_code="secret_store_not_configured",
        detail=str(exc),
        failure=exc,
    )


async def handle_secret_store_unavailable(
    request: Request, exc: Exception
) -> JSONResponse:
    """Map an unreachable secret backend onto 503. The backend logged the cause."""
    return _error_response(
        status_code=503,
        error_code="secret_store_unavailable",
        detail=str(exc),
        failure=exc,
    )


async def handle_provider_request_error(
    request: Request, exc: Exception
) -> JSONResponse:
    """Map a provider HTTP failure onto a service response.

    Args:
        request: The failed request. Unused; required by the FastAPI handler
            signature.
        exc: The AiProviderRequestError raised by the library.

    Returns:
        JSONResponse: The classified error body.
    """
    assert isinstance(exc, AiProviderRequestError)
    credential_failure: JSONResponse | None = _profile_credential_failure(request, exc)
    if credential_failure is not None:
        return credential_failure
    status_code, error_code = _status_for_request_error(exc)
    reason = exc.fallback_reason
    logger.warning(
        "provider request failed: engine=%s provider_status=%s reason=%s -> %s",
        exc.provider_engine,
        exc.status_code,
        reason.value if reason else None,
        status_code,
    )
    return _error_response(
        status_code=status_code,
        error_code=error_code,
        detail=credential_failure_detail(exc) or str(exc),
        engine=exc.provider_engine,
        provider_status=exc.status_code,
        fallback_reason=reason.value if reason else None,
        # Only meaningful alongside a reason; with none it would read as a
        # claim about the account that the library never made.
        account_wide=exc.account_wide if reason else None,
        failure=exc,
    )


async def handle_invalid_tags(request: Request, exc: Exception) -> JSONResponse:
    """Map a request's refused tags onto 400, naming the tag at fault."""
    assert isinstance(exc, InvalidTagsError)
    logger.info("rejecting request tags: %s", exc.detail)
    return _error_response(
        status_code=400,
        error_code="invalid_tags",
        detail=exc.detail,
        tag=exc.tag,
        failure=exc,
    )


async def handle_model_denied(request: Request, exc: Exception) -> JSONResponse:
    """Map an allow/deny refusal raised during a call onto 403.

    From library 4.13.0 a voice call checks the lists again, so on azure a
    voice from a denied model family is refused when it is used rather than
    when the client is built. The message names the model and the pattern.
    """
    logger.info("refusing a denied model: %s", exc)
    return _error_response(
        status_code=403,
        error_code="model_denied",
        detail=str(exc),
        engine=getattr(exc, "engine", None),
        failure=exc,
    )


async def handle_builtin_tool_denied(request: Request, exc: Exception) -> JSONResponse:
    """Map a built-in tool the deployment's policy denies onto 403.

    The library raises it from the `completions.builtin_tools` policy of the
    document the client was built from, and builtin_tools.py raises it from
    the deployment's when a model profile's document would allow the tool.
    """
    logger.info("refusing a denied built-in tool: %s", exc)
    return _error_response(
        status_code=403,
        error_code="builtin_tool_denied",
        detail=str(exc),
        engine=getattr(exc, "engine", None),
        builtin_tool=getattr(exc, "kind", None),
        denial_reason=getattr(exc, "reason", None),
        failure=exc,
    )


async def handle_provider_refusal(request: Request, exc: Exception) -> JSONResponse:
    """Map a model's refusal onto 422.

    The model declined the request, so a call that returns only text has no
    answer. Sending it again unchanged, or to another model in a chain, is
    declined the same way.
    """
    logger.info("the model declined a request: %s", exc)
    return _error_response(
        status_code=422, error_code="provider_refused", detail=str(exc), failure=exc
    )


async def handle_turn_paused(request: Request, exc: Exception) -> JSONResponse:
    """Map a completion whose built-in tool run is still paused onto 502.

    Only a conversation turn can be continued, so the detail says to send it
    as one.
    """
    logger.info("a completion's built-in tool run stayed paused: %s", exc)
    return _error_response(
        status_code=_BAD_GATEWAY, error_code="turn_paused", detail=str(exc), failure=exc
    )


async def handle_bad_request_error(request: Request, exc: Exception) -> JSONResponse:
    """Map caller-fixable library errors onto 400.

    Covers configuration errors (a retired model, a missing engine token) and
    unsupported capabilities. Both describe a request the caller can correct.
    """
    logger.info("rejecting request: %s: %s", type(exc).__name__, exc)
    return _error_response(
        status_code=400, error_code="invalid_request", detail=str(exc), failure=exc
    )


async def handle_dependency_unavailable(
    request: Request, exc: Exception
) -> JSONResponse:
    """Map a missing provider SDK onto 503.

    The deployment is missing an optional dependency, so the request is well
    formed and the service simply cannot serve it right now.
    """
    logger.error("provider dependency unavailable: %s", exc)
    return _error_response(
        status_code=503,
        error_code="provider_dependency_unavailable",
        detail=str(exc),
        failure=exc,
    )


async def handle_structured_token_limit(
    request: Request, exc: Exception
) -> JSONResponse:
    """Map a structured response truncated by the token budget onto 422.

    The caller controls `max_response_tokens`, so raising it is the fix. The
    library reports the minimum that would have worked, so the detail names it
    rather than leaving the caller to bisect.
    """
    assert isinstance(exc, StructuredResponseTokenLimitError)
    logger.info(
        "structured output exceeded token budget: model=%s sent=%s minimum=%s",
        exc.model_name,
        exc.max_response_tokens,
        exc.minimum_supported_tokens,
    )
    return _error_response(
        status_code=422,
        error_code="structured_response_token_limit",
        detail=(
            f"{exc} (sent max_response_tokens={exc.max_response_tokens}; "
            f"this model needs at least {exc.minimum_supported_tokens})"
        ),
        engine=exc.provider_name,
        failure=exc,
    )


def _model_unreachable_type() -> type[Exception] | None:
    """Library 4.8.0's AiModelUnreachableError, or None on an older library.

    Looked up at each call rather than imported, so the service runs on a
    library without it and tests can stand one in.
    """
    found: object = getattr(ai_api_unified, "AiModelUnreachableError", None)
    return found if isinstance(found, type) else None


async def handle_configuration_error(request: Request, exc: Exception) -> JSONResponse:
    """Map a library configuration error onto 400, or 503 for the deployment's.

    From library 4.8.0 the factory raises AiModelUnreachableError, a subclass,
    when the configured model cannot be called at all: no credentials,
    credentials the provider rejected, no base URL, or the engine's extra not
    installed. That is the deployment's problem, answered as a missing
    credential is. Every other configuration error names a request the caller
    can correct.
    """
    unreachable: type[Exception] | None = _model_unreachable_type()
    if unreachable is None or not isinstance(exc, unreachable):
        return await handle_bad_request_error(request, exc)
    engine: str | None = getattr(exc, "engine", None)
    logger.error(
        "model %s:%s cannot be called: %s",
        engine,
        getattr(exc, "model", None),
        getattr(exc, "detail", None) or exc,
    )
    return _error_response(
        status_code=503,
        error_code="provider_not_configured",
        detail=str(exc),
        engine=engine,
        failure=exc,
    )


async def handle_model_retired(request: Request, exc: Exception) -> JSONResponse:
    """Map a caller's retired model onto 400 naming its replacement."""
    assert isinstance(exc, ModelRetiredError)
    logger.info("refusing a retired model: %s", exc)
    return _error_response(
        status_code=400,
        error_code="model_retired",
        detail=str(exc),
        engine=exc.engine,
        failure=exc,
    )


async def handle_provider_not_configured(
    request: Request, exc: Exception
) -> JSONResponse:
    """Map a missing-credential failure onto 503 naming the variable."""
    assert isinstance(exc, ProviderNotConfiguredError)
    logger.error(
        "provider %s is not configured: %s", exc.engine, exc.missing_variable or exc
    )
    hint: str = (
        f" Set {exc.missing_variable} in the service environment."
        if exc.missing_variable
        else ""
    )
    return _error_response(
        status_code=503,
        error_code="provider_not_configured",
        detail=f"{exc}{hint}",
        engine=exc.engine,
        failure=exc,
    )


async def handle_provider_configuration_value(
    request: Request, exc: Exception
) -> JSONResponse:
    """Map a client-construction configuration error onto 503.

    Library 3.26.0 raises `AiProviderConfigurationValueError` when a
    provider rejects the deployment's configuration while a client is built:
    a retired model, a base URL that would send keys over plaintext. The
    pool translates it to `ProviderNotConfiguredError` on its own build
    path; this handler covers it escaping any other way. It must not reach
    the `AiProviderConfigurationError` handler, which answers 400 and would
    blame the caller for the deployment's setting.
    """
    assert isinstance(exc, AiProviderConfigurationValueError)
    logger.error("provider configuration rejected: %s", exc)
    return _error_response(
        status_code=503,
        error_code="provider_not_configured",
        detail=str(exc),
        failure=exc,
    )


async def handle_run_grant_spend_limit(
    request: Request, exc: Exception
) -> JSONResponse:
    """Map a turn refused for its run's spend limit onto 402."""
    assert isinstance(exc, RunGrantSpendLimitError)
    logger.warning("run %s refused a turn: %s", exc.run_id, exc)
    return _error_response(
        status_code=402,
        error_code="run_grant_spend_limit",
        detail=str(exc),
        failure=exc,
    )


async def handle_run_grant_conflict(request: Request, exc: Exception) -> JSONResponse:
    """Map a second grant request with different terms onto 409."""
    return _error_response(
        status_code=409, error_code="run_grant_conflict", detail=str(exc), failure=exc
    )


async def handle_run_grant_store_unavailable(
    request: Request, exc: Exception
) -> JSONResponse:
    """Map an unreachable Redis onto 503. The store logged the cause."""
    return _error_response(
        status_code=503,
        error_code="run_grant_store_unavailable",
        detail=str(exc),
        failure=exc,
    )


async def handle_provider_error(request: Request, exc: Exception) -> JSONResponse:
    """Map any remaining library failure onto 502.

    This is the catch-all for the `AiProviderError` hierarchy. Anything
    reaching it is an upstream failure the service could not classify further.
    """
    logger.error("unclassified provider failure: %s: %s", type(exc).__name__, exc)
    return _error_response(
        status_code=_BAD_GATEWAY,
        error_code="provider_error",
        detail=str(exc),
        failure=exc,
    )


def has_own_handler(error: BaseException) -> bool:
    """Whether an error has a handler of its own in EXCEPTION_HANDLERS.

    A route that answers a plain ValueError with a 400 re-raises these, so a
    denied model stays a 403 `model_denied` and the like.
    """
    return any(isinstance(error, kind) for kind, _ in EXCEPTION_HANDLERS)


# The error code a route's own HTTPException carries, by status. Routes raise
# HTTPException with a status and a sentence; the code is what a client
# branches on, so every one of them gets the same code for the same status.
HTTP_STATUS_ERROR_CODES: Final[dict[int, str]] = {
    400: "invalid_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "request_too_large",
    422: "invalid_request",
    429: "rate_limited",
    499: "client_disconnected",
    502: "provider_error",
    503: "service_unavailable",
}


def error_code_for_status(status_code: int) -> str:
    """The error code for an HTTP status that has no more specific one.

    Args:
        status_code: The response status.

    Returns:
        str: The code from HTTP_STATUS_ERROR_CODES, else `request_failed`
            for a 4xx and `server_error` for anything else.
    """
    known: str | None = HTTP_STATUS_ERROR_CODES.get(status_code)
    if known is not None:
        return known
    return "request_failed" if 400 <= status_code < 500 else "server_error"


async def handle_http_exception(request: Request, exc: Exception) -> Response:
    """Answer a route's HTTPException in the service's error shape.

    FastAPI's default answers `{"detail": ...}` with no code, which left
    about sixty refusals the only errors a client could not branch on. The
    detail is kept as it was, so a client reading it sees no change; the
    code is added from the status. Headers the exception sets (a 405's
    `Allow`) are kept. Also covers Starlette's own 404 and 405 for a path or
    method no route serves.
    """
    assert isinstance(exc, StarletteHTTPException)
    if exc.status_code in {204, 304}:
        # No body is allowed on these.
        return Response(status_code=exc.status_code, headers=exc.headers)
    detail: Any = exc.detail
    response: JSONResponse = _error_response(
        status_code=exc.status_code,
        error_code=error_code_for_status(exc.status_code),
        detail=detail if isinstance(detail, str) else json.dumps(detail),
        failure=exc,
    )
    if exc.headers:
        response.headers.update(exc.headers)
    return response


async def handle_request_validation(request: Request, exc: Exception) -> JSONResponse:
    """Answer a request that fails validation, as FastAPI does, plus a code.

    `detail` stays FastAPI's list of errors (location, message, type), which
    callers already read; the body gains `error: "invalid_request"`, the code
    every other caller-fixable refusal carries.
    """
    assert isinstance(exc, RequestValidationError)
    return JSONResponse(
        status_code=422,
        content={
            "error": error_code_for_status(422),
            "detail": jsonable_encoder(exc.errors()),
            "request_id": current_request_id(),
        },
    )


# Ordered most specific first. FastAPI dispatches on exact exception type and
# walks the MRO, so the subclasses must be registered before their bases.
EXCEPTION_HANDLERS: Final[list[tuple[type[Exception], object]]] = [
    # A route's own refusal, and Starlette's 404 and 405. It shares no base
    # with the exceptions below, so its place does not change which wins.
    (StarletteHTTPException, handle_http_exception),
    (InvalidTagsError, handle_invalid_tags),
    (ModelRetiredError, handle_model_retired),
    (AiModelDeniedError, handle_model_denied),
    (AiBuiltinToolDeniedError, handle_builtin_tool_denied),
    (AiProviderRefusalError, handle_provider_refusal),
    (AiProviderTurnPausedError, handle_turn_paused),
    (RunGrantSpendLimitError, handle_run_grant_spend_limit),
    (RunGrantConflictError, handle_run_grant_conflict),
    (RunGrantStoreUnavailableError, handle_run_grant_store_unavailable),
    (ProfileCredentialError, handle_profile_credential_error),
    (CredentialUnavailableError, handle_credential_unavailable),
    (ProfileNotFoundError, handle_profile_not_found),
    (ProfileVersionGoneError, handle_profile_version_gone),
    (InvalidProfileError, handle_invalid_profile),
    (InvalidCredentialRefError, handle_invalid_profile),
    (SecretStoreNotConfiguredError, handle_secret_store_not_configured),
    (SecretStoreUnavailableError, handle_secret_store_unavailable),
    (ProviderNotConfiguredError, handle_provider_not_configured),
    (AiGuardrailBlockedError, handle_guardrail_blocked),
    (AiProviderRequestError, handle_provider_request_error),
    # Before its base: the subclass is the deployment's problem (503), the
    # base the caller's (400), except AiModelUnreachableError (also 503).
    (AiProviderConfigurationValueError, handle_provider_configuration_value),
    (AiProviderConfigurationError, handle_configuration_error),
    (AiProviderCapabilityUnsupportedError, handle_bad_request_error),
    (AiProviderDependencyUnavailableError, handle_dependency_unavailable),
    (StructuredResponseTokenLimitError, handle_structured_token_limit),
    (AiProviderError, handle_provider_error),
]


async def error_for(
    connection: HTTPConnection, exc: Exception
) -> tuple[int, ErrorResponse] | None:
    """The status and body the HTTP path answers for an exception.

    A WebSocket route has no exception handlers: a failure there becomes an
    error frame and a close code. Reading the classification from the
    handlers registered above keeps one mapping for both, so a socket never
    calls a provider failure the caller's fault when HTTP would not.

    Args:
        connection: The WebSocket (or request), whose state names the model
            profile a credential failure belongs to.
        exc: The failure.

    Returns:
        tuple[int, ErrorResponse] | None: The HTTP status and body, or None
            for an exception no handler classifies.
    """
    # EXCEPTION_HANDLERS lists subclasses before their bases, so the first
    # match is the handler FastAPI would pick by walking the MRO.
    for exception_type, handler in EXCEPTION_HANDLERS:
        if isinstance(exc, exception_type):
            response: JSONResponse = await cast(
                Callable[[HTTPConnection, Exception], Awaitable[JSONResponse]],
                handler,
            )(connection, exc)
            return response.status_code, ErrorResponse.model_validate_json(
                bytes(response.body)
            )
    return None


class ErrorEnvelopeMiddleware(BaseHTTPMiddleware):
    """Guarantee that every failure leaves as the service's JSON error shape.

    Registered exception handlers cover the failures this service knows how to
    classify. Anything else — a library `ValueError`, a bug in a route — would
    otherwise reach Starlette's server-error handler, which sits *outside* the
    CORS middleware. The result is an HTML traceback with no
    `Access-Control-Allow-Origin` header, so a browser caller sees an opaque
    network error and cannot read the reason at all.

    This middleware runs inside CORS and outside the routes, so whatever it
    returns is still given CORS headers.

    The response body never carries the traceback. It carries a request id that
    is also written to the log line holding the traceback, so an operator can
    join the two without the caller ever seeing internals.
    """

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        """Run the request, converting an unhandled failure into the envelope."""
        try:
            return await call_next(request)
        except Exception as error:
            provider_status: int | None = provider_status_of(error)
            if provider_status is not None:
                status_code, error_code = _classify_provider_status(provider_status)
                logger.warning(
                    "unwrapped provider failure on %s: provider_status=%s -> %s",
                    request.url.path,
                    provider_status,
                    status_code,
                )
                return _error_response(
                    status_code=status_code,
                    error_code=error_code,
                    detail=str(error),
                    provider_status=provider_status,
                    failure=error,
                )

            # The id the response header carries, so the caller's report
            # and the log line with the traceback name the same request.
            request_id: str = current_request_id() or uuid.uuid4().hex
            logger.exception(
                "unhandled error serving %s %s [request_id=%s]",
                request.method,
                request.url.path,
                request_id,
            )
            body = ErrorResponse(
                error="internal_error",
                detail=(
                    f"The service failed to handle this request. Quote "
                    f"request_id {request_id} when reporting it."
                ),
                request_id=request_id,
                **failed_request_fields(error),
            )
            return JSONResponse(status_code=500, content=body.model_dump())
