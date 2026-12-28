# src/ai_api_unified_http/routes_v1.py

"""
v1 API routes.

Each endpoint adapts one library call: it selects a pooled client, translates
the request, and shapes the result. Provider behaviour, retries, and pricing
belong to the library. The endpoint-to-library-call mapping lives in
docs/technical-design.md.
"""

import asyncio
import base64
import binascii
import contextvars
import logging
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from decimal import Decimal
from functools import partial
from typing import Annotated, Any, Final

from ai_api_unified import (
    AIBaseImageProperties,
    AIBaseVideoProperties,
    AIBatchRequestItem,
    AIBuiltinTool,
    AICompletionsCapabilitiesBase,
    AICompletionsPromptParamsBase,
    AIEmbeddingsCapabilitiesBase,
    AIEmbeddingsMultimodalParams,
    AIFactory,
    AiFallbackReason,
    AIFinishReason,
    AIMediaReference,
    AIPromptCacheHint,
    AIPromptCacheRetention,
    AIPromptResult,
    AiProviderCapabilityUnsupportedError,
    AiProviderRefusalError,
    AiProviderTurnPausedError,
    AISpeechToTextCandidate,
    AiSpeechToTextFallbackError,
    AiSpeechToTextInputError,
    AISpeechToTextResult,
    AIThinkingLevel,
    AITool,
    AITurnResult,
    AIVoiceDialogueTurn,
    SupportedDataType,
    aspeech_to_text_with_fallback,
    get_model_info,
    list_speech_to_text_engines,
    media_part,
)
from ai_api_unified.ai_base import (
    DICT_EMBEDDINGS_MEDIA_MIME_PREFIXES,
    aiter_in_thread,
)
from ai_api_unified.ai_credentials import credential_provider_for_engine
from ai_api_unified.ai_provider_exceptions import AiProviderError
from ai_api_unified.completions.ai_router_completions import (
    ROUTE_METHOD_OVERRIDE,
    TAG_ROUTE_METHOD,
    TAG_ROUTE_TIER,
)
from ai_api_unified.middleware.observability_runtime import push_observability_tags
from ai_api_unified.middleware.response_cache import (
    CACHE_MODE_OVERRIDE,
    parse_cache_mode,
)
from ai_api_unified.pricing import DICT_MODEL_INFO
from ai_api_unified.voice.ai_voice_factory import FROZENSET_MODEL_NAME_VOICE_ENGINES
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import HTTPConnection
from starlette.responses import Response

from .artifacts import (
    ArtifactNotFoundError,
    ArtifactRecord,
    JobRecord,
    new_id,
    read_job,
    read_range,
    read_record,
    store_artifact,
    write_job,
)
from .batch_ids import (
    BatchIdsNotConfiguredError,
    BatchNotFoundError,
    batch_ids_on,
    open_batch_id,
    stamp_batch_id,
)
from .builtin_tools import (
    KIND_FILE_SEARCH,
    KIND_MCP,
    builtin_tool_fields,
    capability_specs,
    file_search_store_names,
    mcp_servers,
    pins_first_model,
    refuse_on_grant,
    requested_builtin_tools,
    tool_engine,
    with_builtin_fee,
)
from .call_options import CallOptionError, checked_provider_settings, routing_options
from .catalog import CatalogResponse, catalog_json, described_models
from .clients import (
    get_completions_client,
    get_embeddings_client,
    get_images_client,
    get_video_client,
    get_voice_client,
    model_denial,
)
from .conversation_token import (
    InvalidConversationTokenError,
    encode_conversation_token,
    encode_turn_messages,
    looks_like_conversation_token,
    output_redaction_on,
    replay_messages,
)
from .delivery import artifact_response, not_found
from .errors import (
    has_own_handler,
    public_attempt_message,
    scrub_secrets,
)
from .fallback import (
    ServedRoute,
    outcome_fields,
    served_route_of_report,
    served_route_of_result,
)
from .history_items import HistoryItemError, require_known_items
from .jobs import run_video_job
from .media_limits import TextTooLargeError, check_text_within_limit
from .media_options import MediaOptionError, image_properties, video_properties
from .profiles import ProfileScope, issuer_of, resolve_profile
from .request_record import (
    CollectedRecords,
    billed_usage_of,
    collected_records,
    current_request_id,
    failed_request_fields,
    media_outcome_fields,
    name_batch,
    request_id_of,
)
from .request_tags import apply_request_tags
from .run_grants import (
    RunGrant,
    RunGrantSpendLimitError,
    RunGrantStore,
    picodollars_to_usd,
    run_grant_store,
    usd_to_picodollars,
)
from .sandbox_ids import (
    SandboxIdError,
    seal_sandbox_ids,
    verified_sandbox_ids,
    without_sandbox_ids,
)
from .schemas import (
    MAX_VOICES_RETURNED,
    ArtifactRef,
    Attachment,
    AudioFormatInfo,
    BatchJobResponse,
    BatchResultItem,
    BatchResultsResponse,
    BatchSubmitRequest,
    CompletionRequest,
    CompletionResponse,
    ConversationTurnRequest,
    ConversationTurnResponse,
    EmbeddingsCapabilitiesResponse,
    EmbeddingsRequest,
    EmbeddingsResponse,
    EmbeddingVector,
    ErrorResponse,
    ImageRequest,
    ImageResponse,
    JobResponse,
    ModelCapabilities,
    ModelInfo,
    ModelPricing,
    ModelsResponse,
    MultimodalEmbeddingRequest,
    NotImplementedResponse,
    PricingTier,
    PromptCache,
    RunGrantSpend,
    SpeechDialogueRequest,
    SpeechDialogueResponse,
    SpeechDialogueStreamRequest,
    SpeechRequest,
    SpeechResponse,
    SpeechStreamRequest,
    StructuredRequest,
    StructuredResponse,
    TemperatureResolution,
    TokenCountRequest,
    TokenCountResponse,
    TokenRates,
    TokenUsage,
    ToolCall,
    TranscriptionAttempt,
    TranscriptionEnginesResponse,
    TranscriptionRequest,
    TranscriptionResponse,
    UpcomingRates,
    VideoRequest,
    VoiceCapabilities,
    VoiceCatalogResponse,
    VoiceInfo,
    VoiceModelInfo,
)
from .speech_budget import (
    MAX_WAIT_SECONDS,
    RETRY_AFTER_SECONDS,
    SPEECH_BUDGET,
    BudgetWaitTimeout,
    CallerLeft,
)
from .speech_streaming import (
    in_its_turn,
    recorded,
    speech_events,
    stream_budget_chars,
)
from .speech_tmp import in_own_tmp
from .streaming import (
    EVENT_CHUNK,
    EVENT_DONE,
    EVENT_ERROR,
    EVENT_THINKING,
    SSE_HEADERS,
    SSE_MEDIA_TYPE,
    AiGuardrailBlockedError,
    format_sse,
    guardrail_block_detail,
    sse_from_sync_iterator,
    sse_job_progress,
    stream_error_code,
    stream_error_detail,
)
from .tool_results import (
    InvalidToolResultError,
    shape_tool_results,
    validate_tool_results,
)
from .turn_streaming import (
    SSE_KEEPALIVE,
    log_closed_early,
    output_checks_configured,
    peek_first_event,
    with_keepalive,
)
from .user_tokens import UserToken

logger: logging.Logger = logging.getLogger(__name__)

router: APIRouter = APIRouter(prefix="/v1")

_NOT_IMPLEMENTED_STATUS: int = 501

# Requested image format to the content type the artifact is served as.
# Audio file extension to the content type a stored clip is served as.
_AUDIO_MIME_TYPES: dict[str, str] = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".aac": "audio/aac",
    ".pcm": "audio/L16",
}

_IMAGE_MIME_TYPES: dict[str, str] = {
    "png": "image/png",
    "jpeg": "image/jpeg",
    "jpg": "image/jpeg",
    "webp": "image/webp",
}

# Phrase the library uses when a model refuses a forced tool choice. It raises
# a bare ValueError for this, so the phrase is what tells it apart.
_FORCED_TOOL_CHOICE: str = "does not accept a forced tool_choice"

# A completion whose built-in tool run the provider paused has no answer, and
# only a conversation turn can be continued.
_PAUSED_DETAIL: str = (
    "The provider paused the built-in tool run before the model answered. "
    "Send the prompt as a conversation turn (/v1/conversations/turn), whose "
    "paused turn can be continued."
)
_REFUSED_DETAIL: str = "The model declined the request."

# send_prompt_streaming takes only the prompt and other_params. These fields
# have nowhere to go on the streaming path, so a request that sets them is
# rejected rather than served while silently ignoring them.
_FIELDS_UNSUPPORTED_WHEN_STREAMING: tuple[str, ...] = (
    "max_response_tokens",
    "request_timeout_seconds",
)


# MIME prefix to the library's vocabulary for it. The service infers the type
# and lets the library decide whether that type is acceptable on this call, so
# the day completions accept audio or PDF, this endpoint does too with no
# change here. Today the library allows images and refuses the rest.
_MIME_DATA_TYPES: tuple[tuple[str, Any], ...] = (
    ("image/", SupportedDataType.IMAGE),
    ("audio/", SupportedDataType.AUDIO),
    ("video/", SupportedDataType.VIDEO),
    ("application/pdf", SupportedDataType.PDF),
    ("text/", SupportedDataType.TEXT),
)


def _data_type_for(mime_type: str) -> Any:
    """Map a MIME type onto the library's data-type vocabulary.

    Raises:
        HTTPException: 400 when the type is one the library has no name for,
            which it could not accept in any case.
    """
    lowered: str = mime_type.strip().lower()
    for prefix, data_type in _MIME_DATA_TYPES:
        if lowered.startswith(prefix):
            return data_type
    raise HTTPException(
        status_code=400,
        detail=(
            f"Attachment mime_type {mime_type!r} is not one this service can "
            f"classify. Expected an image/, audio/, video/, text/ type or "
            f"application/pdf."
        ),
    )


def _attachment_bytes(caller: str, attachment: Attachment) -> tuple[bytes, str]:
    """Resolve one attachment to its bytes and content type.

    Args:
        caller: API key label, which scopes any artifact lookup.
        attachment: The caller's attachment declaration.

    Returns:
        tuple[bytes, str]: The bytes and their MIME type.

    Raises:
        HTTPException: 400 when the declaration is unusable, 404 when an
            artifact id names nothing this caller may read.
    """
    has_data: bool = attachment.data is not None
    has_artifact: bool = attachment.artifact_id is not None
    if has_data == has_artifact:
        raise HTTPException(
            status_code=400,
            detail="Each attachment needs exactly one of data or artifact_id.",
        )

    if has_artifact:
        try:
            record = read_record(caller, attachment.artifact_id or "")
        except ArtifactNotFoundError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        blob: bytes = b"".join(
            read_range(caller, record.artifact_id, 0, max(record.size_bytes - 1, 0))
        )
        # The stored type wins over anything the caller asserted: the store
        # knows what it wrote.
        return blob, record.mime_type

    if not attachment.mime_type:
        raise HTTPException(
            status_code=400,
            detail="An attachment sent as data must give its mime_type.",
        )
    try:
        return (
            base64.b64decode(attachment.data or "", validate=True),
            attachment.mime_type,
        )
    except (binascii.Error, ValueError) as error:
        raise HTTPException(
            status_code=400, detail=f"Attachment data is not valid base64: {error}"
        ) from error


def _cache_hint(prompt_cache: PromptCache | None) -> AIPromptCacheHint | None:
    """Translate the caller's cache request into the library's hint."""
    if prompt_cache is None:
        return None
    return AIPromptCacheHint(
        retention=AIPromptCacheRetention(prompt_cache.retention),
        key=prompt_cache.key,
    )


def _prompt_params(
    caller: str, request: CompletionRequest
) -> AICompletionsPromptParamsBase | None:
    """Build the library's prompt parameters, attachments included.

    The three parallel lists the library takes have to stay aligned, and it
    validates that alongside MIME agreement and its own size caps. Those checks
    are not repeated here; the failure is translated instead, so a caller reads
    the library's own reason rather than this service's paraphrase of it.

    Args:
        caller: API key label, which scopes any artifact lookup.
        request: The completion request.

    Returns:
        AICompletionsPromptParamsBase | None: Parameters, or None when there is
            nothing to carry.

    Raises:
        HTTPException: 400 when the library refuses the attachments.
    """
    attachments: list[Attachment] = request.attachments or []
    # A token count carries a prompt's inputs and neither of these.
    prompt_cache: PromptCache | None = getattr(request, "prompt_cache", None)
    thinking: str | None = getattr(request, "thinking", None)
    if (
        not attachments
        and not request.system_prompt
        and not prompt_cache
        and thinking is None
    ):
        return None

    types: list[Any] = []
    blobs: list[bytes] = []
    mimes: list[str] = []
    for attachment in attachments:
        blob, mime_type = _attachment_bytes(caller, attachment)
        types.append(_data_type_for(mime_type))
        blobs.append(blob)
        mimes.append(mime_type)

    try:
        return AICompletionsPromptParamsBase(
            system_prompt=request.system_prompt,
            included_types=types or None,
            included_data=blobs or None,
            included_mime_types=mimes or None,
            prompt_cache=_cache_hint(prompt_cache),
            thinking=_thinking_level(thinking),
        )
    except ValueError as error:
        # The library's validator refuses a type this call cannot take, empty
        # bytes, or a payload over its cap. Every one of those is the caller's
        # to fix, and would otherwise escape as a 500.
        raise HTTPException(status_code=400, detail=str(error)) from error


def require_text_within_limit(request: Any) -> None:
    """413 when a media route's request carries more text than the general
    body limit allows; see media_limits.py."""
    try:
        check_text_within_limit(request)
    except TextTooLargeError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error


def _document_attachments(
    caller: str, request: CompletionRequest
) -> list[tuple[bytes, str, str | None]]:
    """Every attachment as (bytes, type, name) when any is not an image.

    Empty when the attachments are all images (or there are none), which the
    prompt call serves as before. Decided from the declared types, so nothing
    is read twice: an `artifact_id` names an image or video this service
    generated, never a document.
    """
    attachments: list[Attachment] = request.attachments or []
    if not any(
        attachment.data is not None
        and not (attachment.mime_type or "").lower().startswith("image/")
        for attachment in attachments
    ):
        return []
    return [
        (*_attachment_bytes(caller, attachment), None) for attachment in attachments
    ]


async def _completion_as_turn(
    client: Any,
    request: CompletionRequest,
    scope: ProfileScope | None,
    documents: list[tuple[bytes, str, str | None]],
    builtin_tools: tuple[AIBuiltinTool, ...] | None = None,
    pin: str | None = None,
) -> CompletionResponse | StreamingResponse:
    """A completion sent as a one-message conversation turn.

    Taken by a completion whose attachments include a PDF or a text file,
    and by one that offers built-in tools: the turn is where the library
    reports what they did, and a stream's last event carries it. Sent as
    one user message of neutral parts on the conversation call, which every
    engine translates. A stream uses the conversation stream, with the same
    `chunk` and `done` events as the completions stream; a deployment whose
    guardrails check output sends them in one piece, checked.

    Raises:
        HTTPException: 400 for a type the library refuses; 502 when the
            provider paused a built-in tool run before the model answered.
    """
    try:
        media: list[dict[str, Any]] = [
            media_part(blob, mime, filename=name) for blob, mime, name in documents
        ]
    except ValueError as error:
        # The library refuses a type it cannot take, or media over its cap.
        raise HTTPException(status_code=400, detail=str(error)) from error
    # A list is neutral only with a media part in it; a list of text parts
    # alone is Claude's own shape, which the other engines refuse. So a
    # prompt with nothing attached goes as a plain string.
    content: str | list[dict[str, Any]] = (
        [{"type": "text", "text": request.prompt}, *media] if media else request.prompt
    )
    messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
    # The prompt call gives a completion without one the library's default;
    # an empty one is refused by Bedrock's Converse ("system[0].text").
    system_prompt: str = (
        request.system_prompt or AICompletionsPromptParamsBase.DEFAULT_SYSTEM_PROMPT
    )
    call_kwargs: dict[str, Any] = {
        "max_response_tokens": request.max_response_tokens,
        "request_timeout_seconds": request.request_timeout_seconds,
        "prompt_cache": _cache_hint(request.prompt_cache),
        "provider_options": _provider_options(
            None, request.thinking, extra=_optional(model=pin)
        ),
    }
    if builtin_tools:
        call_kwargs["builtin_tools"] = builtin_tools
    if request.stream and not output_checks_configured():
        try:
            # An error before the first event is answered as a buffered one.
            events: AsyncIterator[Any] = await peek_first_event(
                client.asend_conversation_streaming(
                    system_prompt, messages, **call_kwargs
                )
            )
        except ValueError as error:
            if has_own_handler(error):
                raise
            raise HTTPException(status_code=400, detail=str(error)) from error
        return StreamingResponse(
            _streamed_document_completion(client, request, scope, events),
            media_type=SSE_MEDIA_TYPE,
            headers=SSE_HEADERS,
        )
    try:
        turn: AITurnResult = await client.asend_conversation(
            system_prompt, messages, **call_kwargs
        )
    except ValueError as error:
        if has_own_handler(error):
            # A denied model is a 403 model_denied, and the like.
            raise
        raise HTTPException(status_code=400, detail=str(error)) from error
    _require_answer(turn)
    response: CompletionResponse = _document_completion_response(
        client, request, scope, turn
    )
    if request.stream:

        async def _one_piece() -> AsyncIterator[str]:
            if response.text:
                yield format_sse(EVENT_CHUNK, {"text": response.text})
            yield format_sse(EVENT_DONE, response.model_dump(mode="json"))

        return StreamingResponse(
            _one_piece(), media_type=SSE_MEDIA_TYPE, headers=SSE_HEADERS
        )
    return response


async def _streamed_document_completion(
    client: Any,
    request: CompletionRequest,
    scope: ProfileScope | None,
    events: AsyncIterator[Any],
) -> AsyncIterator[str]:
    """A document completion as SSE: `chunk` pieces, then `done` with the
    buffered response's body, or one `error` event."""
    chunk_count: int = 0
    # False until the turn is over: closed before then, it may go unmetered.
    finished: bool = False
    try:
        async for event in with_keepalive(events):
            if event is None:
                yield SSE_KEEPALIVE
                continue
            if event.turn is not None:
                finished = True
            if event.text:
                chunk_count += 1
                yield format_sse(EVENT_CHUNK, {"text": event.text})
            elif event.turn is not None and _unanswered(event.turn) is not None:
                # Refused or paused after text went out: the sources that
                # text may cite travel with the error.
                code, detail = _unanswered(event.turn) or ("", "")
                yield format_sse(
                    EVENT_ERROR,
                    {
                        "error": code,
                        "detail": detail,
                        "engine": request.engine,
                        "chunks_delivered": chunk_count,
                        **_tool_fields_json(event.turn),
                        **failed_request_fields(event.turn),
                    },
                )
            elif event.turn is not None:
                response: CompletionResponse = _document_completion_response(
                    client, request, scope, event.turn
                )
                yield format_sse(EVENT_DONE, response.model_dump(mode="json"))
    except AiGuardrailBlockedError as blocked:
        finished = True
        yield _guardrail_error_event(blocked, request.engine, chunk_count)
    except Exception as error:  # noqa: BLE001 - the status line is already sent
        finished = True
        yield format_sse(
            EVENT_ERROR,
            {
                "error": stream_error_code(error),
                "detail": stream_error_detail(error, "The completion"),
                "engine": request.engine,
                "chunks_delivered": chunk_count,
                **failed_request_fields(error),
            },
        )
    finally:
        if not finished:
            log_closed_early("A streamed completion", request.engine, chunk_count)


def _unanswered(turn: Any) -> tuple[str, str] | None:
    """Why a completion's one turn is not an answer, as an error code and
    detail; None when it is one.

    The completion path's own form of the library's check on a prompt: a
    refusal, a turn still paused, or a tool call nobody will answer.
    """
    if turn.finish_reason == AIFinishReason.REFUSAL:
        return "provider_refused", _REFUSED_DETAIL
    if turn.finish_reason == AIFinishReason.PAUSED:
        return "turn_paused", _PAUSED_DETAIL
    if turn.tool_calls:
        names: str = ", ".join(dict.fromkeys(call.name for call in turn.tool_calls))
        return (
            "invalid_request",
            (
                f"The model asked the caller to run {names}, and a completion "
                "has no turn for that. Use /v1/conversations/turn."
            ),
        )
    return None


def _require_answer(turn: Any) -> None:
    """Raise the typed error for a completion's turn that is not an answer.

    Raises:
        AiProviderRefusalError: The model declined (422).
        AiProviderTurnPausedError: The turn is still paused (502).
        AiProviderCapabilityUnsupportedError: The model asked the caller to
            run a tool (400).
    """
    unanswered: tuple[str, str] | None = _unanswered(turn)
    if unanswered is None:
        return
    code, detail = unanswered
    failure: AiProviderError
    if code == "provider_refused":
        failure = AiProviderRefusalError(detail)
    elif code == "turn_paused":
        failure = AiProviderTurnPausedError(detail)
    else:
        failure = AiProviderCapabilityUnsupportedError(detail)
    # The turn was billed all the same. Its record is the request's; its
    # tokens go on the error, where the library puts those of its own.
    failure.usage = billed_usage_of(turn)  # type: ignore[attr-defined]
    raise failure


def _tool_fields_json(result: Any) -> dict[str, Any]:
    """What a call's built-in tools did, as JSON for an SSE event."""
    fields: dict[str, Any] = builtin_tool_fields(result)
    return {
        "builtin_tool_uses": fields["builtin_tool_uses"],
        "sources": [source.model_dump(mode="json") for source in fields["sources"]],
        "builtin_tool_calls": [
            call.model_dump(mode="json") for call in fields["builtin_tool_calls"]
        ],
    }


def _guardrail_error_event(
    blocked: AiGuardrailBlockedError, engine: str | None, chunk_count: int
) -> str:
    """A guardrail block after the status line went out, as one `error`
    event carrying the fields the buffered 422 does."""
    return format_sse(
        EVENT_ERROR,
        {
            "error": "guardrail_blocked",
            "detail": guardrail_block_detail(blocked),
            "guardrail_check": blocked.check,
            "guardrail_direction": blocked.direction,
            "guardrail_source": blocked.source,
            "guardrail_tool_call_ids": list(blocked.tool_call_ids),
            "engine": engine,
            "chunks_delivered": chunk_count,
            **failed_request_fields(blocked),
        },
    )


def _document_completion_response(
    client: Any, request: CompletionRequest, scope: ProfileScope | None, turn: Any
) -> CompletionResponse:
    """The completions response for a completion sent as a turn."""
    route: ServedRoute = served_route_of_result(
        client, request.engine, request.model, turn
    )
    tool_fields: dict[str, Any] = builtin_tool_fields(turn)
    return CompletionResponse(
        text=turn.text or "",
        engine=route.engine,
        model=route.model,
        served_by_fallback=route.served_by_fallback,
        **{
            "usage": _usage(turn.usage),
            "usd_cost": with_builtin_fee(
                _usd_cost(_pricing_client(client, route, scope), turn.usage, turn),
                tool_fields,
            ),
            **tool_fields,
            **_guardrail_fields(turn),
            **outcome_fields(turn),
        },
    )


def _rate_str(rates: Any, field: str) -> str | None:
    """Read one rate as a decimal string, or None when the model has no such rate."""
    value: Any = getattr(rates, field, None)
    return str(value) if value is not None else None


def _usage(usage: Any) -> TokenUsage:
    """Convert the library's token usage into the response model."""
    return TokenUsage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cached_input_tokens=usage.cached_input_tokens,
        cache_write_5m_tokens=getattr(usage, "cache_write_5m_tokens", None),
        cache_write_1h_tokens=getattr(usage, "cache_write_1h_tokens", None),
        cache_write_30m_tokens=getattr(usage, "cache_write_30m_tokens", None),
        cache_write_12h_tokens=getattr(usage, "cache_write_12h_tokens", None),
        reasoning_tokens=_count_or_none(getattr(usage, "reasoning_tokens", None)),
        audio_input_tokens=_count_or_none(getattr(usage, "audio_input_tokens", None)),
        cached_audio_input_tokens=_count_or_none(
            getattr(usage, "cached_audio_input_tokens", None)
        ),
        total_tokens=usage.total_tokens,
    )


def _count_or_none(value: Any) -> int | None:
    """A token count the library reported; a test double's stand-in reads as none."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def apply_cache_mode(mode: str | None) -> None:
    """Set a request's response cache option for everything it calls.

    The library reads the option from the context of the call, and its own
    per-call option wins when one is set. It is set and never reset, as the
    request's tags are (request_tags.py): the request runs in its own task,
    whose context ends with it.

    The library's `cache_mode` block sets the same variable. It cannot be
    entered and left open here: it is a generator, and one nothing holds is
    closed by the garbage collector, which resets the option at once.

    Args:
        mode: `on`, `off` or `bypass`, or None to leave the default.
    """
    if mode is not None:
        CACHE_MODE_OVERRIDE.set(parse_cache_mode(mode))


def _cache_fields(result: Any) -> dict[str, Any]:
    """The response fields a cache hit changes.

    Library 3.23.0 answers an identical request from its response cache. The
    envelope then carries the original call's usage, which must not be priced
    again: the hit cost nothing, and `usd_saved` says what it would have.

    Args:
        result: The library's result envelope.

    Returns:
        dict[str, Any]: `cache_hit`, `usd_saved`, and, on a hit, a zero
            `usd_cost` that overrides the priced one.
    """
    bool_hit: bool = bool(getattr(result, "cache_hit", False))
    usd_saved: Any = getattr(result, "usd_saved", None)
    fields: dict[str, Any] = {
        "cache_hit": bool_hit,
        "usd_saved": str(usd_saved) if usd_saved is not None else None,
    }
    if bool_hit:
        fields["usd_cost"] = "0"
    return fields


def _guardrail_fields(result: Any) -> dict[str, Any]:
    """The response field a flagging guardrail check sets.

    Library 3.24.0 puts the names of checks that fired with action `flag` on
    every result envelope. A check set to block never reaches here: it raises
    `AiGuardrailBlockedError`, mapped to 422 in errors.py.

    Args:
        result: The library's result envelope, or a test double without the
            field, which reads as no flags.

    Returns:
        dict[str, Any]: `guardrail_flags`, in the order the library reported.
    """
    flags: Any = getattr(result, "guardrail_flags", None)
    return {"guardrail_flags": [str(flag) for flag in flags] if flags else []}


def _temperature_field(result: Any) -> dict[str, Any]:
    """The response's `temperature`: what the request's became, if it set one."""
    resolution: Any = getattr(result, "temperature", None)
    if resolution is None or not hasattr(resolution, "requested"):
        # A call that set no temperature, or a test double.
        return {}
    return {
        "temperature": TemperatureResolution(
            requested=resolution.requested,
            applied=resolution.applied,
            reason=resolution.reason,
        )
    }


def _served_token_cost(result: Any) -> Decimal | None:
    """The token cost of the calls that made a result's answer, or None.

    Library 4.17.0 prices a request above a long-prompt threshold (Claude
    Haiku 5.5 above 100K prompt tokens, Gemini 3.1 Pro above 200K, OpenAI
    from GPT-5.4 above 272K) at a higher rate, and decides that from the
    counts it is given, so it must price one provider request at a time. A
    turn the library resumed (a paused Claude turn) is several requests, and
    its usage is their sum, which can pass a threshold no single request
    did. The cost report prices each request alone and marks every request
    of the answer served, so their sum is the answer's cost. The built-in
    tool fee in each is taken out: with_builtin_fee adds it once.

    A served call the provider does not charge for adds nothing: Claude
    counts the tokens of a refusal it does not bill, and pricing them would
    charge for a free call.

    Returns:
        Decimal | None: The sum, or None when there is no report (a test
            double, a cache hit) or a served call has no price.
    """
    if result is None or getattr(result, "cache_hit", False) is True:
        return None
    calls: Any = getattr(getattr(result, "cost", None), "calls", None)
    if not isinstance(calls, list):
        return None
    answered: list[Any] = [
        item for item in calls if getattr(item, "served", False) is True
    ]
    if not answered:
        return None
    served: list[Any] = [
        item for item in answered if getattr(item, "billed", True) is not False
    ]
    if not all(isinstance(getattr(item, "usd_cost", None), Decimal) for item in served):
        return None
    total: Decimal = Decimal(0)
    for item in served:
        fee: Any = getattr(item, "builtin_tool_usd", None)
        total += item.usd_cost - (fee if isinstance(fee, Decimal) else Decimal(0))
    return total


def _usd_cost(client: Any, usage: Any, result: Any = None) -> str | None:
    """Price measured usage, or return None when the model has no rates.

    The library's `compute_completion_cost` answers 0.0 for a model with no
    pricing on record, which a caller cannot tell from a call that genuinely
    cost nothing. The rates are read directly instead, so an unpriced model
    reports null and a priced one reports a figure that means what it says.

    `compute_token_cost` treats cached input tokens as a subset of the input
    count, so the non-cached remainder is what it is given.

    A failure to price never fails the request. The provider call has already
    happened and already been billed by the time this runs, so raising here
    would take away a result the caller has paid for in exchange for a number
    they can compute themselves from `/v1/models`. An unpriceable call reports
    the same null as an unpriced model.

    Args:
        client: The pooled client that served the call, carrying the rates.
        usage: The library's token usage for the call.
        result: The call's result envelope. Its cost report, when it has one,
            prices each provider request alone (see _served_token_cost).

    Returns:
        str | None: The exact decimal cost as a string, or None when the model
            carries no token rates or the rates could not be applied.
    """
    served: Decimal | None = _served_token_cost(result)
    if served == 0:
        # Free whatever the model's rates, and also when it has none.
        return "0"
    pricing: Any = getattr(getattr(client, "capabilities", None), "pricing", None)
    if pricing is None or getattr(pricing, "token_rates", None) is None:
        return None
    if served is not None:
        return str(served)
    if usage.input_tokens is None and usage.output_tokens is None:
        # The provider answered and did not say what it counted. Priced as
        # zero tokens, that would read as free.
        return None

    cached: int = usage.cached_input_tokens or 0
    # OpenAI's cache writes (library 4.17.0) are counted inside input_tokens,
    # unlike Anthropic's 5m and 1h writes, so they come out of the remainder.
    write_30m: int = getattr(usage, "cache_write_30m_tokens", None) or 0
    write_12h: int = getattr(usage, "cache_write_12h_tokens", None) or 0
    non_cached: int = max((usage.input_tokens or 0) - cached - write_30m - write_12h, 0)
    # Writing to a cache costs more than ordinary input, not less: a five-minute
    # cache bills above the input rate and a one-hour cache further above it.
    # Omitting these understates a caching caller's bill by orders of magnitude,
    # so they are priced rather than dropped.
    write_5m: int = getattr(usage, "cache_write_5m_tokens", None) or 0
    write_1h: int = getattr(usage, "cache_write_1h_tokens", None) or 0
    # Two Gemini models price audio apart. Both counts are shares of the
    # ones above, so each is given for the part it belongs to.
    cached_audio: int = (
        _count_or_none(getattr(usage, "cached_audio_input_tokens", None)) or 0
    )
    audio: int = _count_or_none(getattr(usage, "audio_input_tokens", None)) or 0
    try:
        cost: Decimal = pricing.compute_token_cost(
            input_tokens=non_cached,
            output_tokens=usage.output_tokens or 0,
            cached_input_tokens=cached,
            cache_write_5m_tokens=write_5m,
            cache_write_1h_tokens=write_1h,
            cache_write_30m_tokens=write_30m,
            cache_write_12h_tokens=write_12h,
            audio_input_tokens=max(audio - cached_audio, 0),
            cached_audio_input_tokens=cached_audio,
        )
    except (ArithmeticError, TypeError, ValueError):
        logger.warning("could not price a completed call; reporting no cost")
        return None
    return str(cost)


def _thinking_level(level: str | None) -> AIThinkingLevel | None:
    """Convert a request's thinking level into the library's enum.

    None means the request named no level, and the library then applies the
    deployment's `completions.thinking`. The schema already restricted the
    string to the library's six values, so the conversion cannot fail.
    """
    if level is None:
        return None
    return AIThinkingLevel(level)


def _provider_options(
    retry_policy: str | None,
    thinking: str | None = None,
    include_thinking: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Build the per-call provider options a request asked for.

    Every key named here is reserved by the library: every engine reads them
    for that call, and none is forwarded to the provider. `extra` is what
    `_call_options` allowed. `thinking_level` is the
    conversation and structured calls' form of the per-call level that a
    text prompt carries on its params object; `include_thinking` asks for
    the model's reasoning text where the provider returns it only on request.
    """
    options: dict[str, Any] = dict(extra or {})
    if retry_policy is not None:
        options["retry_policy"] = retry_policy
    if thinking is not None:
        options["thinking_level"] = thinking
    if include_thinking:
        options["include_thinking"] = True
    return options or None


def _call_options(client: Any, request: Any) -> dict[str, Any]:
    """A request's routing choices and provider settings, checked.

    Raises:
        HTTPException: 400 for one this call cannot take.
    """
    try:
        return {
            **checked_provider_settings(getattr(request, "provider_options", None)),
            **routing_options(
                client, request, streamed=getattr(request, "stream", False)
            ),
        }
    except CallOptionError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


async def _tier_client(client: Any, tier: str) -> Any:
    """The router's client for one tier, for a prompt call.

    The library's prompt call takes no `route` option; its documentation
    says to call the tier's own client. The tags are the ones the router
    puts on a call it routes, so the cost record names the tier here too.
    """
    # Built on first use, which can load a provider SDK.
    chosen: Any = await run_in_threadpool(client.for_tier, tier)
    push_observability_tags(
        {TAG_ROUTE_TIER: tier, TAG_ROUTE_METHOD: ROUTE_METHOD_OVERRIDE}
    )
    return chosen


def _pricing_client(
    client: Any, route: ServedRoute, scope: ProfileScope | None = None
) -> Any:
    """Return the client whose rates price a call served on `route`.

    A fallback client reports the primary's capabilities, pricing included,
    so a call a fallback served must be priced at a plain client for that
    fallback. The primary's own calls keep the client they were made on.
    Under a model profile the plain client is the profile's too: nothing a
    profile's call touches is built with the service's own key.
    """
    if not route.served_by_fallback and not route.routed:
        return client
    if scope is not None:
        return get_completions_client(route.engine, route.model, scope=scope)
    return get_completions_client(route.engine, route.model)


def may_fall_back(http_request: Request, requested: bool) -> bool:
    """Whether a call may move to the fallback chain when its model fails.

    Two credentials limit the model a call runs on, and both are checked
    against the model the call names: a run grant pins a priced model, so
    its spend limit can count every turn, and a user token's `models` list
    names what the user may run. A fallback would serve the call on a model
    neither check saw, so a call made with either stays on its model and
    fails instead. A user token with no `models` list allows any model, and
    keeps the request's choice.

    Args:
        http_request: The request, carrying its grant or user token.
        requested: The request's own `fallback` choice.
    """
    if not requested:
        return False
    if getattr(http_request.state, "run_grant", None) is not None:
        return False
    token: UserToken | None = getattr(http_request.state, "user_token", None)
    return token is None or token.models is None


def _client_for(
    scope: ProfileScope | None, engine: str, model: str | None, fallback: bool
) -> Any:
    """The completions client for a call, under its model profile when it has one."""
    if scope is None:
        return get_completions_client(engine, model, fallback=fallback)
    return get_completions_client(engine, model, fallback=fallback, scope=scope)


async def _profile_scope(
    http_request: HTTPConnection,
    engine: str | None,
    capability: str | None = None,
    model: str | None = None,
) -> ProfileScope | None:
    """Resolve the model profile a call runs under, if it names one.

    A run grant names its profile and the version it was issued with. An API
    key's request names one with `X-Model-Profile`, which the authenticator
    has already checked and put on the request. A user token names one too.
    With none of them, the call runs on the service's own keys, as it always
    has.

    The profile's id and the reference of the key the call's engine uses are
    added to the cost events of everything the call does. The reference
    names where the key is kept; it is never the key.

    A completions or embeddings call (no `capability`) made with a user token
    is checked against the token's model list first, and so is a voice call
    that names its engine. A caller that leaves out `model` is checked as
    asking for the engine's default, which only a bare engine in the list
    allows. A voice call that names no engine is not checked: it can reach
    only the one the deployment or the profile chose.

    Raises:
        HTTPException: 403 when the user token does not allow the model.
    """
    token: UserToken | None = getattr(http_request.state, "user_token", None)
    if (
        token is not None
        and capability in (None, "voice")
        and engine is not None
        and not token.allows_model(engine, model)
    ):
        requested: str = f"{engine}:{model}" if model else engine
        raise HTTPException(
            status_code=403,
            detail=(
                f"This user token does not allow {requested}; it allows "
                f"{', '.join(token.models or ())}."
            ),
        )
    grant: RunGrant | None = getattr(http_request.state, "run_grant", None)
    scope: ProfileScope | None = None
    if grant is not None:
        if grant.profile_id is not None:
            http_request.state.model_profile_id = grant.profile_id
            scope = await resolve_profile(
                http_request.app, grant.issuer, grant.profile_id, grant.profile_hash
            )
    else:
        profile_id: str | None = getattr(http_request.state, "model_profile_id", None)
        if profile_id is not None:
            scope = await resolve_profile(
                http_request.app, issuer_of(http_request), profile_id
            )
    if scope is None:
        return None
    http_request.state.profile_scope = scope
    tags: dict[str, str] = {"profile_id": scope.profile_id}
    if not engine and capability is not None:
        # Images and voice name no engine; the profile's document does.
        engine = scope.engine_for(capability, None)
    credential_ref: str | None = scope.credential_ref_for(engine)
    if credential_ref is not None:
        tags["credential_ref"] = credential_ref
    # Not reset: the request runs in its own task, whose context ends with
    # it, and a streamed response is still being produced after this returns.
    push_observability_tags(tags)
    return scope


def _tools(tools: list[Any] | None) -> list[AITool] | None:
    """Convert caller tool schemas into library tools.

    These are schemas describing tools the caller will run, never executable
    code, so nothing here is invoked by the service.
    """
    if not tools:
        return None
    return [
        AITool(
            name=tool.name,
            description=tool.description,
            input_schema=tool.input_schema,
            strict=tool.strict,
            defer_loading=tool.defer_loading,
        )
        for tool in tools
    ]


def _expand_conversation_tokens(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Replace conversation tokens in assistant messages with their content.

    The caller places each token where the turn actually occurred, because
    only they know where a new user message belongs relative to it. Appending
    the turn for them would put it after the new user message and reorder the
    conversation.

    Args:
        messages: Caller history, possibly containing assistant messages whose
            content is a conversation token.

    Returns:
        list[dict[str, Any]]: History with tokens decoded in place.

    Raises:
        InvalidConversationTokenError: When a token cannot be decoded.
    """
    expanded: list[dict[str, Any]] = []
    for message in messages:
        content: Any = message.get("content")
        is_token: bool = message.get(
            "role"
        ) == "assistant" and looks_like_conversation_token(content)
        if is_token:
            expanded.extend(replay_messages(message))
        else:
            expanded.append(message)
    return expanded


def _turn_token(client: Any, turn: Any, caller: str | None = None) -> str | None:
    """Encode a turn for replay, in the shape of the engine that served it.

    The engine's own `extend_messages_with_turn` knows its wire shape: a whole
    message for OpenAI, a parts entry for Gemini, content blocks for Claude.
    A fallback client sends it to the engine the turn's route stamp names.
    A model without tool-use support refuses that call, and its turn is
    carried as raw content instead.

    No token is issued while PII redaction covers output: the token would
    carry the model's unredacted turn to a caller whose `text` is redacted.

    Args:
        client: The pooled client that ran the turn.
        turn: The library's `AITurnResult`.
        caller: The label the turn is attributed to. A Claude sandbox id in
            the turn is sealed for this caller (sandbox_ids.py); with none,
            the id is left out.

    Returns:
        str | None: The token, or None when the turn carried no content or
            output is redacted.
    """
    if turn.raw_content is None or output_redaction_on():
        return None
    try:
        messages: list[dict[str, Any]] = client.extend_messages_with_turn([], turn)
    except AiProviderCapabilityUnsupportedError:
        return encode_conversation_token(turn.raw_content)
    return encode_turn_messages(
        seal_sandbox_ids(messages, caller)
        if caller is not None
        else without_sandbox_ids(messages)
    )


def _registry_entry(model: str) -> Any | None:
    """Find a model's registry entry without knowing its provider.

    The pricing registry keys on the provider vendor ("anthropic"), while
    callers select an engine ("claude"), and the library exposes no public
    engine-to-vendor mapping. Hardcoding one here would drift the first time
    the library adds an engine.

    Instead the registry's own key set is searched for the model name. Model
    names are provider-specific in practice, so a name identifies its entry.

    Args:
        model: Provider-reported model name.

    Returns:
        Any | None: The registry entry, or None when the model is not
            catalogued.
    """
    for provider, catalogued_model in DICT_MODEL_INFO:
        if catalogued_model == model:
            return get_model_info(provider, model)
    return None


async def _embed_batch(
    client: Any, inputs: list[str], input_type: str | None = None
) -> list[dict[str, Any]]:
    """Embed a batch with the library's async call.

    The batch call is used rather than one call per input: N single calls would
    multiply provider round trips and cost events for one request.

    From library 3.34.0 every embeddings engine has the async call. An engine
    without a native async client runs its sync call on a worker thread, so
    the event loop is never blocked. A capability error is a real refusal and
    reaches the caller; it is not retried.

    Args:
        client: Pooled embeddings client.
        inputs: Texts to embed.
        input_type: What the text is for, forwarded unchanged. Engines that do
            not distinguish query from document ignore it.

    Returns:
        list[dict[str, Any]]: One provider result per input.
    """
    return await client.agenerate_embeddings_batch(inputs, input_type=input_type)


# Keys providers use for the vector in an embeddings result.
_VECTOR_KEYS: tuple[str, ...] = ("embedding", "values", "vector")


def _vector_from(result: dict[str, Any]) -> list[float]:
    """Pull the vector out of a provider embeddings result.

    The library returns the provider's own dict, and providers disagree on the
    key. Reading several is what keeps this endpoint working across engines
    without a per-provider branch here.

    Args:
        result: One provider embeddings result.

    Returns:
        list[float]: The vector.

    Raises:
        HTTPException: 502 when no known key is present, since a silently empty
            vector would be worse than a clear failure.
    """
    for key in _VECTOR_KEYS:
        value = result.get(key)
        if isinstance(value, list):
            return [float(component) for component in value]
    raise HTTPException(
        status_code=502,
        detail=(
            f"Embeddings result carried no vector under any known key "
            f"({', '.join(_VECTOR_KEYS)}); keys present: "
            f"{', '.join(sorted(result)) or 'none'}."
        ),
    )


def _model_info(info: Any) -> ModelInfo:
    """Convert a registry entry into the response model.

    The description is the catalog's, so this route and `GET /v1/catalog`
    say the same thing about a model.
    """
    described: Any = described_models().get((info.provider, info.model))
    source: Any = getattr(described, "description_source", None)
    return ModelInfo(
        provider=info.provider,
        model=info.model,
        status=info.status.value,
        sunset_date=info.sunset_date.isoformat() if info.sunset_date else None,
        recommended_replacement=info.recommended_replacement,
        pricing=_model_pricing(info.pricing),
        description=getattr(described, "description", None) or None,
        description_source=getattr(source, "value", source),
        description_url=getattr(described, "description_url", None),
    )


def _model_pricing(pricing: Any) -> ModelPricing | None:
    """Convert registry pricing, keeping money values as strings.

    Decimal money cannot round-trip through binary floating point, so rates
    are serialized as strings rather than becoming 0.07499999999999999 in a
    field callers may use to compute cost.
    """
    if pricing is None:
        return None
    rates = pricing.token_rates
    return ModelPricing(
        unit=pricing.unit.value,
        currency=pricing.currency,
        effective_date=pricing.effective_date.isoformat(),
        source=pricing.source,
        confidence=pricing.confidence,
        token_rates=_token_rates(rates) if rates is not None else None,
        per_1m_characters_usd=_rate_str(pricing, "per_1m_characters_usd"),
        per_minute_usd=_rate_str(pricing, "per_minute_usd"),
        per_second_usd=_rate_str(pricing, "per_second_usd"),
        per_image_usd=_rate_str(pricing, "per_image_usd"),
        tiers=[
            PricingTier(
                label=tier.label,
                above_input_tokens=tier.above_input_tokens,
                token_rates=(
                    _token_rates(tier.token_rates)
                    if tier.token_rates is not None
                    else None
                ),
                per_unit_usd=_rate_str(tier, "per_unit_usd"),
            )
            for tier in pricing.tiers or []
        ],
        upcoming=(
            UpcomingRates(
                effective_date=pricing.upcoming.effective_date.isoformat(),
                token_rates=_token_rates(pricing.upcoming.token_rates),
            )
            if pricing.upcoming is not None
            else None
        ),
        notes=pricing.notes,
    )


def _token_rates(rates: Any) -> TokenRates:
    """Convert registry token rates, keeping money values as strings."""
    return TokenRates(
        input_per_1m=str(rates.input_per_1m),
        output_per_1m=(
            str(rates.output_per_1m) if rates.output_per_1m is not None else None
        ),
        cached_input_per_1m=(
            str(rates.cached_input_per_1m)
            if rates.cached_input_per_1m is not None
            else None
        ),
        cache_write_5m_per_1m=_rate_str(rates, "cache_write_5m_per_1m"),
        cache_write_1h_per_1m=_rate_str(rates, "cache_write_1h_per_1m"),
        cache_write_30m_per_1m=_rate_str(rates, "cache_write_30m_per_1m"),
        cache_write_12h_per_1m=_rate_str(rates, "cache_write_12h_per_1m"),
        audio_input_per_1m=_rate_str(rates, "audio_input_per_1m"),
        cached_audio_input_per_1m=_rate_str(rates, "cached_audio_input_per_1m"),
        reasoning_per_1m=_rate_str(rates, "reasoning_per_1m"),
    )


def _optional(**kwargs: Any) -> dict[str, Any]:
    """Drop None values so library defaults apply.

    asend_structured_output defaults max_response_tokens to 2048 rather than
    None, so passing None explicitly would override a working default with an
    invalid value.
    """
    return {key: value for key, value in kwargs.items() if value is not None}


def _not_implemented(endpoint: str) -> JSONResponse:
    """Uniform 501 body for scaffolded endpoints."""
    body = NotImplementedResponse(endpoint=endpoint)
    return JSONResponse(status_code=_NOT_IMPLEMENTED_STATUS, content=body.model_dump())


def _reject_unsupported_streaming_fields(request: CompletionRequest) -> None:
    """Reject streaming requests carrying fields the library cannot honor.

    Raises:
        HTTPException: 400 naming each unsupported field that was set.
    """
    offenders: list[str] = [
        field
        for field in _FIELDS_UNSUPPORTED_WHEN_STREAMING
        if getattr(request, field) is not None
    ]
    if not offenders:
        return
    raise HTTPException(
        status_code=400,
        detail=(
            f"{', '.join(offenders)} cannot be applied to a streaming completion: "
            f"the library's streaming call accepts only the prompt and a system "
            f"prompt. Drop the field, or set stream=false to use it."
        ),
    )


@router.post(
    "/completions",
    response_model=None,
    responses={
        200: {
            "model": CompletionResponse,
            "description": (
                "Buffered completion. With stream=true the response is instead "
                "text/event-stream carrying chunk events, then one terminal "
                "done or error event."
            ),
        },
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
    },
    summary="Text completion (buffered or SSE stream)",
)
async def completions(
    http_request: Request,
    request: CompletionRequest,
) -> CompletionResponse | StreamingResponse:
    """Generate a completion, buffered by default or streamed over SSE.

    Args:
        http_request: The incoming request, read for the caller's label so
            an attached artifact is looked up in that caller's own store.
        request: Engine selection, prompt, attachments, and generation options.

    Returns:
        CompletionResponse | StreamingResponse: The completion text, or an SSE
            stream when `stream` is true.
    """
    apply_request_tags(request.tags, request.purpose)
    apply_cache_mode(request.cache)
    require_text_within_limit(request)
    scope: ProfileScope | None = await _profile_scope(
        http_request, request.engine, model=request.model
    )
    client = _client_for(
        scope,
        request.engine,
        request.model,
        may_fall_back(http_request, request.fallback)
        and not pins_first_model(request.builtin_tools, profile=scope is not None),
    )
    options: dict[str, Any] = _call_options(client, request)
    if "route" in options:
        client = await _tier_client(client, options["route"])
    pin: str | None = options.get("model")
    # Checked against the model's specs before any provider call, so a tool
    # the deployment or the model refuses costs nothing.
    builtin_tools: tuple[AIBuiltinTool, ...] | None = requested_builtin_tools(
        request.builtin_tools,
        client,
        profile=scope is not None,
        one_shot=True,
        token=getattr(http_request.state, "user_token", None),
    )

    # A PDF or a text file goes on the conversation call, which takes them as
    # the library's neutral media parts; the prompt call takes images only.
    documents: list[tuple[bytes, str, str | None]] = _document_attachments(
        _caller_of(http_request), request
    )
    if builtin_tools and not documents:
        # Built-in tools go on the conversation call too, and images with
        # them, as the same neutral parts.
        documents = [
            (*_attachment_bytes(_caller_of(http_request), attachment), None)
            for attachment in request.attachments or []
        ]
    if documents or builtin_tools:
        return await _completion_as_turn(
            client, request, scope, documents, builtin_tools, pin
        )

    # Both call paths take the same parameters object, so attachments work on
    # a stream exactly as they do on a buffered call.
    params: AICompletionsPromptParamsBase | None = _prompt_params(
        _caller_of(http_request), request
    )

    # The prompt stream runs no output guardrail checks, so a deployment that
    # checks output serves a stream request buffered, checked, below.
    if request.stream and not output_checks_configured():
        _reject_unsupported_streaming_fields(request)
        chunks: Iterator[str] = client.send_prompt_streaming(
            request.prompt, other_params=params
        )
        return StreamingResponse(
            sse_from_sync_iterator(
                chunks,
                request.engine,
                request.model,
                # Which model served a stream is known only once it ends,
                # from the request cost scope the bridge opens around it.
                route=lambda report: served_route_of_report(
                    client, request.engine, request.model, report
                ),
            ),
            media_type=SSE_MEDIA_TYPE,
            headers=SSE_HEADERS,
        )

    # The envelope says which engine and model answered, which a chain fills
    # per call: a resting primary skipped without failing is reported too.
    result: AIPromptResult = await client.asend_prompt_with_result(
        request.prompt,
        system_prompt=request.system_prompt,
        max_response_tokens=request.max_response_tokens,
        request_timeout_seconds=request.request_timeout_seconds,
        other_params=params,
        **_optional(model=pin),
    )
    route: ServedRoute = served_route_of_result(
        client, request.engine, request.model, result
    )
    response: CompletionResponse = CompletionResponse(
        text=result.text,
        engine=route.engine,
        model=route.model,
        served_by_fallback=route.served_by_fallback,
        **{
            "usage": _usage(result.usage),
            "usd_cost": _usd_cost(
                _pricing_client(client, route, scope), result.usage, result
            ),
            **_cache_fields(result),
            **_guardrail_fields(result),
            **outcome_fields(result),
        },
    )
    if request.stream:
        # Asked to stream, served buffered so the output was checked.
        return StreamingResponse(
            _one_piece_completion(response),
            media_type=SSE_MEDIA_TYPE,
            headers=SSE_HEADERS,
        )
    return response


async def _one_piece_completion(response: CompletionResponse) -> AsyncIterator[str]:
    """A finished completion as the stream's events: its text, then `done`."""
    if response.text:
        yield format_sse(EVENT_CHUNK, {"text": response.text})
    yield format_sse(
        EVENT_DONE,
        {**response.model_dump(mode="json"), "chunks": int(bool(response.text))},
    )


@router.post(
    "/structured",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
    },
    summary="Schema-validated structured output",
)
async def structured(
    http_request: Request, request: StructuredRequest
) -> StructuredResponse:
    """Generate output validated against a caller-supplied JSON schema.

    Args:
        http_request: The incoming request, read for the model profile the
            call runs under, if it names one.
        request: Engine selection, prompt or messages, and the response schema.

    Returns:
        StructuredResponse: Parsed data with the finish reason and usage. Data
            is null on any finish reason other than `complete`.
    """
    apply_request_tags(request.tags, request.purpose)
    apply_cache_mode(request.cache)
    require_text_within_limit(request)
    if request.prompt is None and not request.messages:
        raise HTTPException(
            status_code=400,
            detail="Provide either prompt or messages.",
        )
    if request.builtin_tools:
        # Ignored, it would return an answer that never searched.
        raise HTTPException(
            status_code=400,
            detail=(
                "/v1/structured runs no built-in tools. Search with "
                "/v1/completions or /v1/conversations/turn, then pass the "
                "answer here."
            ),
        )

    scope: ProfileScope | None = await _profile_scope(
        http_request, request.engine, model=request.model
    )
    client = _client_for(
        scope,
        request.engine,
        request.model,
        may_fall_back(http_request, request.fallback),
    )
    options: dict[str, Any] = _call_options(client, request)
    try:
        # The library reads a sandbox id off an assistant message here too.
        messages: list[dict[str, Any]] | None = (
            verified_sandbox_ids(request.messages, _caller_of(http_request))
            if request.messages
            else request.messages
        )
        require_known_items(messages or [])
    except (SandboxIdError, HistoryItemError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    result = await client.asend_structured_output(
        request.prompt,
        response_schema=request.response_schema,
        system_prompt=request.system_prompt,
        messages=messages,
        **_optional(max_response_tokens=request.max_response_tokens),
        request_timeout_seconds=request.request_timeout_seconds,
        prompt_cache=_cache_hint(request.prompt_cache),
        provider_options=_provider_options(
            request.retry_policy, request.thinking, extra=options
        ),
        **_optional(temperature=request.temperature),
    )
    route: ServedRoute = served_route_of_result(
        client, request.engine, request.model, result
    )
    return StructuredResponse(
        data=result.data,
        **_temperature_field(result),
        finish_reason=result.finish_reason.value,
        **{
            "usage": _usage(result.usage),
            "usd_cost": _usd_cost(
                _pricing_client(client, route, scope), result.usage, result
            ),
            **_cache_fields(result),
            **_guardrail_fields(result),
            **outcome_fields(result),
        },
        raw_text=result.raw_text,
        engine=route.engine,
        model=route.model,
        served_by_fallback=route.served_by_fallback,
    )


@router.post(
    "/conversations/turn",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        402: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
    },
    summary="One stateless conversation turn, with optional tool schemas",
)
async def conversation_turn(
    http_request: Request,
    request: ConversationTurnRequest,
) -> ConversationTurnResponse:
    """Run one assistant turn; the caller owns history and tool execution.

    With a grant key, the run grant decides the engine and model, and the turn
    is refused with 402 once the run has spent its limit. The turn's cost is
    then added to the run's spend.

    Args:
        http_request: The HTTP request, carrying the run grant when a grant
            key authenticated it.
        request: System prompt, full history, optional tools, and the previous
            turn's opaque token.

    Returns:
        ConversationTurnResponse: The assistant turn, any tool calls the caller
            must execute, and the token to echo back next turn.
    """
    apply_request_tags(request.tags, request.purpose)
    apply_cache_mode(request.cache)
    require_text_within_limit(request)
    grant: RunGrant | None = getattr(http_request.state, "run_grant", None)
    engine: str | None = grant.engine if grant is not None else request.engine
    model: str | None = grant.model if grant is not None else request.model
    if engine is None:
        raise HTTPException(
            status_code=400, detail="engine is required unless a grant key is used."
        )

    caller: str = _caller_of(http_request)
    try:
        messages: list[dict[str, Any]] = verified_sandbox_ids(
            _expand_conversation_tokens(request.messages), caller
        )
        validate_tool_results(messages)
    except (
        InvalidConversationTokenError,
        InvalidToolResultError,
        SandboxIdError,
    ) as error:
        # Caller-fixable, and it must fail before the pool is touched so a bad
        # token or tool result costs no provider call.
        raise HTTPException(status_code=400, detail=str(error)) from error
    refuse_on_grant(request.builtin_tools, grant)

    store: RunGrantStore | None = None
    if grant is not None:
        store = run_grant_store(http_request.app)
        assert store is not None  # the authenticator found the grant in it
        spent: int = await store.spent_picodollars(grant.run_id)
        if spent >= grant.spend_limit_picodollars():
            raise RunGrantSpendLimitError(
                grant.run_id, picodollars_to_usd(spent), str(grant.spend_limit_usd)
            )

    scope: ProfileScope | None = await _profile_scope(http_request, engine, model=model)
    # A call checked against one model stays on it: see pins_first_model.
    client = _client_for(
        scope,
        engine,
        model,
        may_fall_back(http_request, request.fallback)
        and not pins_first_model(request.builtin_tools, profile=scope is not None),
    )
    options: dict[str, Any] = _call_options(client, request)
    builtin_tools: tuple[AIBuiltinTool, ...] | None = requested_builtin_tools(
        request.builtin_tools,
        client,
        profile=scope is not None,
        one_shot=False,
        token=getattr(http_request.state, "user_token", None),
    )
    # Neutral tool results take the shape of the engine that serves the turn.
    messages = shape_tool_results(client, messages)
    try:
        # After shaping: a result answering a tool search becomes an item.
        require_known_items(messages)
    except HistoryItemError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    call_kwargs: dict[str, Any] = {
        "tools": _tools(request.tools),
        "tool_choice": request.tool_choice,
        "max_response_tokens": request.max_response_tokens,
        "request_timeout_seconds": request.request_timeout_seconds,
        "prompt_cache": _cache_hint(request.prompt_cache),
        "provider_options": _provider_options(
            request.retry_policy, request.thinking, request.include_thinking, options
        ),
        **_optional(temperature=request.temperature),
    }
    if builtin_tools:
        call_kwargs["builtin_tools"] = builtin_tools
    # A grant's spend is recorded per turn, and a stream skips output
    # guardrail checks, so those requests take the buffered path below and
    # arrive as one piece.
    if request.stream and grant is None and not output_checks_configured():
        try:
            # An error before the first event (a refused request, a blocked
            # input) is raised here and answered as the buffered call's.
            events: AsyncIterator[Any] = await peek_first_event(
                client.asend_conversation_streaming(
                    request.system_prompt, messages, **call_kwargs
                )
            )
        except ValueError as error:
            if request.tool_choice is None or _FORCED_TOOL_CHOICE not in str(error):
                raise
            raise HTTPException(status_code=400, detail=str(error)) from error
        return StreamingResponse(
            _streamed_turn(client, scope, engine, model, request, events, caller),
            media_type=SSE_MEDIA_TYPE,
            headers=SSE_HEADERS,
        )
    try:
        turn = await _charged_on_failure(
            client.asend_conversation(request.system_prompt, messages, **call_kwargs),
            store,
            grant,
        )
    except ValueError as error:
        # Some models refuse any forced tool choice, and the library says so
        # with a plain ValueError before the network call. That is the
        # caller's to fix, not a 500. The match is on the library's wording
        # so an unrelated ValueError still surfaces as the failure it is.
        if request.tool_choice is None or _FORCED_TOOL_CHOICE not in str(error):
            raise
        raise HTTPException(status_code=400, detail=str(error)) from error
    route: ServedRoute = served_route_of_result(client, engine, model, turn)
    cost_fields: dict[str, Any] = _turn_cost_fields(client, route, scope, turn)
    run_spend: RunGrantSpend | None = None
    if grant is not None and store is not None:
        run_spend = await _record_run_spend(
            store, grant, _billed_usd(turn, cost_fields["usd_cost"])
        )
    response: ConversationTurnResponse = _turn_response(
        client, route, request, turn, cost_fields, caller, run_spend
    )
    if request.stream:
        # Asked to stream but served buffered: the same events, in one piece.
        return StreamingResponse(
            _one_piece_turn(response),
            media_type=SSE_MEDIA_TYPE,
            headers=SSE_HEADERS,
        )
    return response


def _turn_cost_fields(
    client: Any, route: ServedRoute, scope: ProfileScope | None, turn: Any
) -> dict[str, Any]:
    """A turn's `usd_cost`, its cache fields, and what its built-in tools did."""
    tool_fields: dict[str, Any] = builtin_tool_fields(turn)
    return {
        "usd_cost": with_builtin_fee(
            _usd_cost(_pricing_client(client, route, scope), turn.usage, turn),
            tool_fields,
        ),
        **_cache_fields(turn),
        **tool_fields,
    }


async def _one_piece_turn(response: ConversationTurnResponse) -> AsyncIterator[str]:
    """A finished turn as the stream's events: its text, then `done`."""
    if response.text:
        yield format_sse(EVENT_CHUNK, {"text": response.text})
    yield format_sse(EVENT_DONE, response.model_dump(mode="json"))


async def _streamed_turn(
    client: Any,
    scope: ProfileScope | None,
    engine: str,
    model: str | None,
    request: ConversationTurnRequest,
    events: AsyncIterator[Any],
    caller: str,
) -> AsyncIterator[str]:
    """One turn as SSE: `chunk` text pieces (and `thinking` pieces when
    asked for), then `done` with the same body a buffered turn returns.

    The status line is already sent when the turn fails, so a failure
    travels as one `error` event, as on the completions stream. A silent
    stretch sends an SSE keepalive comment; a client disconnect closes the
    provider stream.
    """
    chunk_count: int = 0
    # False until the turn is over: closed before then, it may go unmetered.
    finished: bool = False
    try:
        async for event in with_keepalive(events):
            if event is None:
                yield SSE_KEEPALIVE
                continue
            if event.text:
                chunk_count += 1
                yield format_sse(EVENT_CHUNK, {"text": event.text})
            elif event.thinking and request.include_thinking:
                yield format_sse(EVENT_THINKING, {"text": event.thinking})
            elif event.turn is not None:
                finished = True
                turn: Any = event.turn
                route: ServedRoute = served_route_of_result(client, engine, model, turn)
                response: ConversationTurnResponse = _turn_response(
                    client,
                    route,
                    request,
                    turn,
                    _turn_cost_fields(client, route, scope, turn),
                    caller,
                )
                yield format_sse(EVENT_DONE, response.model_dump(mode="json"))
    except AiGuardrailBlockedError as blocked:
        finished = True
        yield _guardrail_error_event(blocked, engine, chunk_count)
    except Exception as error:  # noqa: BLE001 - the status line is already sent
        finished = True
        logger.warning(
            "streamed turn failed after %s chunks: %s",
            chunk_count,
            type(error).__name__,
        )
        yield format_sse(
            EVENT_ERROR,
            {
                "error": stream_error_code(error),
                "detail": stream_error_detail(error, "The turn"),
                "engine": engine,
                "chunks_delivered": chunk_count,
                **failed_request_fields(error),
            },
        )
    finally:
        if not finished:
            log_closed_early("A streamed turn", engine, chunk_count)


def _turn_response(
    client: Any,
    route: ServedRoute,
    request: ConversationTurnRequest,
    turn: Any,
    cost_fields: dict[str, Any],
    caller: str,
    run_spend: RunGrantSpend | None = None,
) -> ConversationTurnResponse:
    """The turn route's response for a finished turn, buffered or streamed."""
    return ConversationTurnResponse(
        text=turn.text,
        tool_calls=[
            ToolCall(
                id=call.id,
                name=call.name,
                input=call.input,
                builtin_tool=_builtin_kind(call),
            )
            for call in turn.tool_calls
        ],
        finish_reason=turn.finish_reason.value,
        # Returned only when asked for: some engines fill it unasked, and it
        # can repeat the system prompt.
        thinking_text=(
            getattr(turn, "thinking_text", None) if request.include_thinking else None
        ),
        **_temperature_field(turn),
        **{
            "usage": _usage(turn.usage),
            **cost_fields,
            **_guardrail_fields(turn),
            **outcome_fields(turn),
            "guardrail_flagged_tool_calls": [
                str(call_id)
                for call_id in getattr(turn, "guardrail_flagged_tool_calls", None) or []
            ],
        },
        conversation_token=_turn_token(client, turn, caller),
        engine=route.engine,
        model=route.model,
        served_by_fallback=route.served_by_fallback,
        run_grant=run_spend,
    )


def _builtin_kind(call: Any) -> str | None:
    """The built-in tool kind a tool call is for, or None for the caller's own."""
    kind: Any = getattr(call, "builtin_tool", None)
    return kind if isinstance(kind, str) else None


def _billed_usd(result: Any, usd_cost: str | None) -> str | None:
    """What a turn cost the run: the library's request total when higher.

    usd_cost prices only the model that answered. The library's total also
    counts attempts it billed and discarded (a fallback after invalid
    output) and the router's classifier, all of which the run paid for.
    """
    if bool(getattr(result, "cache_hit", False)):
        return usd_cost
    total: Any = getattr(getattr(result, "cost", None), "total_usd", None)
    if total is None:
        return usd_cost
    if usd_cost is None or Decimal(str(total)) > Decimal(usd_cost):
        return str(total)
    return usd_cost


async def _charged_on_failure(
    call: Awaitable[Any], store: RunGrantStore | None, grant: RunGrant | None
) -> Any:
    """Await a grant turn's provider call; if it raises, charge the run first.

    A turn that fails after the provider billed it (a truncated tool call,
    an output guardrail block) still costs the run what the library metered.
    """
    try:
        return await call
    except BaseException as error:
        if store is not None and grant is not None:
            await store.charge_failed_turn(grant, error)
        raise


async def _record_run_spend(
    store: RunGrantStore, grant: RunGrant, usd_cost: str | None
) -> RunGrantSpend:
    """Add a turn's cost to its run and report the run's new total.

    The grant pins a priced model and its turns never fall back
    (`may_fall_back`), so every turn has a price. A turn without one would
    add nothing the service could count, so the log says so, since the run's
    total would then be lower than what it spent.
    """
    if usd_cost is None:
        logger.warning(
            "run %s: a turn had no price, so the run's spend leaves it out",
            grant.run_id,
        )
        total: int = await store.spent_picodollars(grant.run_id)
    else:
        total = await store.add_spend(grant, usd_to_picodollars(Decimal(usd_cost)))
    return RunGrantSpend(
        run_id=grant.run_id,
        spent_usd=picodollars_to_usd(total),
        spend_limit_usd=str(grant.spend_limit_usd),
        expires_at=grant.expires_at_iso(),
    )


@router.post(
    "/embeddings",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
    },
    summary="Embedding vectors for one or more inputs",
)
async def embeddings(
    http_request: Request, request: EmbeddingsRequest
) -> EmbeddingsResponse:
    """Embed one or more inputs.

    Args:
        request: Engine selection and the texts to embed.

    Returns:
        EmbeddingsResponse: One vector per input, index-paired to the inputs.
    """
    apply_request_tags(request.tags, request.purpose)
    apply_cache_mode(request.cache)
    if not request.inputs:
        raise HTTPException(status_code=400, detail="inputs must not be empty.")

    scope: ProfileScope | None = await _profile_scope(
        http_request, request.engine, model=request.model
    )
    client = get_embeddings_client(request.engine, request.model, scope=scope)
    with collected_records() as collected:
        results: list[dict[str, Any]] = await _embed_batch(
            client, request.inputs, request.input_type
        )

    vectors: list[EmbeddingVector] = [
        EmbeddingVector(index=index, embedding=_vector_from(result))
        for index, result in enumerate(results)
    ]
    return EmbeddingsResponse(
        vectors=vectors,
        engine=request.engine,
        model=request.model,
        dimensions=len(vectors[0].embedding) if vectors else None,
        **media_outcome_fields(collected),
    )


@router.post(
    "/embeddings/multimodal",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
    },
    summary="One embedding for text and media together",
)
async def embeddings_multimodal(
    http_request: Request, request: MultimodalEmbeddingRequest
) -> EmbeddingsResponse:
    """Embed text, images and other media as one input, giving one vector.

    The vector is in the same space as the model's text embeddings, so a text
    query finds it. The response cache does not hold these.
    """
    apply_request_tags(request.tags, request.purpose)
    require_text_within_limit(request)
    scope: ProfileScope | None = await _profile_scope(
        http_request, request.engine, model=request.model
    )
    client = get_embeddings_client(request.engine, request.model, scope=scope)
    caller: str = _caller_of(http_request)
    media: list[tuple[bytes, str]] = [
        await run_in_threadpool(_attachment_bytes, caller, attachment)
        for attachment in request.attachments or []
    ]
    try:
        params = AIEmbeddingsMultimodalParams(
            text=request.text,
            included_types=[_media_type(mime_type) for _, mime_type in media] or None,
            included_data=[blob for blob, _ in media] or None,
            included_mime_types=[mime_type for _, mime_type in media] or None,
        )
    except ValidationError as error:
        # The messages alone: the error's own text quotes the media.
        raise HTTPException(
            status_code=400,
            detail=" ".join(
                str(item["msg"]).removeprefix("Value error, ")
                for item in error.errors(include_input=False, include_url=False)
            ),
        ) from error
    with collected_records() as collected:
        result: dict[str, Any] = await client.agenerate_embeddings_multimodal(params)
    vector: list[float] = _vector_from(result)
    return EmbeddingsResponse(
        vectors=[EmbeddingVector(index=0, embedding=vector)],
        engine=request.engine,
        model=request.model,
        dimensions=len(vector),
        **media_outcome_fields(collected),
    )


def _media_type(mime_type: str) -> SupportedDataType:
    """The library's name for a kind of media, from its MIME type.

    Raises:
        HTTPException: 400 for a type no embeddings model reads.
    """
    for kind, prefixes in DICT_EMBEDDINGS_MEDIA_MIME_PREFIXES.items():
        if mime_type.lower().startswith(prefixes):
            return kind
    raise HTTPException(
        status_code=400,
        detail=f"{mime_type} cannot be embedded; send an image, video, audio or PDF.",
    )


@router.get(
    "/embeddings/capabilities",
    responses={400: {"model": ErrorResponse}, 401: {"model": ErrorResponse}},
    summary="What an embeddings model reads and returns",
)
async def embeddings_capabilities(
    http_request: Request, engine: str, model: str | None = None
) -> EmbeddingsCapabilitiesResponse:
    """Report an embeddings model's inputs, vector sizes and limits."""
    scope: ProfileScope | None = await _profile_scope(http_request, engine, model=model)
    # Building a client can call the provider.
    client = await run_in_threadpool(
        partial(get_embeddings_client, engine, model, scope=scope)
    )
    capabilities: AIEmbeddingsCapabilitiesBase = client.capabilities
    name: Any = getattr(client, "model_name", None)
    return EmbeddingsCapabilitiesResponse(
        engine=engine,
        model=name if isinstance(name, str) else model,
        supported_data_types=[kind.value for kind in capabilities.supported_data_types],
        pricing=_model_pricing(capabilities.pricing),
        **{
            field: getattr(capabilities, field)
            for field in (
                "default_dimensions",
                "min_dimensions",
                "max_dimensions",
                "recommended_dimensions",
                "max_input_tokens",
                "max_batch_size",
                "max_images_per_request",
                "max_video_seconds",
                "max_audio_seconds",
            )
        },
    )


@router.post(
    "/tokens/count",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
    },
    summary="Provider-side token count for a prompt",
)
async def token_count(
    http_request: Request, request: TokenCountRequest
) -> TokenCountResponse:
    """Count tokens in a prompt, as the provider counts them.

    `count_tokens` is synchronous and some providers make a network call for
    it, so it runs in the threadpool rather than blocking the event loop.

    Args:
        request: Engine selection and the prompt to measure.

    Returns:
        TokenCountResponse: The provider-side token count.
    """
    apply_request_tags(request.tags, request.purpose)
    scope: ProfileScope | None = await _profile_scope(
        http_request, request.engine, model=request.model
    )
    client = get_completions_client(request.engine, request.model, scope=scope)
    params: AICompletionsPromptParamsBase | None = _prompt_params(
        _caller_of(http_request), request
    )
    count: int = await run_in_threadpool(
        partial(client.count_tokens, request.prompt, **_optional(other_params=params))
    )
    return TokenCountResponse(
        token_count=count,
        engine=request.engine,
        model=request.model,
        request_id=request_id_of(),
    )


@router.get(
    "/models",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
    },
    summary="Catalogued models with capabilities, pricing, and lifecycle",
)
async def models(engine: str, model: str | None = None) -> ModelsResponse:
    """List an engine's models with their lifecycle and pricing, and what
    one of them can do.

    `engine` is required rather than optional. Listing every engine would mean
    constructing a client for each one on a single request, and client
    construction re-reads configuration and makes a network round trip on
    Gemini. One engine per call keeps the cost of this endpoint predictable.
    For the same reason `capabilities` describes one model, not each listed
    one: the library reports them per client.

    Args:
        engine: Engine token to list.
        model: The model `capabilities` describes; the engine's default when
            omitted.

    Returns:
        ModelsResponse: Provider-reported models, registry entries for
            lifecycle and pricing, and the one model's capabilities.
    """
    client = get_completions_client(engine, None)
    # list_completion_models talks to the provider, so it goes to the threadpool.
    names: list[str] = await run_in_threadpool(AIFactory.list_completion_models, client)

    catalog: list[ModelInfo] = []
    for name in names:
        info = _registry_entry(name)
        if info is not None:
            catalog.append(_model_info(info))
    # Building a client for a model can call the provider, so it is not
    # done on the event loop.
    described: Any = (
        client
        if model is None
        else await run_in_threadpool(get_completions_client, engine, model)
    )
    described_name: Any = getattr(described, "model_name", None)
    tools_engine: str | None = tool_engine(described)
    specs: dict[str, Any] = capability_specs(described, tools_engine)
    return ModelsResponse(
        engine=engine,
        models=names,
        catalog=catalog,
        model=described_name if isinstance(described_name, str) else model,
        capabilities=ModelCapabilities(
            builtin_tool_specs=specs,
            mcp_servers=sorted(mcp_servers()) if KIND_MCP in specs else [],
            file_search_stores=(
                file_search_store_names(tools_engine)
                if KIND_FILE_SEARCH in specs
                else []
            ),
            **_described_capabilities(getattr(described, "capabilities", None)),
        ),
    )


# The library's capability fields served under their own names.
_CAPABILITY_FIELDS: Final[tuple[str, ...]] = (
    "context_window_length",
    "reasoning",
    "accepts_conversation_images",
    "supports_streaming",
    "supports_tool_use",
    "supports_structured_output",
    "supports_token_counting",
    "supports_batch",
    "supports_prompt_cache_hint",
    "implicit_prompt_caching",
    "supports_data_residency_constraint",
)


def _described_capabilities(capabilities: Any) -> dict[str, Any]:
    """What the library says a completions model can do.

    `supports_async` is left out: it is how a program calls the library, not
    something a request can use. Prices are in the listed catalog entries.
    """
    if not isinstance(capabilities, AICompletionsCapabilitiesBase):
        return {}
    cutoff: Any = capabilities.knowledge_cutoff_date
    thinking: Any = capabilities.thinking
    return {
        **{name: getattr(capabilities, name) for name in _CAPABILITY_FIELDS},
        "knowledge_cutoff_date": cutoff.isoformat() if cutoff is not None else None,
        "thinking_levels": (
            [level.value for level in thinking.levels] if thinking is not None else None
        ),
        "supported_data_types": [
            kind.value for kind in capabilities.supported_data_types
        ],
    }


@router.get(
    "/catalog",
    response_model=CatalogResponse,
    responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
    },
    summary="Every engine and model the library supports, with lifecycle and prices",
)
async def catalog() -> Response:
    """List every engine and model the pinned library supports.

    This is what the library supports, not what this deployment allows. It
    ignores the allow and deny lists, the configured models, the provider
    keys, and which engines' packages are installed. `GET /v1/models` reports
    what one engine's provider offers this deployment now.

    It builds no client and calls no provider.
    `python -m ai_api_unified_http.catalog` prints the same document.

    Returns:
        CatalogResponse: The engines, the models with their lifecycle and the
            price of each use, and the two versions that produced them.
    """
    # The JSON the command prints, sent as it is.
    return Response(content=catalog_json(), media_type="application/json")


# --- Batch ------------------------------------------------------------------
#
# Batch trades latency for price: providers that offer it charge roughly half
# the interactive rate and return results in hours rather than seconds.
#
# `run_batch` is deliberately not exposed. It submits, polls, and blocks until
# the batch ends, which for an HTTP endpoint means holding a connection open
# for hours and losing everything if it drops. Submit, poll, and fetch are
# separate calls here, and the caller keeps the batch id — the same reason
# conversations are stateless.
#
# Every batch call needs a constructed client, and a batch lives inside one
# provider's account, so `engine` travels with the id on every request. The id
# alone does not say which provider holds it.
#
# Every caller's batches sit in that one account, so the id a caller gets is
# stamped for it (batch_ids.py), and status, results and cancel take only an
# id stamped for the caller asking.


def _opened_batch_id(caller: str, engine: str, batch_id: str) -> str:
    """The library's id inside a batch id this caller was issued.

    Raises:
        HTTPException: 503 when the service has no secret to check stamps
            with; 404 when the id was not issued to this caller for this
            engine, which is also the answer for a batch that does not exist.
    """
    try:
        return open_batch_id(caller, engine, batch_id)
    except BatchIdsNotConfiguredError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except BatchNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No batch {batch_id!r} for this caller on engine {engine!r}. "
                "Use the batch_id the submit call returned, with the same "
                "engine."
            ),
        ) from error


def _batch_job(
    job: Any, caller: str, engine: str, model: str | None
) -> BatchJobResponse:
    """Convert the library's job handle into the response model.

    The `batch_id` returned is the library's id stamped for this caller.
    """
    return BatchJobResponse(
        batch_id=stamp_batch_id(caller, engine, job.batch_id),
        provider_batch_id=job.provider_batch_id,
        status=job.status.value,
        request_count=job.request_count,
        succeeded_count=job.succeeded_count,
        errored_count=job.errored_count,
        canceled_count=job.canceled_count,
        expired_count=job.expired_count,
        processing_count=job.processing_count,
        submitted_at_utc=(
            job.submitted_at_utc.isoformat() if job.submitted_at_utc else None
        ),
        ended_at_utc=job.ended_at_utc.isoformat() if job.ended_at_utc else None,
        engine=engine,
        model=model,
        provider_model_name=getattr(job, "provider_model_name", None),
        thinking={
            str(custom_id): _thinking_resolution(resolution)
            for custom_id, resolution in (getattr(job, "thinking", None) or {}).items()
        },
        provider_metadata=_provider_metadata(job),
        request_id=request_id_of(),
    )


def _thinking_resolution(resolution: Any) -> dict[str, Any]:
    """A library thinking resolution as the response's fields."""
    applied: Any = resolution.applied
    return {
        "requested": resolution.requested.value,
        "applied": applied.value if applied is not None else None,
        "exact": resolution.exact,
        "reason": resolution.reason,
    }


def _provider_metadata(source: Any) -> dict[str, Any]:
    """What else a provider reported, safe to send as JSON.

    The library passes it on unread. A value JSON cannot carry becomes its
    text, and every string is cleaned of the service's own keys, since a
    provider can echo one.
    """
    metadata: Any = getattr(source, "provider_metadata", None)
    if not isinstance(metadata, dict) or not metadata:
        return {}
    return {str(key): _json_safe(value) for key, value in metadata.items()}


def _json_safe(value: Any) -> Any:
    """A value as JSON can carry it, with the service's secrets removed."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    return scrub_secrets(str(value))


@router.post(
    "/batches",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Submit a batch of prompts",
)
async def submit_batch(
    http_request: Request, request: BatchSubmitRequest
) -> BatchJobResponse:
    """Submit many prompts as one job and return its handle.

    Args:
        http_request: The request, for the caller the batch belongs to.
        request: Engine selection and the prompts to run.

    Returns:
        BatchJobResponse: The job handle. Poll it with GET /v1/batches/{id}.
            Its `batch_id` works only for this caller.

    Raises:
        HTTPException: 400 when the batch is empty or custom_ids collide, both
            of which the caller can fix without a provider round trip. 503
            when the service has no secret to stamp the batch id with, checked
            before anything is submitted.
    """
    apply_request_tags(request.tags, request.purpose)
    if not batch_ids_on():
        raise HTTPException(status_code=503, detail=str(BatchIdsNotConfiguredError()))
    if not request.requests:
        raise HTTPException(status_code=400, detail="requests must not be empty.")

    counts = Counter(item.custom_id for item in request.requests)
    duplicates: set[str] = {i for i, n in counts.items() if n > 1}
    if duplicates:
        # The library raises ValueError for this, which would surface as a 500.
        # Checking here makes it the 400 it is, and names the offenders.
        raise HTTPException(
            status_code=400,
            detail=(
                f"custom_id must be unique within a batch; repeated: "
                f"{', '.join(sorted(duplicates))}."
            ),
        )

    client = get_completions_client(request.engine, request.model)
    items = [
        AIBatchRequestItem(
            custom_id=item.custom_id,
            prompt=item.prompt,
            system_prompt=item.system_prompt,
            max_response_tokens=item.max_response_tokens,
            prompt_cache=_cache_hint(item.prompt_cache),
            thinking=_thinking_level(item.thinking),
        )
        for item in request.requests
    ]
    job = await run_in_threadpool(client.submit_batch, items)
    return _batch_job(job, _caller_of(http_request), request.engine, request.model)


@router.get(
    "/batches/{batch_id}",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Status of a submitted batch",
)
async def get_batch(
    http_request: Request, batch_id: str, engine: str, model: str | None = None
) -> BatchJobResponse:
    """Report a batch's current status and counts.

    Args:
        http_request: The request, for the caller asking.
        batch_id: Handle returned by the submit call.
        engine: Engine that holds the batch. Required, because the id alone
            does not identify which provider account it lives in.
        model: Model the batch was submitted against, when it was not default.

    Returns:
        BatchJobResponse: Refreshed status and counts.
    """
    caller: str = _caller_of(http_request)
    library_id: str = _opened_batch_id(caller, engine, batch_id)
    client = get_completions_client(engine, model)
    job = await run_in_threadpool(client.get_batch, library_id)
    return _batch_job(job, caller, engine, model)


@router.get(
    "/batches/{batch_id}/results",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Results of an ended batch",
)
async def get_batch_results(
    http_request: Request, batch_id: str, engine: str, model: str | None = None
) -> BatchResultsResponse:
    """Return every result for a batch that has ended.

    Correlate results to requests by `custom_id`; providers return them in
    their own order.

    The results carry each request's tokens, so this is where the batch's
    cost is known and recorded. The record is written again on every fetch;
    the cost rollup counts a batch once (cost_rollup.py).

    Args:
        http_request: The request, for the caller asking.
        batch_id: Handle returned by the submit call.
        engine: Engine that holds the batch.
        model: Model the batch was submitted against, when it was not default.

    Returns:
        BatchResultsResponse: One entry per request, in provider order, and
            the batch's cost.
    """
    library_id: str = _opened_batch_id(_caller_of(http_request), engine, batch_id)
    name_batch(batch_id)
    client = get_completions_client(engine, model)
    with collected_records() as collected:
        items = await run_in_threadpool(client.get_batch_results, library_id)
    return BatchResultsResponse(
        batch_id=batch_id,
        results=[
            BatchResultItem(
                custom_id=item.custom_id,
                status=item.status.value,
                text=item.text,
                error_message=(
                    scrub_secrets(item.error_message) if item.error_message else None
                ),
                usage=TokenUsage(
                    input_tokens=item.provider_prompt_tokens,
                    output_tokens=item.provider_completion_tokens,
                    cached_input_tokens=getattr(
                        item, "provider_cached_input_tokens", None
                    ),
                    cache_write_5m_tokens=getattr(
                        item, "provider_cache_write_5m_tokens", None
                    ),
                    cache_write_1h_tokens=getattr(
                        item, "provider_cache_write_1h_tokens", None
                    ),
                    cache_write_30m_tokens=getattr(
                        item, "provider_cache_write_30m_tokens", None
                    ),
                    cache_write_12h_tokens=getattr(
                        item, "provider_cache_write_12h_tokens", None
                    ),
                ),
                uncharged=getattr(item, "uncharged", False) is True,
                provider_reported_model=getattr(item, "provider_reported_model", None),
                builtin_tool_uses=dict(getattr(item, "builtin_tool_uses", None) or {}),
                provider_metadata=_provider_metadata(item),
            )
            for item in items
        ],
        engine=engine,
        model=model,
        **media_outcome_fields(collected),
    )


@router.post(
    "/batches/{batch_id}/cancel",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Cancel an in-progress batch",
)
async def cancel_batch(
    http_request: Request, batch_id: str, engine: str, model: str | None = None
) -> BatchJobResponse:
    """Ask the provider to cancel a batch.

    Cancellation is a request, not a guarantee: items already processed stay
    processed and stay billed, which is why the response carries the counts.

    Args:
        http_request: The request, for the caller asking.
        batch_id: Handle returned by the submit call.
        engine: Engine that holds the batch.
        model: Model the batch was submitted against, when it was not default.

    Returns:
        BatchJobResponse: The job in its canceling or canceled state.
    """
    caller: str = _caller_of(http_request)
    library_id: str = _opened_batch_id(caller, engine, batch_id)
    client = get_completions_client(engine, model)
    job = await run_in_threadpool(client.cancel_batch, library_id)
    return _batch_job(job, caller, engine, model)


# --- Generated media ---------------------------------------------------------
#
# Images and video both produce bytes too large to sit in a JSON body, so the
# generating call returns a manifest and the bytes are fetched separately from
# /v1/artifacts/{id}/content. That split is what makes a progress bar possible:
# the fetch sends Content-Length, and a client draws its bar from bytes read
# against that. It is also what makes a failed transfer cheap, since the fetch
# honours Range and generation has already been paid for.
#
# Images are generated inline because they take seconds. Video takes minutes,
# which is longer than a request should live, so it becomes a job and progress
# is published rather than measured — there are no bytes yet to measure.


def _caller_of(request: Request) -> str:
    """Return the label artifacts are stored under for this request.

    Falls back to a shared bucket only when authentication is disabled, which
    is local development. In a deployment every request carries a label, so one
    caller's artifacts are never reachable with another caller's key. A user
    token's artifacts are the user's, so two users of one application cannot
    read each other's.
    """
    token: Any = getattr(request.state, "user_token", None)
    if token is not None:
        return token.caller
    return getattr(request.state, "api_key_label", "anonymous")


def _artifact_ref(record: ArtifactRecord) -> ArtifactRef:
    """Convert a stored artifact into the reference a caller fetches with."""
    return ArtifactRef(
        artifact_id=record.artifact_id,
        mime_type=record.mime_type,
        size_bytes=record.size_bytes,
        kind=record.kind,
        url_path=f"/v1/artifacts/{record.artifact_id}/content",
        width=record.width,
        height=record.height,
        duration_seconds=record.duration_seconds,
        fps=record.fps,
        has_audio=record.has_audio,
    )


def _image_reference(
    caller: str, attachment: Attachment | None
) -> AIMediaReference | None:
    """An image a video request sent, as the library takes one.

    Always the bytes: the library's reference can also name a file or an
    address, which would be read with this service's access.

    Raises:
        HTTPException: 400 when it is not an image, or cannot be read; 404
            for an artifact that is not the caller's.
    """
    if attachment is None:
        return None
    blob, mime_type = _attachment_bytes(caller, attachment)
    if not mime_type.lower().startswith("image/"):
        raise HTTPException(
            status_code=400, detail=f"{mime_type} was sent where an image is needed."
        )
    return AIMediaReference(bytes_data=blob, mime_type=mime_type)


def _job_response(record: JobRecord, refs: list[ArtifactRef]) -> JobResponse:
    """Convert a stored job record into its response shape."""
    return JobResponse(
        job_id=record.job_id,
        status=record.status,
        percent=record.percent,
        estimated=record.estimated,
        artifacts=refs,
        error=scrub_secrets(record.error) if record.error else None,
        engine=record.engine,
        model=record.model,
        # The job's own request, not the one reading it.
        **{**(record.outcome or {}), "request_id": record.request_id},
    )


def _image_mime_type(blob: bytes) -> str | None:
    """The image type the bytes are, read from their signature, or None.

    A model may answer in a format other than the one asked for: Gemini's
    image models ignore `image_format` and return PNG or JPEG. The stored
    artifact is labelled with what it is, so a client that trusts its
    Content-Type can decode it.
    """
    if blob.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if blob.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if blob[:4] == b"RIFF" and blob[8:12] == b"WEBP":
        return "image/webp"
    if blob[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return None


@router.post(
    "/images",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Generate images and store them for streaming",
)
async def images(request: Request, body: ImageRequest) -> ImageResponse:
    """Generate images, store each one, and return references to fetch them.

    The bytes are not inlined. Base64 in a JSON body would inflate them by a
    third and cap the response at what a single buffer can hold, and it would
    give a caller no way to show progress or resume a failed transfer.

    Args:
        request: The incoming request, read for the caller's label.
        body: Prompt and image properties.

    Returns:
        ImageResponse: One reference per generated image.
    """
    apply_request_tags(body.tags, body.purpose)
    scope: ProfileScope | None = await _profile_scope(request, None, "images")
    client = get_images_client(body.model, scope=scope)
    try:
        properties: AIBaseImageProperties = image_properties(
            client,
            {
                "width": body.width,
                "height": body.height,
                "format": body.image_format,
                "quality": body.quality,
                "background": body.background,
                "num_images": body.num_images,
            },
            {
                "aspect_ratio": body.aspect_ratio,
                "person_generation": body.person_generation,
            },
        )
    except MediaOptionError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    # Generation blocks and is the slow part of this call, so it runs on a
    # worker thread rather than on the event loop.
    with collected_records() as collected:
        blobs: list[bytes] = await run_in_threadpool(
            client.generate_images, body.prompt, properties
        )

    caller: str = _caller_of(request)
    requested: str = _IMAGE_MIME_TYPES.get(
        body.image_format.lower(), "application/octet-stream"
    )
    refs: list[ArtifactRef] = []
    for blob in blobs:
        stored = await run_in_threadpool(
            partial(
                store_artifact,
                caller,
                blob,
                mime_type=_image_mime_type(blob) or requested,
                kind="image",
                model=body.model,
            )
        )
        refs.append(_artifact_ref(stored))
    return ImageResponse(
        artifacts=refs, model=body.model, **media_outcome_fields(collected)
    )


@router.post(
    "/videos",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Start a video generation and return its job handle",
)
async def create_video(request: Request, body: VideoRequest) -> JobResponse:
    """Begin generating a video and return immediately with a job handle.

    Poll `/v1/videos/{job_id}` for status, or subscribe to
    `/v1/videos/{job_id}/events` for progress as it changes.

    Args:
        request: The incoming request, read for the caller's label.
        body: Prompt and video properties.

    Returns:
        JobResponse: The job, queued.
    """
    apply_request_tags(body.tags, body.purpose)
    require_text_within_limit(body)
    scope: ProfileScope | None = await _profile_scope(request, body.engine, "videos")
    client = get_video_client(body.engine, body.model, scope=scope)
    caller: str = _caller_of(request)
    references: list[AIMediaReference | None] = [
        await run_in_threadpool(_image_reference, caller, one)
        for one in body.reference_images or []
    ]
    try:
        properties: AIBaseVideoProperties = video_properties(
            client,
            {
                "duration_seconds": body.duration_seconds,
                "aspect_ratio": body.aspect_ratio,
                "resolution": body.resolution,
                "fps": body.fps,
                "seed": body.seed,
                "output_format": body.output_format,
                "download_outputs": True,
                "num_videos": body.num_videos,
                "image": await run_in_threadpool(_image_reference, caller, body.image),
                "last_frame_image": await run_in_threadpool(
                    _image_reference, caller, body.last_frame_image
                ),
                "reference_images": references or None,
                "negative_prompt": body.negative_prompt,
                "person_generation": body.person_generation,
                "generate_audio": body.generate_audio,
                "enhance_prompt": body.enhance_prompt,
                "compression_quality": body.compression_quality,
            },
        )
    except MediaOptionError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    record = JobRecord(
        job_id=new_id(),
        status="queued",
        engine=body.engine,
        model=body.model,
        request_id=current_request_id(),
    )
    await run_in_threadpool(partial(write_job, caller, record))

    # The generation outlives this request, so it is handed to a worker thread
    # rather than awaited. On Cloud Run this needs CPU allocated outside
    # request processing; see the README. The thread runs in a copy of the
    # request's context, so the job's cost events name the caller, team and
    # project, as every other call's do; the loop's executor copies nothing.
    context: contextvars.Context = contextvars.copy_context()
    asyncio.get_running_loop().run_in_executor(
        None,
        context.run,
        run_video_job,
        caller,
        record,
        client,
        body.prompt,
        properties,
    )
    return _job_response(record, [])


@router.get(
    "/videos/{job_id}",
    responses={401: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
    summary="Video job status and progress",
)
async def video_job(request: Request, job_id: str) -> JobResponse:
    """Report a video job's progress and, once ready, its artifacts.

    Args:
        request: The incoming request, read for the caller's label.
        job_id: Handle returned when the job was created.

    Returns:
        JobResponse: Current status, percent, and any artifacts.
    """
    caller: str = _caller_of(request)
    try:
        record: JobRecord = await run_in_threadpool(read_job, caller, job_id)
    except ArtifactNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return _job_response(record, await _refs_for(caller, record))


@router.get(
    "/videos/{job_id}/events",
    responses={401: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
    summary="Progress events for a video job (SSE)",
)
async def video_job_events(request: Request, job_id: str) -> StreamingResponse:
    """Stream a job's progress as it changes, until it finishes.

    Progress during generation cannot be measured by the client, because no
    bytes exist yet. It is published here instead, and each event says whether
    the figure was reported by the provider or estimated from elapsed time.

    Once the job is ready the caller fetches the artifact, and progress for
    *that* phase needs nothing from the service beyond `Content-Length`.

    Args:
        request: The incoming request, read for the caller's label.
        job_id: Handle returned when the job was created.

    Returns:
        StreamingResponse: `text/event-stream` of progress events.
    """
    caller: str = _caller_of(request)
    try:
        await run_in_threadpool(read_job, caller, job_id)
    except ArtifactNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error

    return StreamingResponse(
        sse_job_progress(caller, job_id),
        media_type=SSE_MEDIA_TYPE,
        headers=SSE_HEADERS,
    )


@router.get(
    "/artifacts/{artifact_id}/content",
    response_class=StreamingResponse,
    responses={401: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
    summary="Stream a generated artifact's bytes",
)
async def artifact_content(request: Request, artifact_id: str) -> Response:
    """Stream a stored artifact, with a length and resumable ranges.

    `Content-Length` is always sent, which is the whole basis of a client-side
    progress bar. `Range` is honoured, so a transfer that fails partway resumes
    rather than starting over — generation was already paid for.

    Args:
        request: The incoming request, read for the caller's label and Range.
        artifact_id: The artifact to fetch.

    Returns:
        Response: 200 with the whole artifact, or 206 with the requested range.
    """
    caller: str = _caller_of(request)
    try:
        record: ArtifactRecord = await run_in_threadpool(
            read_record, caller, artifact_id
        )
    except ArtifactNotFoundError as error:
        return not_found(str(error))
    return artifact_response(request, caller, record)


async def _refs_for(caller: str, record: JobRecord) -> list[ArtifactRef]:
    """Resolve a job's artifact ids into references, skipping any now gone."""
    refs: list[ArtifactRef] = []
    for artifact_id in record.artifact_ids:
        try:
            stored = await run_in_threadpool(read_record, caller, artifact_id)
        except ArtifactNotFoundError:
            continue
        refs.append(_artifact_ref(stored))
    return refs


# --- Voice -------------------------------------------------------------------
#
# Speech output is bytes, so it takes the same shape generated images do: the
# clip is stored and the response carries a reference, which is fetched with a
# progress bar and a resumable range.
#
# The stream routes send the audio as the engine makes it instead, as
# server-sent events (speech_streaming.py), and store nothing.
#
# The catalogue exists because engines, and one engine's models, differ in
# ways a caller cannot guess: emotion control, speech to text, audio sent as
# it is made, several speakers. Those answers come from the library's own
# published capabilities rather than from a table here, so a deployment that
# switches engines reports the truth without a code change.


def _each_voice_first(voices: list[Any]) -> list[Any]:
    """Order a voice list so that every voice comes before any repeat.

    Google lists each of its voices once per locale, all of one voice's
    locales together, so the first page held three voices of thirty.

    Args:
        voices: The library's voice selections, in its order.

    Returns:
        list[Any]: The same entries: each voice's first, in the library's
            order, then each voice's second, and so on.
    """
    seen: Counter[str] = Counter()
    ranks: list[int] = []
    for voice in voices:
        voice_id: str = getattr(voice, "voice_id", "")
        ranks.append(seen[voice_id])
        seen[voice_id] += 1
    order: list[int] = sorted(range(len(voices)), key=ranks.__getitem__)
    return [voices[index] for index in order]


def _voice_info(voice: Any) -> VoiceInfo:
    """Convert a library voice selection into the response model."""
    return VoiceInfo(
        voice_id=getattr(voice, "voice_id", ""),
        voice_name=getattr(voice, "voice_name", None),
        language=getattr(voice, "language", None),
        accent=getattr(voice, "accent", None),
        locale=getattr(voice, "locale", None),
        gender=getattr(voice, "gender", None),
    )


def _voice_capabilities(capabilities: Any) -> VoiceCapabilities:
    """Convert a library voice capabilities object into the response model."""
    formats: Any = getattr(capabilities, "supported_audio_formats", None)
    chunk_format: Any = getattr(capabilities, "audio_chunk_format", None)
    return VoiceCapabilities(
        supports_ssml=getattr(capabilities, "supports_ssml", None),
        supports_streaming=getattr(capabilities, "supports_streaming", None),
        supports_audio_chunks=getattr(capabilities, "supports_audio_chunks", None),
        audio_chunk_format=(
            _audio_format_info(chunk_format) if chunk_format is not None else None
        ),
        supports_multi_speaker=getattr(capabilities, "supports_multi_speaker", None),
        max_speakers=getattr(capabilities, "max_speakers", None),
        supports_speech_to_text=getattr(capabilities, "supports_speech_to_text", None),
        supports_emotion_control=getattr(
            capabilities, "supports_emotion_control", None
        ),
        supports_word_timestamps=getattr(
            capabilities, "supports_word_timestamps", None
        ),
        min_speaking_rate=getattr(capabilities, "min_speaking_rate", None),
        max_speaking_rate=getattr(capabilities, "max_speaking_rate", None),
        supported_languages=_listed(capabilities, "supported_languages"),
        supported_locales=_listed(capabilities, "supported_locales"),
        supported_audio_formats=(
            [_audio_format_info(audio_format) for audio_format in formats]
            if isinstance(formats, list)
            else None
        ),
        supports_custom_voice=getattr(capabilities, "supports_custom_voice", None),
        supports_prosody_settings=getattr(
            capabilities, "supports_prosody_settings", None
        ),
        supports_viseme_events=getattr(capabilities, "supports_viseme_events", None),
        supports_batch_synthesis=getattr(
            capabilities, "supports_batch_synthesis", None
        ),
        supports_pronunciation_lexicon=getattr(
            capabilities, "supports_pronunciation_lexicon", None
        ),
        supports_audio_profiles=getattr(capabilities, "supports_audio_profiles", None),
    )


def _listed(capabilities: Any, name: str) -> list[str] | None:
    """A list of codes the engine gives; None when it gives no list."""
    values: Any = getattr(capabilities, name, None)
    return [str(value) for value in values] if isinstance(values, list) else None


def _voice_model_info(model: Any) -> VoiceModelInfo:
    """Convert a library speech model into the response model."""
    name: str = str(getattr(model, "name", ""))
    entry: Any | None = _registry_entry(name)
    return VoiceModelInfo(
        name=name,
        display_name=getattr(model, "display_name", None),
        description=getattr(model, "description", None),
        is_default=bool(getattr(model, "is_default", False)),
        pricing=_model_pricing(entry.pricing) if entry is not None else None,
        capabilities=_voice_capabilities(getattr(model, "capabilities", None)),
    )


def _speech_model_name(client: Any) -> str | None:
    """The name of the model a voice client speaks with, if it reports one."""
    name: Any = getattr(getattr(client, "selected_model", None), "name", None)
    return name if isinstance(name, str) and name else None


def _speech_capabilities(client: Any) -> Any:
    """What the client's own model supports.

    From library 4.13.0 each model reports its own; a model that reports
    nothing falls back to what the engine reports for all of them.
    """
    model_capabilities: Any = getattr(
        getattr(client, "selected_model", None), "capabilities", None
    )
    if model_capabilities is not None:
        return model_capabilities
    return getattr(client, "common_vendor_capabilities", None)


def _speaker(client: Any) -> str:
    """The engine and model a voice client speaks with, for a message."""
    engine: str = str(getattr(client, "engine", "") or "configured")
    model: str | None = _speech_model_name(client)
    if model is None:
        return f"The {engine} voice engine"
    return f"The {engine} speech model {model}"


def _default_speech_model(
    client: Any, scope: ProfileScope | None, engine: str | None = None
) -> str | None:
    """The model a speech request that names none gets.

    That is `voice.model` or the engine's default, which only the default
    client knows. When it cannot be built, the engine's flagged default.
    """
    try:
        return _speech_model_name(get_voice_client(None, engine=engine, scope=scope))
    except Exception:  # noqa: BLE001 - the catalog of a named model still answers
        for model in getattr(client, "list_models_capabilities", None) or []:
            if getattr(model, "is_default", False):
                return str(getattr(model, "name", "")) or None
        return None


def _voice_client(
    model: str | None, scope: ProfileScope | None, engine: str | None = None
) -> Any:
    """The pooled voice client for a model, with a denied model refused as 403.

    Raises:
        HTTPException: 403 when the allow/deny lists refuse the model.
    """
    try:
        return get_voice_client(model, engine=engine, scope=scope)
    except Exception as error:
        denied: Any = model_denial(error)
        if denied is None:
            raise
        raise HTTPException(status_code=403, detail=str(denied)) from error


def _audio_format_info(audio_format: Any) -> AudioFormatInfo:
    """Convert a library audio format into the response model."""
    return AudioFormatInfo(
        key=getattr(audio_format, "key", ""),
        description=getattr(audio_format, "description", None),
        file_extension=getattr(audio_format, "file_extension", None),
        sample_rate_hz=getattr(audio_format, "sample_rate_hz", None),
    )


def _resolve_voice(client: Any, voice_id: str | None, speaker: str) -> Any:
    """Find the requested voice, or fall back to the engine's default.

    The client's voices are its model's: on `openai` the Realtime models and
    the older ones offer different voices.

    Raises:
        HTTPException: 400 when the id names no voice this model has, listing
            where to find the ones it does.
    """
    if voice_id is None:
        return getattr(client, "selected_voice", None)
    for voice in getattr(client, "list_available_voices", None) or []:
        if getattr(voice, "voice_id", None) == voice_id:
            return voice
    raise HTTPException(
        status_code=400,
        detail=(
            f"voice_id {voice_id!r} is not offered by {speaker[0].lower()}"
            f"{speaker[1:]}. GET /v1/voices?model=<name> lists each model's."
        ),
    )


def _resolve_audio_format(client: Any, key: str | None, speaker: str) -> Any:
    """Find the requested output format, or fall back to the default.

    The client's formats are its model's: on `openai` a Realtime model offers
    only WAV where ffmpeg is missing.
    """
    if key is None:
        return getattr(client, "default_audio_format", None)
    for audio_format in getattr(client, "list_output_formats", None) or []:
        if getattr(audio_format, "key", None) == key:
            return audio_format
    raise HTTPException(
        status_code=400,
        detail=(
            f"audio_format {key!r} is not produced by {speaker[0].lower()}"
            f"{speaker[1:]}. GET /v1/voices?model=<name> lists each model's."
        ),
    )


def _check_speaking_rate(capabilities: Any, speaker: str, rate: float) -> None:
    """Refuse a speaking rate outside the model's own range.

    Library 4.14.0 gives the OpenAI Realtime models 0.25 to 1.5, under the
    request's own 4.0 ceiling, and its refusal is a plain ValueError that
    would reach the caller as a 500.

    Raises:
        HTTPException: 400 naming the model's range.
    """
    low: Any = getattr(capabilities, "min_speaking_rate", None)
    high: Any = getattr(capabilities, "max_speaking_rate", None)
    too_low: bool = isinstance(low, (int, float)) and rate < low
    too_high: bool = isinstance(high, (int, float)) and rate > high
    if too_low or too_high:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{speaker} takes a speaking_rate from {low} to {high}, not "
                f"{rate}. GET /v1/voices reports each model's range."
            ),
        )


def _check_text(text: str) -> None:
    """Refuse blank text.

    The library refuses it with a plain ValueError, which would reach the
    caller as a 500.

    Raises:
        HTTPException: 400 when there is nothing to speak.
    """
    if not text.strip():
        raise HTTPException(
            status_code=400, detail="text is blank: there is nothing to speak."
        )


def _check_emotion_control(
    capabilities: Any, speaker: str, emotion_prompt: str | None
) -> None:
    """Refuse a delivery instruction the model would drop.

    The model publishes the answer, and a request it cannot honor would
    otherwise be synthesized and billed without the instruction.

    Raises:
        HTTPException: 400 when the model reports no emotion control.
    """
    if emotion_prompt and not getattr(capabilities, "supports_emotion_control", False):
        raise HTTPException(
            status_code=400,
            detail=(
                f"{speaker} reports no emotion control, so emotion_prompt "
                f"cannot be honoured. GET /v1/voices reports what each model "
                f"supports."
            ),
        )


def _check_default(client: Any, what: str, value: Any) -> None:
    """Refuse a request that needs a default the engine does not publish.

    The library's base class defaults the voice and the format to None and
    every concrete provider requires them, so saying so beats a TypeError
    from inside the provider.

    Raises:
        HTTPException: 503 when `value` is None.
    """
    if value is None:
        raise HTTPException(
            status_code=503,
            detail=(
                f"The {getattr(client, 'engine', 'configured')} voice engine "
                f"offers no default {what}. Name one explicitly; "
                f"GET /v1/voices lists what it has."
            ),
        )


def _check_audio_chunks(capabilities: Any, speaker: str) -> AudioFormatInfo:
    """The format the model streams, or a refusal when it does not stream.

    Raises:
        HTTPException: 400 when the model returns only whole clips.
    """
    audio_format: Any = getattr(capabilities, "audio_chunk_format", None)
    if audio_format is None:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{speaker} does not send speech as it is made. Use a model "
                f"whose capabilities in GET /v1/voices have "
                f"supports_audio_chunks, or the route without /stream."
            ),
        )
    return _audio_format_info(audio_format)


def _dialogue_voices(
    client: Any, request: SpeechDialogueStreamRequest, speaker: str
) -> dict[str, Any]:
    """The library voice of each speaker who has a turn, in speaking order.

    The library checks the same three things, with a plain ValueError for two
    of them that would reach the caller as a 500.

    Raises:
        HTTPException: 400 when the model reads with one voice, a speaker
            has no voice or one the model does not have, or there are more
            speakers than the model takes.
    """
    capabilities: Any = _speech_capabilities(client)
    if not getattr(capabilities, "supports_multi_speaker", False):
        raise HTTPException(
            status_code=400,
            detail=(
                f"{speaker} reads with one voice. Use a model whose "
                f"capabilities in GET /v1/voices have supports_multi_speaker, "
                f"or /v1/speech for each speaker."
            ),
        )
    speakers: list[str] = list(dict.fromkeys(turn.speaker for turn in request.turns))
    voiceless: list[str] = [
        name for name in speakers if name not in request.speaker_voices
    ]
    if voiceless:
        raise HTTPException(
            status_code=400,
            detail=f"speaker_voices names no voice for {', '.join(voiceless)}.",
        )
    most: int = getattr(capabilities, "max_speakers", 1)
    if len(speakers) > most:
        raise HTTPException(
            status_code=400,
            detail=(
                f"The dialogue has {len(speakers)} speakers. {speaker} takes "
                f"at most {most}."
            ),
        )
    return {
        name: _resolve_voice(client, request.speaker_voices[name], speaker)
        for name in speakers
    }


def _dialogue_turns(request: SpeechDialogueStreamRequest) -> list[AIVoiceDialogueTurn]:
    """The request's turns as the library's own."""
    return [
        AIVoiceDialogueTurn(speaker=turn.speaker, text=turn.text, style=turn.style)
        for turn in request.turns
    ]


@router.get(
    "/voices",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Voices, models, output formats, and what each model supports",
)
async def voices(
    http_request: Request,
    locale: str | None = None,
    model: Annotated[str | None, Query(max_length=200)] = None,
    engine: Annotated[str | None, Query(max_length=64)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> VoiceCatalogResponse:
    """List the voices, models and formats available, with capabilities.

    Args:
        locale: Restrict to one locale, e.g. `en-US`. Worth using: an engine
            may publish thousands of voices, and the response returns a page
            while reporting the true total.
        model: Describe this speech model rather than the default; one of
            the response's `models`. Its capabilities become `capabilities`.
        engine: Describe this voice engine rather than the deployment's.
        offset: Where the page of voices starts: a response's `next_offset`.

    Returns:
        VoiceCatalogResponse: Voices, models, formats, capabilities, and
            defaults.
    """
    scope: ProfileScope | None = await _profile_scope(
        http_request, engine, "voice", model=model
    )
    # A client for an engine not used yet is built here, and building one
    # can call the provider.
    client = await run_in_threadpool(_voice_client, model, scope, engine)

    if locale:
        available: list[Any] = await run_in_threadpool(
            client.get_voices_by_locale, locale
        )
    else:
        available = list(getattr(client, "list_available_voices", None) or [])
    page_end: int = offset + MAX_VOICES_RETURNED
    page: list[Any] = _each_voice_first(available)[offset:page_end]

    models: list[Any] = list(getattr(client, "list_models_capabilities", None) or [])
    default_model: str | None = (
        await run_in_threadpool(_default_speech_model, client, scope, engine)
        if model
        else _speech_model_name(client)
    )
    return VoiceCatalogResponse(
        engine=str(getattr(client, "engine", "")),
        model=_speech_model_name(client),
        models=[_voice_model_info(m) for m in models],
        model_selectable=str(getattr(client, "engine", "")).lower()
        in FROZENSET_MODEL_NAME_VOICE_ENGINES,
        default_model=default_model,
        voices=[_voice_info(v) for v in page],
        total_voices=len(available),
        next_offset=page_end if page_end < len(available) else None,
        audio_formats=[
            _audio_format_info(f)
            for f in getattr(client, "list_output_formats", None) or []
        ],
        capabilities=_voice_capabilities(_speech_capabilities(client)),
        default_voice_id=getattr(
            getattr(client, "selected_voice", None), "voice_id", None
        ),
        default_audio_format=getattr(
            getattr(client, "default_audio_format", None), "key", None
        ),
    )


@asynccontextmanager
async def _speech_turn(http_request: Request, chars: int) -> AsyncIterator[None]:
    """Hold the worker's speech budget for a request, waiting its turn.

    Raises:
        HTTPException: 503 with Retry-After when the turn does not come within
            MAX_WAIT_SECONDS; 499 when the caller disconnected while waiting,
            which no one receives.
    """
    # Request.is_disconnected cannot see a disconnect through the app's
    # BaseHTTPMiddleware layers: each drops the message under its cancelled
    # scope. A task that reads the request's messages until the disconnect
    # does see it. It starts only when the request has to wait, and stops
    # once the request is admitted.
    watcher: asyncio.Task[bool] | None = None

    async def left() -> bool:
        nonlocal watcher
        if watcher is None:
            watcher = asyncio.create_task(_disconnected(http_request))
            return False
        return watcher.done() and not watcher.cancelled() and watcher.result()

    try:
        async with SPEECH_BUDGET.hold(chars, left=left, max_wait=MAX_WAIT_SECONDS):
            await _stopped(watcher)
            yield
    except BudgetWaitTimeout:
        raise HTTPException(
            status_code=503,
            detail=(
                "Speech is busy on this instance: other requests are being "
                f"synthesized. Try again in {RETRY_AFTER_SECONDS} seconds."
            ),
            headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
        ) from None
    except CallerLeft:
        raise HTTPException(
            status_code=499, detail="The caller disconnected while waiting."
        ) from None
    finally:
        await _stopped(watcher)


async def _disconnected(http_request: Request) -> bool:
    """Read the request's messages until the caller disconnects.

    Returns:
        bool: True on a disconnect; False when reading failed, which says
            nothing about the caller, so the request keeps its place.
    """
    try:
        while True:
            message: dict[str, Any] = await http_request.receive()
            if message.get("type") == "http.disconnect":
                return True
    except Exception as error:  # noqa: BLE001 - a lost watch must not fail the call
        logger.warning(
            "speech: cannot watch for a disconnect: %s", type(error).__name__
        )
        return False


async def _stopped(task: "asyncio.Task[bool] | None") -> None:
    """Cancel a disconnect watcher and wait for it to end.

    asyncio.wait catches nothing, so a cancellation of the route's own task
    still goes through.
    """
    if task is None or task.done():
        return
    task.cancel()
    await asyncio.wait({task})


async def _stored_clip(
    http_request: Request, client: Any, audio: bytes, audio_format: Any
) -> tuple[ArtifactRecord, float | None]:
    """Store a clip under its caller and measure it.

    Returns:
        tuple[ArtifactRecord, float | None]: The stored clip, and its length
            in seconds, None when the engine cannot measure it.

    Raises:
        HTTPException: 502 when the engine returned no audio.
    """
    if not audio:
        raise HTTPException(
            status_code=502,
            detail="The voice engine returned no audio for this request.",
        )
    extension: str = getattr(audio_format, "file_extension", "") or ""
    stored: ArtifactRecord = await run_in_threadpool(
        partial(
            store_artifact,
            _caller_of(http_request),
            audio,
            mime_type=_AUDIO_MIME_TYPES.get(
                extension.lower(), "application/octet-stream"
            ),
            kind="audio",
            engine=str(getattr(client, "engine", "")) or None,
        )
    )
    duration: float | None
    try:
        duration = await run_in_threadpool(
            in_own_tmp, partial(client.get_audio_duration, audio)
        )
    except Exception:  # noqa: BLE001 - a missing duration must not fail the call
        # The clip exists and has been paid for; reporting its length is a
        # convenience, not the result.
        duration = None
    if duration is not None and duration <= 0:
        # The engine could not measure this format and answered zero. A clip
        # with bytes has a length; zero here means unknown, and null says that
        # where 0.0 would read as a measurement.
        duration = None
    return stored, duration


async def _speech_stream(
    http_request: Request,
    client: Any,
    chars: int,
    open_stream: Callable[[], Iterator[bytes]],
    start: dict[str, Any],
) -> StreamingResponse:
    """Answer with speech as the engine makes it.

    The first audio is waited for (up to PEEK_SECONDS) before the response
    starts, so a request the engine refuses gets the status a stored clip's
    would.

    Args:
        http_request: The incoming request.
        client: The voice client that speaks.
        chars: The characters sent to the engine.
        open_stream: Calls the library. No provider request is sent until
            the stream it returns is read.
        start: What the `start` event says besides the engine and model.

    Raises:
        HTTPException: 400 when the library refuses the request's values;
            503 when the worker's speech budget stays taken.
    """
    try:
        stream: Iterator[bytes] = open_stream()
    except ValueError as error:
        if has_own_handler(error):
            raise
        raise HTTPException(status_code=400, detail=str(error)) from error
    engine: str = str(getattr(client, "engine", ""))
    model: str | None = _speech_model_name(client)
    collected: CollectedRecords = CollectedRecords()
    pieces: AsyncIterator[bytes] = in_its_turn(
        _speech_turn(http_request, stream_budget_chars(chars)),
        aiter_in_thread(recorded(stream, collected)),
    )
    await anext(pieces)
    return StreamingResponse(
        speech_events(
            await peek_first_event(pieces),
            start={"engine": engine, "model": model, **start},
            engine=engine,
            model=model,
            collected=collected,
        ),
        media_type=SSE_MEDIA_TYPE,
        headers=SSE_HEADERS,
    )


_SPEECH_ERRORS: dict[int | str, dict[str, Any]] = {
    status: {"model": ErrorResponse} for status in (400, 401, 403, 502, 503)
}
_SPEECH_STREAM_RESPONSES: dict[int | str, dict[str, Any]] = {
    200: {
        "description": (
            "Server-sent events: `start` with the audio's format, an `audio` "
            "event for each piece (base64), then `done` with the request's "
            "record and cost, or `error`."
        ),
        "content": {SSE_MEDIA_TYPE: {"schema": {"type": "string"}}},
    },
    **_SPEECH_ERRORS,
}


@router.post(
    "/speech/stream",
    response_class=StreamingResponse,
    responses=_SPEECH_STREAM_RESPONSES,
    summary="Speak text and send the audio as it is made (SSE)",
)
async def speech_stream(
    http_request: Request, request: SpeechStreamRequest
) -> StreamingResponse:
    """Speak text, sending each piece of audio as the engine makes it.

    Args:
        http_request: The incoming request, read for its model profile.
        request: Text, voice, and delivery.

    Returns:
        StreamingResponse: `text/event-stream` of the audio.
    """
    apply_request_tags(request.tags, request.purpose)
    _check_text(request.text)
    scope: ProfileScope | None = await _profile_scope(
        http_request, request.engine, "voice", model=request.model
    )
    client = await run_in_threadpool(
        _voice_client, request.model, scope, request.engine
    )
    capabilities: Any = _speech_capabilities(client)
    speaker: str = _speaker(client)
    audio_format: AudioFormatInfo = _check_audio_chunks(capabilities, speaker)
    _check_emotion_control(capabilities, speaker, request.emotion_prompt)
    voice: Any = _resolve_voice(client, request.voice_id, speaker)
    _check_default(client, "voice", voice)
    return await _speech_stream(
        http_request,
        client,
        len(request.text) + len(request.emotion_prompt or ""),
        partial(
            client.stream_audio_chunks,
            request.text,
            voice,
            emotion_prompt=request.emotion_prompt,
        ),
        {
            "voice_id": getattr(voice, "voice_id", None),
            "audio_format": audio_format.model_dump(),
        },
    )


@router.post(
    "/speech/dialogue",
    responses=_SPEECH_ERRORS,
    summary="Speak a dialogue, each speaker in their own voice, and store it",
)
async def speech_dialogue(
    http_request: Request, request: SpeechDialogueRequest
) -> SpeechDialogueResponse:
    """Speak a dialogue in one request, store it, and return a reference.

    Args:
        http_request: The incoming request, read for the caller's label so the
            clip is stored under the caller who asked for it.
        request: The turns, each speaker's voice, and the format.

    Returns:
        SpeechDialogueResponse: A reference to the stored clip.
    """
    apply_request_tags(request.tags, request.purpose)
    scope: ProfileScope | None = await _profile_scope(
        http_request, request.engine, "voice", model=request.model
    )
    client = await run_in_threadpool(
        _voice_client, request.model, scope, request.engine
    )
    speaker: str = _speaker(client)
    voices: dict[str, Any] = _dialogue_voices(client, request, speaker)
    audio_format: Any = _resolve_audio_format(client, request.audio_format, speaker)
    _check_default(client, "audio format", audio_format)

    async with _speech_turn(http_request, request.chars):
        with collected_records() as collected:
            # On a worker thread of ours, not the library's async twin: the
            # encoder's temporary files are removed per thread (speech_tmp.py).
            audio: bytes = await run_in_threadpool(
                in_own_tmp,
                partial(
                    client.dialogue_to_voice,
                    _dialogue_turns(request),
                    voices,
                    audio_format=audio_format,
                ),
            )
        stored, duration = await _stored_clip(http_request, client, audio, audio_format)
        # Let go of the clip before the budget does, as /v1/speech does.
        del audio

    return SpeechDialogueResponse(
        artifact=_artifact_ref(stored),
        engine=str(getattr(client, "engine", "")),
        model=_speech_model_name(client),
        speaker_voices={name: voice.voice_id for name, voice in voices.items()},
        audio_format=getattr(audio_format, "key", None),
        duration_seconds=duration,
        **media_outcome_fields(collected),
    )


@router.post(
    "/speech/dialogue/stream",
    response_class=StreamingResponse,
    responses=_SPEECH_STREAM_RESPONSES,
    summary="Speak a dialogue and send the audio as it is made (SSE)",
)
async def speech_dialogue_stream(
    http_request: Request, request: SpeechDialogueStreamRequest
) -> StreamingResponse:
    """Speak a dialogue, sending each piece of audio as the engine makes it.

    Args:
        http_request: The incoming request, read for its model profile.
        request: The turns and each speaker's voice.

    Returns:
        StreamingResponse: `text/event-stream` of the audio.
    """
    apply_request_tags(request.tags, request.purpose)
    scope: ProfileScope | None = await _profile_scope(
        http_request, request.engine, "voice", model=request.model
    )
    client = await run_in_threadpool(
        _voice_client, request.model, scope, request.engine
    )
    speaker: str = _speaker(client)
    voices: dict[str, Any] = _dialogue_voices(client, request, speaker)
    audio_format: AudioFormatInfo = _check_audio_chunks(
        _speech_capabilities(client), speaker
    )
    return await _speech_stream(
        http_request,
        client,
        request.chars,
        partial(client.stream_dialogue_chunks, _dialogue_turns(request), voices),
        {
            "speaker_voices": {name: voice.voice_id for name, voice in voices.items()},
            "audio_format": audio_format.model_dump(),
        },
    )


@router.post(
    "/speech",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="Synthesize speech and store it for streaming",
)
async def speech(http_request: Request, request: SpeechRequest) -> SpeechResponse:
    """Turn text into audio, store it, and return a reference to fetch it.

    Args:
        http_request: The incoming request, read for the caller's label so the
            clip is stored under the caller who asked for it.
        request: Text, voice, format, and delivery options.

    Returns:
        SpeechResponse: A reference to the stored clip.
    """
    apply_request_tags(request.tags, request.purpose)
    _check_text(request.text)
    scope: ProfileScope | None = await _profile_scope(
        http_request, request.engine, "voice", model=request.model
    )
    client = await run_in_threadpool(
        _voice_client, request.model, scope, request.engine
    )
    capabilities: Any = _speech_capabilities(client)
    speaker: str = _speaker(client)

    # SSML is refused here for the reason an emotion prompt is.
    _check_emotion_control(capabilities, speaker, request.emotion_prompt)
    if request.use_ssml and not getattr(capabilities, "supports_ssml", False):
        raise HTTPException(
            status_code=400,
            detail=f"{speaker} reports no SSML support. Send plain text instead.",
        )

    _check_speaking_rate(capabilities, speaker, request.speaking_rate)
    voice: Any = _resolve_voice(client, request.voice_id, speaker)
    audio_format: Any = _resolve_audio_format(client, request.audio_format, speaker)

    _check_default(client, "voice", voice)
    _check_default(client, "audio format", audio_format)

    # The clip is held in memory, several times over, from synthesis until
    # its duration is measured; the worker's character budget keeps the
    # requests doing that at once within the instance's memory.
    async with _speech_turn(
        http_request, len(request.text) + len(request.emotion_prompt or "")
    ):
        # Synthesis blocks and is the slow part, so it runs on a worker
        # thread. The library writes its record.
        with collected_records() as collected:
            if request.emotion_prompt:
                audio: bytes = await run_in_threadpool(
                    in_own_tmp,
                    partial(
                        client.text_to_voice_with_emotion_prompt,
                        emotion_prompt=request.emotion_prompt,
                        text_to_convert=request.text,
                        voice=voice,
                        audio_format=audio_format,
                        speaking_rate=request.speaking_rate,
                    ),
                )
            else:
                # Keyword-only: the concrete providers narrow the base
                # signature and accept nothing positionally.
                # pydub's temporary files go in a directory removed with the
                # call (speech_tmp.py).
                audio = await run_in_threadpool(
                    in_own_tmp,
                    partial(
                        client.text_to_voice,
                        text_to_convert=request.text,
                        voice=voice,
                        audio_format=audio_format,
                        speaking_rate=request.speaking_rate,
                        use_ssml=request.use_ssml,
                    ),
                )

        stored, duration = await _stored_clip(http_request, client, audio, audio_format)
        # Let go of the clip before the budget does, so the next request's
        # synthesis does not start while this one still holds it.
        del audio

    return SpeechResponse(
        artifact=_artifact_ref(stored),
        engine=str(getattr(client, "engine", "")),
        model=_speech_model_name(client),
        voice_id=getattr(voice, "voice_id", None),
        audio_format=getattr(audio_format, "key", None),
        duration_seconds=duration,
        **media_outcome_fields(collected),
    )


# --- Speech to text ------------------------------------------------------------
#
# Transcription tries engines in order and moves on when one fails for a reason
# another provider could fix (a rejected key, a rate limit, an outage). Under a
# model profile each engine uses the profile's own key for its provider, and an
# engine the profile holds no key for is left out; with no profile, the
# service's own keys are used.


def _transcription_engines(
    scope: ProfileScope | None, requested: list[str] | None
) -> list[str]:
    """The engines to try, in order: requested or default, then by key.

    Raises:
        HTTPException: 400 for an engine that cannot transcribe.
    """
    supported: tuple[str, ...] = list_speech_to_text_engines()
    engines: list[str] = []
    for engine in requested or list(supported):
        token: str = engine.strip().lower()
        if token not in supported:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Engine {engine!r} cannot transcribe. Supported: "
                    f"{', '.join(supported)}."
                ),
            )
        if token not in engines:
            engines.append(token)
    if scope is None:
        return engines
    return [engine for engine in engines if _profile_key(scope, engine)]


def _profile_key(scope: ProfileScope, engine: str) -> str | None:
    """The profile's key for an engine's provider, or None."""
    provider: str | None = credential_provider_for_engine(engine)
    key: Any = scope.api_keys.get(provider) if provider else None
    return key if isinstance(key, str) and key.strip() else None


@router.get(
    "/transcriptions/engines",
    responses={401: {"model": ErrorResponse}},
    summary="Engines that can transcribe, and which this caller has keys for",
)
async def transcription_engines(
    http_request: Request,
) -> TranscriptionEnginesResponse:
    """Report which engines can turn speech into text for this caller.

    Returns:
        TranscriptionEnginesResponse: Every supported engine, and the ones
            this caller can use. Under a profile, that is the ones it holds a
            key for; with none, every supported engine, since the service's
            own keys are not checked here.
    """
    scope: ProfileScope | None = await _profile_scope(http_request, None, "voice")
    return TranscriptionEnginesResponse(
        engines=list(list_speech_to_text_engines()),
        available=_transcription_engines(scope, None),
    )


def _public_attempt(attempt: Any) -> TranscriptionAttempt:
    """One transcription attempt as a caller may see it: never a key.

    The attempts come back on success too, when an earlier engine failed, and
    the provider's message for a refused key can quote it.
    """
    fields: dict[str, Any] = attempt.model_dump()
    fields["message"] = public_attempt_message(
        str(fields.get("message") or ""),
        fields.get("fallback_reason"),
        fields.get("status_code"),
    )
    return TranscriptionAttempt(**fields)


def _transcription_failure(error: Any) -> str:
    """The 502 detail when every engine failed, built from clean attempts."""
    attempts: list[TranscriptionAttempt] = [
        _public_attempt(attempt) for attempt in getattr(error, "attempts", [])
    ]
    if not attempts:
        return scrub_secrets(str(error))
    return "Speech-to-text failed on every engine. " + "; ".join(
        f"{attempt.engine}/{attempt.model}: {attempt.error_type}: {attempt.message}"
        for attempt in attempts
    )


@router.post(
    "/transcriptions",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
    },
    summary="Turn recorded speech into text, falling back across engines",
)
async def transcriptions(
    http_request: Request, request: TranscriptionRequest
) -> TranscriptionResponse:
    """Transcribe a recording on the first engine that succeeds.

    Args:
        http_request: The incoming request, read for the caller's profile.
        request: The recording, its MIME type, and optional language and
            engine order.

    Returns:
        TranscriptionResponse: The text, the engine and model that produced
            it, usage where the provider reports it, and the engines that
            failed first.

    Raises:
        HTTPException: 400 for bad audio, an unknown engine, or a profile with
            no key for any engine; 502 when every engine failed.
    """
    apply_request_tags(request.tags, request.purpose)
    scope: ProfileScope | None = await _profile_scope(http_request, None, "voice")
    engines: list[str] = _transcription_engines(scope, request.engines)
    if not engines:
        raise HTTPException(
            status_code=400,
            detail=(
                "This profile holds no key for an engine that can transcribe. "
                f"Add a key for one of: {', '.join(list_speech_to_text_engines())}."
            ),
        )
    try:
        audio: bytes = base64.b64decode(request.audio_base64, validate=True)
    except (binascii.Error, ValueError) as error:
        raise HTTPException(
            status_code=400, detail=f"audio_base64 is not valid base64: {error}"
        ) from error
    models: dict[str, str] = {
        engine.strip().lower(): model
        for engine, model in (request.models or {}).items()
    }
    unused: list[str] = sorted(set(models) - set(engines))
    if unused:
        raise HTTPException(
            status_code=400,
            detail=(
                f"models names {', '.join(unused)}, which this request does "
                f"not try. It tries: {', '.join(engines)}."
            ),
        )
    candidates: list[AISpeechToTextCandidate] = [
        AISpeechToTextCandidate(
            engine=engine,
            model=models.get(engine),
            api_key=_profile_key(scope, engine) if scope is not None else None,
        )
        for engine in engines
    ]
    fallback: dict[str, Any] = (
        {}
        if request.fallback_reasons is None
        else {
            "fallback_reasons": frozenset(
                AiFallbackReason(reason) for reason in request.fallback_reasons
            )
        }
    )
    try:
        # One record, with a call for every engine that was reached. When
        # they all fail, the 502 says what they cost.
        with collected_records() as collected:
            result: AISpeechToTextResult = await aspeech_to_text_with_fallback(
                audio,
                request.mime_type,
                candidates,
                language=request.language,
                **fallback,
            )
    except AiSpeechToTextInputError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except AiSpeechToTextFallbackError as error:
        raise HTTPException(
            status_code=502, detail=_transcription_failure(error)
        ) from error
    return TranscriptionResponse(
        text=result.text,
        engine=result.engine,
        model=result.model,
        audio_seconds=result.audio_seconds,
        audio_input_tokens=result.audio_input_tokens,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        attempts=[_public_attempt(attempt) for attempt in result.attempts],
        **media_outcome_fields(collected),
    )
