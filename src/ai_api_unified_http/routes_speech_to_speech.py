# src/ai_api_unified_http/routes_speech_to_speech.py

"""
Speech to speech: a live spoken conversation with one model.

`GET /v1/speech-to-speech/capabilities` reports what the caller's model
supports. `WS /v1/speech-to-speech` carries one conversation. The client
streams microphone PCM in binary frames and control messages in JSON text
frames. The model's spoken reply, transcripts, tool calls and running usage
come back the same way. docs/speech-to-speech.md is the frame contract.

Starlette's HTTP middleware never sees a WebSocket, so the socket does for
itself what that stack does for a request, with the same functions:
authenticate, count against the caller's rate limit, set the caller's
observability context, and resolve the caller's model profile. The context
is what attributes the session's cost. The library reports one cost event
when the session closes, stamped with the caller the context names.

Nothing the caller says reaches a log: not audio, not transcripts, not tool
inputs or results, and not the system prompt.
"""

import asyncio
import base64
import binascii
import contextlib
import logging
import os
import uuid
from contextvars import Token
from dataclasses import dataclass
from typing import Any, Final

from ai_api_unified import AiModelDeniedError, AITool
from ai_api_unified.middleware import (
    reset_observability_context,
    set_observability_context,
)
from ai_api_unified.middleware.observability_runtime import push_observability_tags
from ai_api_unified.speech_to_speech import (
    SESSION_END_IDLE,
    SESSION_END_TIME_LIMIT,
    AIBaseSpeechToSpeech,
    AISpeechAudioFormat,
    AISpeechHistoryMessage,
    AISpeechSessionConfig,
    AISpeechToSpeechCapabilities,
    AISpeechToSpeechSession,
    AISpeechToSpeechSessionClosedError,
    AISpeechUsage,
)
from fastapi import APIRouter, HTTPException, Query, Request, WebSocket
from fastapi.responses import JSONResponse
from pydantic import TypeAdapter, ValidationError
from starlette.requests import HTTPConnection
from starlette.types import Message
from starlette.websockets import WebSocketDisconnect

from .auth import authenticate_websocket
from .caller_context import observability_context_for
from .clients import (
    describe_speech_to_speech_client,
    get_speech_to_speech_client,
    model_denial,
)
from .cors import CORS_ORIGINS_ENV, origin_allowed
from .errors import error_code_for_status, error_for
from .profiles import ProfileScope
from .rate_limit import (
    bucket_of,
    count,
    count_unauthenticated,
    rate_limit,
    too_many_requests,
    window_seconds,
)
from .request_limits import max_request_bytes
from .request_record import (
    adopt_caller_request_id,
    current_request_id,
    request_id_bound,
)
from .request_tags import apply_request_tags
from .routes_v1 import _model_pricing, _profile_scope, _token_rates
from .schemas import (
    ClientFrame,
    ErrorFrame,
    ErrorResponse,
    IdleWarningFrame,
    ImageFrame,
    SessionEndedFrame,
    SessionEndFrame,
    SessionEndReason,
    SessionStartedFrame,
    SessionStartFrame,
    SpeechToSpeechCapabilitiesResponse,
    SpeechToSpeechUsage,
    SpeechToSpeechVoice,
    TextFrame,
    TokenRates,
    ToolCallFrame,
    ToolResultFrame,
    TranscriptFrame,
    TurnEndFrame,
    UsageFrame,
)
from .session_slots import (
    MAX_SESSIONS_ENV,
    SessionSlot,
    acquire_slot,
    max_sessions,
    release_slot,
)

logger: Final[logging.Logger] = logging.getLogger(__name__)

router: APIRouter = APIRouter(prefix="/v1")

# A client that opens a socket and sends no session.start is closed after
# this long, so an idle connection cannot hold a worker.
START_TIMEOUT_SECONDS: float = 10.0

# The longest a session runs, whatever its model allows. Cloud Run's request
# timeout has to exceed it, or the platform cuts the socket first and the
# client never receives session.ended. 480 s is Nova Sonic's own limit.
MAX_SECONDS_ENV: Final[str] = "HTTP_SPEECH_TO_SPEECH_MAX_SECONDS"
DEFAULT_MAX_SECONDS: Final[int] = 480

# About 4 s of 16 kHz audio. Clients send about 32 ms (1 KB) per frame.
MAX_AUDIO_FRAME_BYTES: Final[int] = 128 * 1024

# How long the model gets to finish once a session is asked to close. The
# library waits up to 5 s for the provider; the reader is abandoned after this.
DRAIN_SECONDS: Final[float] = 10.0

# How long before the provider's idle end a session.idle_warning is sent, and
# how often a session's quiet time is checked.
IDLE_WARNING_SECONDS: Final[int] = 60
IDLE_POLL_SECONDS: float = 1.0

# The pricing tier that holds a speech-to-speech model's text-token rates
# (the library's PRICING_TIER_TEXT_TOKENS).
_TEXT_TOKENS_TIER: Final[str] = "text"

CLOSE_NORMAL: Final[int] = 1000
CLOSE_PROVIDER_ERROR: Final[int] = 1011
CLOSE_BAD_REQUEST: Final[int] = 4400
CLOSE_UNAUTHORIZED: Final[int] = 4401
CLOSE_FORBIDDEN: Final[int] = 4403
CLOSE_START_TIMEOUT: Final[int] = 4408
CLOSE_RATE_LIMITED: Final[int] = 4429

_BEARER_PREFIX: Final[str] = "Bearer "

# What a send raises once the client has gone: Starlette's disconnect, the
# server's own OSError, or a RuntimeError for a send after the close.
_SEND_FAILURES: Final[tuple[type[BaseException], ...]] = (
    WebSocketDisconnect,
    OSError,
    RuntimeError,
)

_CLIENT_FRAME: Final[TypeAdapter[Any]] = TypeAdapter(ClientFrame)

# A provider's own limits, as the library classifies them, and the reason
# the client is given. Its length cap is reported as the service's own is:
# either way the session ran as long as it may. Any other clean end of the
# provider's stream is `provider_closed`.
_PROVIDER_LIMIT_ENDINGS: Final[dict[str, SessionEndReason]] = {
    SESSION_END_TIME_LIMIT: "max_duration",
    SESSION_END_IDLE: "idle",
}

# Events that carry nothing but their type, forwarded as {"type": <type>}.
_SIGNAL_EVENTS: Final[frozenset[str]] = frozenset(
    {"user_speech_started", "user_speech_ended", "interrupted", "turn_end"}
)


def max_session_seconds(model_limit: int | None) -> int:
    """When the service ends a session: the model's limit or the setting's.

    Args:
        model_limit: The model's `max_session_seconds`, or None when it
            states none.

    Returns:
        int: Seconds, at least 1.
    """
    raw: str = os.environ.get(MAX_SECONDS_ENV, str(DEFAULT_MAX_SECONDS)).strip()
    try:
        configured: int = max(int(raw), 1)
    except ValueError:
        logger.warning(
            "%s=%r is not an integer; falling back to %s",
            MAX_SECONDS_ENV,
            raw,
            DEFAULT_MAX_SECONDS,
        )
        configured = DEFAULT_MAX_SECONDS
    return min(model_limit, configured) if model_limit else configured


def close_code_for(status_code: int) -> int:
    """The close code for a failure the HTTP path answers with `status_code`."""
    if status_code == 401:
        return CLOSE_UNAUTHORIZED
    if status_code in (402, 403):
        return CLOSE_FORBIDDEN
    if status_code == 429:
        return CLOSE_RATE_LIMITED
    # 424 is a profile's own key failing at the provider: a provider error.
    if 400 <= status_code < 500 and status_code != 424:
        return CLOSE_BAD_REQUEST
    return CLOSE_PROVIDER_ERROR


class SessionRefusedError(Exception):
    """Ends a connection with an error frame and a close code."""

    def __init__(self, close_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.close_code: int = close_code
        self.code: str = code
        self.message: str = message


def _refused_from(response: JSONResponse) -> SessionRefusedError:
    """The refusal for a response the HTTP path would have sent."""
    body: ErrorResponse = ErrorResponse.model_validate_json(bytes(response.body))
    return SessionRefusedError(
        close_code_for(response.status_code), body.error, body.detail
    )


def _denial(error: BaseException) -> AiModelDeniedError | None:
    """The allow/deny refusal behind a failure, if one is."""
    return model_denial(error)


async def _refusal_for(
    connection: HTTPConnection, error: Exception
) -> SessionRefusedError:
    """Classify a failure as the HTTP path would, then as a close code."""
    denied: AiModelDeniedError | None = _denial(error)
    if denied is not None:
        return SessionRefusedError(CLOSE_FORBIDDEN, "model_denied", str(denied))
    if isinstance(error, HTTPException):
        return SessionRefusedError(
            close_code_for(error.status_code),
            error_code_for_status(error.status_code),
            str(error.detail),
        )
    mapped: tuple[int, ErrorResponse] | None = await error_for(connection, error)
    if mapped is not None:
        status_code, body = mapped
        return SessionRefusedError(close_code_for(status_code), body.error, body.detail)
    if isinstance(error, ValueError):
        # The library's refusal of a session config, before any connection:
        # its text names the setting and what the model supports.
        return SessionRefusedError(
            CLOSE_BAD_REQUEST, "invalid_session_config", str(error)
        )
    # The session's own id, the one session.started gave the client.
    request_id: str = current_request_id() or uuid.uuid4().hex
    logger.error(
        "unhandled error in a speech-to-speech session [request_id=%s]",
        request_id,
        exc_info=error,
    )
    return SessionRefusedError(
        CLOSE_PROVIDER_ERROR,
        "internal_error",
        f"The service failed to serve this session. Quote request_id "
        f"{request_id} when reporting it.",
    )


def _validation_detail(error: ValidationError) -> str:
    """Why a frame failed, without quoting what it held.

    A validation error's own text quotes the input, and a session.start
    holds the caller's key and system prompt.
    """
    problems: list[str] = [
        f"{'.'.join(str(part) for part in item['loc']) or '<frame>'}: {item['msg']}"
        for item in error.errors(include_input=False, include_url=False)
    ]
    return "; ".join(problems[:10])


def _parse_frame(message: Message) -> Any:
    """Validate one client text frame.

    Raises:
        SessionRefusedError: 4400 for a binary frame where text belongs, a
            frame over the request size limit, or one that is not a frame
            the contract defines.
    """
    text: str | None = message.get("text")
    if text is None:
        raise SessionRefusedError(
            CLOSE_BAD_REQUEST, "invalid_frame", "Expected a JSON text frame."
        )
    limit: int = max_request_bytes()
    if limit and len(text.encode("utf-8")) > limit:
        raise SessionRefusedError(
            CLOSE_BAD_REQUEST,
            "frame_too_large",
            f"A text frame holds at most {limit} bytes.",
        )
    try:
        return _CLIENT_FRAME.validate_json(text)
    except ValidationError as error:
        raise SessionRefusedError(
            CLOSE_BAD_REQUEST, "invalid_frame", _validation_detail(error)
        ) from None


def _checked_audio(audio: bytes) -> bytes:
    """Refuse audio the session cannot take, before it reaches the provider."""
    if len(audio) > MAX_AUDIO_FRAME_BYTES:
        raise SessionRefusedError(
            CLOSE_BAD_REQUEST,
            "audio_frame_too_large",
            f"An audio frame holds at most {MAX_AUDIO_FRAME_BYTES} bytes; send "
            "about 32 ms of audio per frame.",
        )
    if len(audio) % 2:
        raise SessionRefusedError(
            CLOSE_BAD_REQUEST,
            "invalid_audio",
            "Audio must be whole 16-bit samples: an even number of bytes.",
        )
    return audio


def _bearer(value: str) -> str:
    """The key or token in `Bearer <value>`, or empty for anything else."""
    return (
        value[len(_BEARER_PREFIX) :].strip() if value.startswith(_BEARER_PREFIX) else ""
    )


def _session_config(start: SessionStartFrame) -> AISpeechSessionConfig:
    """The library's session config for a session.start frame.

    Raises:
        SessionRefusedError: 4400 when the library refuses a value.
    """
    # Library 4.6.0 chooses the turn detection; an older one has no field.
    chosen: dict[str, Any] = {}
    if start.turn_detection is not None:
        if "turn_detection" not in AISpeechSessionConfig.model_fields:
            raise SessionRefusedError(
                CLOSE_BAD_REQUEST,
                "invalid_session_config",
                "turn_detection cannot be chosen on this service yet.",
            )
        chosen["turn_detection"] = start.turn_detection
    # Library 4.7.0 chooses what a full context does; an older one cannot.
    if start.context_overflow is not None:
        if "context_overflow" not in AISpeechSessionConfig.model_fields:
            raise SessionRefusedError(
                CLOSE_BAD_REQUEST,
                "invalid_session_config",
                "context_overflow cannot be chosen on this service yet.",
            )
        chosen["context_overflow"] = start.context_overflow
    try:
        return AISpeechSessionConfig(
            system_prompt=start.system_prompt,
            voice_id=start.voice_id,
            input_format=AISpeechAudioFormat(
                sample_rate_hertz=start.input_sample_rate_hertz
            ),
            output_format=AISpeechAudioFormat(
                sample_rate_hertz=start.output_sample_rate_hertz
            ),
            # Schemas of tools the caller runs; nothing here executes them.
            tools=[
                AITool(
                    name=tool.name,
                    description=tool.description,
                    input_schema=tool.input_schema,
                    strict=tool.strict,
                )
                for tool in start.tools
            ],
            tool_choice=start.tool_choice,
            history=[
                AISpeechHistoryMessage(role=message.role, text=message.text)
                for message in start.history
            ],
            max_output_tokens=start.max_output_tokens,
            temperature=start.temperature,
            top_p=start.top_p,
            turn_detection_sensitivity=start.turn_detection_sensitivity,
            **chosen,
        )
    except ValidationError as error:
        raise SessionRefusedError(
            CLOSE_BAD_REQUEST, "invalid_session_config", _validation_detail(error)
        ) from None


def _usage(usage: AISpeechUsage) -> SpeechToSpeechUsage:
    """A session's usage as the socket reports it, cost as a decimal string."""
    return SpeechToSpeechUsage(
        input_speech_tokens=usage.input_speech_tokens,
        input_text_tokens=usage.input_text_tokens,
        output_speech_tokens=usage.output_speech_tokens,
        output_text_tokens=usage.output_text_tokens,
        # Library 4.7.0; 0 on an older one.
        input_image_tokens=getattr(usage, "input_image_tokens", 0),
        cached_input_speech_tokens=getattr(usage, "cached_input_speech_tokens", 0),
        cached_input_text_tokens=getattr(usage, "cached_input_text_tokens", 0),
        cached_input_image_tokens=getattr(usage, "cached_input_image_tokens", 0),
        transcription_audio_seconds=getattr(usage, "transcription_audio_seconds", 0.0),
        usd_cost=str(usage.usd_cost) if usage.usd_cost is not None else None,
    )


def _frame_for(event: Any) -> bytes | str | None:
    """The frame one session event becomes, or None for a type it skips.

    Mapped by the event's `type`, so an event type a later library adds is
    skipped rather than failing the session.
    """
    kind: Any = getattr(event, "type", None)
    if kind == "audio":
        return bytes(event.audio)
    if kind == "transcript":
        return TranscriptFrame(
            role=event.role, text=event.text, final=event.final
        ).model_dump_json()
    if kind in _SIGNAL_EVENTS:
        return f'{{"type":"{kind}"}}'
    if kind == "tool_call":
        return ToolCallFrame(
            tool_call_id=event.tool_call.id,
            name=event.tool_call.name,
            input=event.tool_call.input,
        ).model_dump_json()
    if kind == "usage":
        return UsageFrame(**_usage(event.usage).model_dump()).model_dump_json()
    return None


def _text_token_rates(pricing: Any) -> TokenRates | None:
    """The text-token tier's rates, or None when text bills at speech rates."""
    for tier in getattr(pricing, "tiers", None) or []:
        if tier.label == _TEXT_TOKENS_TIER and tier.token_rates is not None:
            return _token_rates(tier.token_rates)
    return None


def _optional_list(capabilities: Any, name: str) -> list[Any] | None:
    """A list capability a newer library reports, or None from an older one."""
    value: Any = getattr(capabilities, name, None)
    return list(value) if value is not None else None


def _idle_timeout(capabilities: Any) -> int | None:
    """Seconds without user input before the provider ends a session, or None."""
    value: Any = getattr(capabilities, "idle_timeout_seconds", None)
    return int(value) if value else None


def _turn_detection(session: AISpeechToSpeechSession) -> str | None:
    """The session's turn detection, when the library reports it."""
    return _provider_setting(session, "turn_detection")


def _provider_setting(session: AISpeechToSpeechSession, name: str) -> Any:
    """One resolved setting of the session's provider config, or None."""
    provider_config: Any = getattr(session, "provider_config", None)
    return getattr(provider_config, name, None)


def _speech_client(
    model: str | None,
    scope: ProfileScope | None,
    *,
    engine: str | None = None,
    describe: bool = False,
) -> Any:
    """The pooled client, with a denied model refused as 403.

    Args:
        model: The model, or None for the default.
        engine: The engine, or None for the profile's or deployment's.
        scope: The caller's model profile, or None.
        describe: True for a client that only reports capabilities, built
            without the provider credentials a session needs.

    Raises:
        HTTPException: 403 when the configuration's allow/deny policy, or
            the caller's profile, refuses the model.
    """
    try:
        if describe:
            return describe_speech_to_speech_client(model, engine=engine, scope=scope)
        return get_speech_to_speech_client(model, engine=engine, scope=scope)
    except Exception as error:
        denied: AiModelDeniedError | None = _denial(error)
        if denied is None:
            raise
        raise HTTPException(status_code=403, detail=str(denied)) from error


@router.get(
    "/speech-to-speech/capabilities",
    responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        424: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    summary="What the caller's speech-to-speech model supports",
)
async def speech_to_speech_capabilities(
    http_request: Request,
    model: str | None = Query(
        default=None,
        max_length=200,
        description="A model to describe; omit for the caller's default.",
    ),
    engine: str | None = Query(
        default=None,
        max_length=64,
        description="The engine to describe, such as `openai-realtime`; "
        "omit for the caller's default.",
    ),
) -> SpeechToSpeechCapabilitiesResponse:
    """Report the voices, sample rates and features a session can use.

    Args:
        http_request: The request, read for the caller's model profile.
        model: The model a session would name, or None for the default.
        engine: The engine a session would name, or None for the default.

    Returns:
        SpeechToSpeechCapabilitiesResponse: What the model supports, and
            when the service ends a session on it.
    """
    scope: ProfileScope | None = await _profile_scope(
        http_request, engine, "speech_to_speech"
    )
    client: AIBaseSpeechToSpeech = _speech_client(
        model, scope, engine=engine, describe=True
    )
    capabilities: AISpeechToSpeechCapabilities = client.capabilities
    return SpeechToSpeechCapabilitiesResponse(
        engine=client.PROVIDER_ENGINE_TOKEN,
        model=capabilities.model,
        context_window_length=capabilities.context_window_length,
        max_output_tokens=capabilities.max_output_tokens,
        input_sample_rates=list(capabilities.input_sample_rates),
        output_sample_rates=list(capabilities.output_sample_rates),
        voices=[
            SpeechToSpeechVoice(
                voice_id=voice.voice_id,
                locale=voice.locale,
                gender=voice.gender,
                polyglot=voice.polyglot,
                other_locales=list(voice.other_locales),
            )
            for voice in capabilities.voices
        ],
        default_voice_id=capabilities.default_voice_id,
        languages=list(capabilities.languages),
        supports_text_input=capabilities.supports_text_input,
        supports_tool_use=capabilities.supports_tool_use,
        supports_async_tool_calls=capabilities.supports_async_tool_calls,
        supports_interruption=capabilities.supports_interruption,
        supports_transcripts=capabilities.supports_transcripts,
        supports_turn_detection_sensitivity=(
            capabilities.supports_turn_detection_sensitivity
        ),
        supports_sampling_parameters=capabilities.supports_sampling_parameters,
        supports_history=capabilities.supports_history,
        max_session_seconds=max_session_seconds(capabilities.max_session_seconds),
        max_concurrent_sessions=capabilities.max_concurrent_sessions,
        regions=list(capabilities.regions),
        pricing=_model_pricing(capabilities.pricing),
        text_token_rates=_text_token_rates(capabilities.pricing),
        # Library 4.6.0; null (or false) on an older one.
        native_input_sample_rates=_optional_list(
            capabilities, "native_input_sample_rates"
        ),
        native_output_sample_rates=_optional_list(
            capabilities, "native_output_sample_rates"
        ),
        turn_detection_modes=_optional_list(capabilities, "turn_detection_modes"),
        supports_image_input=bool(getattr(capabilities, "supports_image_input", False)),
        idle_timeout_seconds=_idle_timeout(capabilities),
        # Library 4.7.0; null on an older one.
        context_overflow_modes=_optional_list(capabilities, "context_overflow_modes"),
    )


@router.websocket("/speech-to-speech")
async def speech_to_speech_socket(websocket: WebSocket) -> None:
    """One live spoken conversation; docs/speech-to-speech.md is the contract."""
    # Browsers apply no CORS check to a WebSocket, so the origins the
    # deployment serves over HTTP are enforced here, before the handshake.
    if not origin_allowed(websocket.headers.get("origin")):
        logger.warning(
            "refused a speech-to-speech socket from an origin not in %s",
            CORS_ORIGINS_ENV,
        )
        await websocket.close(code=CLOSE_FORBIDDEN)
        return
    await websocket.accept()
    await _SpeechSocket(websocket).serve()


@dataclass(frozen=True)
class _Ending:
    """How a session ended, and the refusal to report when it failed."""

    reason: SessionEndReason
    refusal: SessionRefusedError | None = None


class _SpeechSocket:
    """One connection: its session.start, its session, and its close.

    Its methods catch every exception on purpose. A socket has no exception
    handlers, so a failure nothing catches would drop the connection with no
    error frame, no session.ended, and no close code to act on.
    """

    def __init__(self, websocket: WebSocket) -> None:
        self._ws: WebSocket = websocket
        self._client_gone: bool = False
        # The model's events and the idle warning send from separate tasks.
        self._send_lock: asyncio.Lock = asyncio.Lock()
        # Tool calls the model sent that have no result yet. A tool_result
        # for any other id is refused rather than passed to the provider.
        self._pending_tool_calls: set[str] = set()

    async def serve(self) -> None:
        """Run the connection from session.start to the close."""
        context: Token[Any] | None = None
        slot: SessionSlot | None = None
        try:
            start: SessionStartFrame | None = await self._authenticated_start()
            if start is None:
                return
            # Before anything that can spend: every cost event from here on,
            # the session's own included, names this caller.
            context = set_observability_context(**observability_context_for(self._ws))
            # Who is asking is known now: a service key may name the
            # session's request id and state its purpose.
            adopt_caller_request_id(self._ws)
            # The client's tags join it for the whole session. A refused tag
            # closes with 4400 invalid_tags before anything is spent.
            apply_request_tags(start.tags, start.purpose)
            await self._count_session()
            scope: ProfileScope | None = await _profile_scope(
                self._ws, start.engine, "speech_to_speech"
            )
            client: AIBaseSpeechToSpeech = _speech_client(
                start.model, scope, engine=start.engine
            )
            if scope is not None:
                credential_ref: str | None = scope.credential_ref_for(
                    client.PROVIDER_ENGINE_TOKEN
                )
                if credential_ref is not None:
                    push_observability_tags({"credential_ref": credential_ref})
            config: AISpeechSessionConfig = _session_config(start)
            limit_seconds: int = max_session_seconds(
                client.capabilities.max_session_seconds
            )
            slot = await self._take_slot(limit_seconds)
            # One id for the whole session, as an HTTP request has one: any
            # request record the library opens during it carries this id.
            with request_id_bound(self._ws):
                session: AISpeechToSpeechSession = await client.open_session(config)
                await self._converse(client, session, config, limit_seconds)
        except SessionRefusedError as refused:
            await self._refuse(refused)
        except Exception as error:  # noqa: BLE001 - see _SpeechSocket
            await self._refuse(await _refusal_for(self._ws, error))
        finally:
            if slot is not None:
                await release_slot(self._ws.app, slot)
            if context is not None:
                reset_observability_context(context)

    async def _authenticated_start(self) -> SessionStartFrame | None:
        """Authenticate the caller and read its session.start.

        Returns:
            SessionStartFrame | None: The start frame, or None when the
                client left before sending one.

        Raises:
            SessionRefusedError: Authentication failed, no start arrived in
                time, or the first frame was not a valid session.start.
        """
        # Never the query string: a key there is written to every access log
        # between the client and here.
        header: str | None = self._ws.headers.get("authorization")
        if header is not None:
            await self._authenticate(_bearer(header))
        try:
            message: Message = await asyncio.wait_for(
                self._ws.receive(), START_TIMEOUT_SECONDS
            )
        except TimeoutError:
            await self._count_if_anonymous(header)
            raise SessionRefusedError(
                CLOSE_START_TIMEOUT,
                "start_timeout",
                f"No session.start arrived within {START_TIMEOUT_SECONDS:g} s.",
            ) from None
        if message["type"] == "websocket.disconnect":
            self._client_gone = True
            return None
        try:
            frame: Any = _parse_frame(message)
            if not isinstance(frame, SessionStartFrame):
                raise SessionRefusedError(
                    CLOSE_BAD_REQUEST,
                    "session_start_required",
                    "The first frame must be session.start.",
                )
        except SessionRefusedError:
            await self._count_if_anonymous(header)
            raise
        if header is None:
            await self._authenticate(_bearer(frame.authorization or ""))
        elif frame.authorization is not None:
            raise SessionRefusedError(
                CLOSE_BAD_REQUEST,
                "duplicate_authorization",
                "Send the key in the Authorization header or in session.start, "
                "not both.",
            )
        return frame

    async def _count_if_anonymous(self, header: str | None) -> None:
        """Count a connection refused before it authenticated, by address.

        A refused key is counted by authentication itself. A socket that
        never presents one would otherwise cost nothing to open again, and
        each holds a connection until the start timeout.

        Raises:
            SessionRefusedError: 4429 once the address is over budget.
        """
        if header is not None:
            return
        allowed, resets_in = await count_unauthenticated(self._ws)
        if not allowed:
            raise _refused_from(
                too_many_requests(rate_limit(), window_seconds(), resets_in)
            )

    async def _authenticate(self, presented: str) -> None:
        """Run the service's authentication on the key or token presented."""
        refusal: JSONResponse | None = await authenticate_websocket(self._ws, presented)
        if refusal is not None:
            raise _refused_from(refusal)

    async def _count_session(self) -> None:
        """Count the session against the caller's request budget."""
        limit: int = rate_limit()
        if limit == 0:
            return
        window: int = window_seconds()
        caller: str = bucket_of(self._ws.state)
        allowed, _, resets_in = await count(self._ws.app, caller, limit, window)
        if not allowed:
            logger.warning(
                "rate limit exceeded for caller %r: over %s per %ss",
                caller,
                limit,
                window,
            )
            raise _refused_from(too_many_requests(limit, window, resets_in))

    async def _take_slot(self, limit_seconds: int) -> SessionSlot | None:
        """Hold one of the key's concurrent sessions, or refuse with 4429."""
        limit: int = max_sessions()
        if limit == 0:
            return None
        key_label: str = getattr(self._ws.state, "api_key_label", None) or "anonymous"
        slot: SessionSlot | None = await acquire_slot(
            self._ws.app, key_label, limit, limit_seconds
        )
        if slot is None:
            logger.warning(
                "speech-to-speech session refused for key %r: %s already open",
                key_label,
                limit,
            )
            raise SessionRefusedError(
                CLOSE_RATE_LIMITED,
                "too_many_sessions",
                f"This key already has {limit} speech-to-speech sessions open, "
                f"the most {MAX_SESSIONS_ENV} allows. Retry when one ends.",
            )
        return slot

    async def _converse(
        self,
        client: AIBaseSpeechToSpeech,
        session: AISpeechToSpeechSession,
        config: AISpeechSessionConfig,
        limit_seconds: int,
    ) -> None:
        """Bridge the socket and the session until either ends, then report."""
        ending: _Ending = _Ending("error")
        try:
            # The library tags the session's cost event with this id
            # (TAG_SPEECH_SESSION_ID), which joins it to these log lines.
            logger.info(
                "speech-to-speech session %s opened: key=%s model=%s engine=%s",
                session.session_id,
                getattr(self._ws.state, "api_key_label", None),
                client.model,
                client.PROVIDER_ENGINE_TOKEN,
            )
            await self._send(
                SessionStartedFrame(
                    session_id=session.session_id,
                    request_id=current_request_id(),
                    model=str(client.model),
                    engine=client.PROVIDER_ENGINE_TOKEN,
                    input_sample_rate_hertz=config.input_format.sample_rate_hertz,
                    output_sample_rate_hertz=config.output_format.sample_rate_hertz,
                    voice_id=config.voice_id or client.capabilities.default_voice_id,
                    max_session_seconds=limit_seconds,
                    turn_detection=_turn_detection(session),
                    context_overflow=_provider_setting(session, "context_overflow"),
                ).model_dump_json()
            )
            ending = await self._run(
                session, limit_seconds, _idle_timeout(client.capabilities)
            )
        except Exception as error:  # noqa: BLE001 - see _SpeechSocket
            ending = _Ending("error", await _refusal_for(self._ws, error))
        finally:
            # Idempotent. Usually already closed by _run, which lets the
            # provider finish first; this is the backstop that never leaks one.
            await session.close()
        await self._finish(session, ending)

    async def _run(
        self,
        session: AISpeechToSpeechSession,
        limit_seconds: int,
        idle_seconds: int | None = None,
    ) -> _Ending:
        """Run both directions and the session's clock; return how it ended.

        Args:
            session: The open session.
            limit_seconds: When the service ends the session.
            idle_seconds: When the provider ends a session without user
                input, or None when it does not; warns the client first.
        """
        events: asyncio.Task[_Ending] = asyncio.create_task(self._model_events(session))
        frames: asyncio.Task[_Ending] = asyncio.create_task(
            self._client_frames(session)
        )
        clock: asyncio.Task[None] = asyncio.create_task(
            asyncio.sleep(max(limit_seconds - session.duration_seconds, 0.0))
        )
        # Never one of the endings: it only sends warnings, until cancelled.
        idle: asyncio.Task[None] = asyncio.create_task(
            self._warn_before_idle(session, idle_seconds)
        )
        try:
            done, _ = await asyncio.wait(
                {events, frames, clock}, return_when=asyncio.FIRST_COMPLETED
            )
            ending: _Ending = _first_ending(done, events, frames)
            frames.cancel()
            clock.cancel()
            if ending.reason == "provider_closed" and not events.done():
                # A client frame found the session already ended by the
                # provider. The reader, still draining, knows why: an idle
                # end or the length cap reads better than "provider_closed".
                await asyncio.wait({events}, timeout=DRAIN_SECONDS)
                if events.done() and not events.cancelled():
                    ending = events.result()
            if not events.done():
                # Ask the provider to finish, and keep reading while it does:
                # the last events include the final usage, which the
                # session's cost event is built from.
                await session.close()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(events, DRAIN_SECONDS)
            return ending
        finally:
            for task in (events, frames, clock, idle):
                task.cancel()
            await asyncio.gather(events, frames, clock, idle, return_exceptions=True)

    async def _warn_before_idle(
        self, session: AISpeechToSpeechSession, idle_seconds: int | None
    ) -> None:
        """Send session.idle_warning once per quiet stretch, before the end.

        The provider ends a session after `idle_seconds` without the user
        speaking or typing; silence sent as audio does not count. The
        warning goes IDLE_WARNING_SECONDS before that, and again only after
        the user has been heard from.
        """
        if not idle_seconds:
            return
        warn_at: float = max(idle_seconds - IDLE_WARNING_SECONDS, 0)
        warned: bool = False
        while True:
            quiet: float = session.seconds_since_user_activity
            if quiet < warn_at:
                # Not yet, or the user has been heard from since the warning.
                warned = False
            elif not warned:
                warned = True
                await self._send(
                    IdleWarningFrame(
                        seconds_remaining=max(round(idle_seconds - quiet), 0)
                    ).model_dump_json()
                )
            await asyncio.sleep(IDLE_POLL_SECONDS)

    async def _model_events(self, session: AISpeechToSpeechSession) -> _Ending:
        """Forward the session's events until its stream ends."""
        try:
            async for event in session.events():
                await self._forward(event)
        except Exception as error:  # noqa: BLE001 - see _SpeechSocket
            return _Ending("error", await _refusal_for(self._ws, error))
        return _Ending(
            _PROVIDER_LIMIT_ENDINGS.get(session.end_reason or "", "provider_closed")
        )

    async def _forward(self, event: Any) -> None:
        """Send one event to the client, unless the client has gone."""
        if getattr(event, "type", None) == "tool_call":
            # Recorded before the frame is sent, so a fast client's result
            # cannot arrive ahead of it.
            self._pending_tool_calls.add(event.tool_call.id)
        frame: bytes | str | None = _frame_for(event)
        if frame is None:
            logger.debug(
                "skipped a speech-to-speech event of type %r",
                getattr(event, "type", None),
            )
            return
        await self._send(frame)

    async def _client_frames(self, session: AISpeechToSpeechSession) -> _Ending:
        """Apply the client's frames to the session until it ends or leaves."""
        try:
            while True:
                message: Message = await self._ws.receive()
                if message["type"] == "websocket.disconnect":
                    self._client_gone = True
                    return _Ending("client")
                audio: bytes | None = message.get("bytes")
                if audio is not None:
                    await session.send_audio(_checked_audio(audio))
                    continue
                frame: Any = _parse_frame(message)
                if isinstance(frame, SessionEndFrame):
                    return _Ending("client")
                await self._apply(session, frame)
        except SessionRefusedError as refused:
            return _Ending("error", refused)
        except AISpeechToSpeechSessionClosedError:
            # The provider ended the session; the event reader reports why.
            return _Ending("provider_closed")
        except NotImplementedError as error:
            return _Ending(
                "error",
                SessionRefusedError(
                    CLOSE_BAD_REQUEST, "text_input_unsupported", str(error)
                ),
            )
        except Exception as error:  # noqa: BLE001 - see _SpeechSocket
            return _Ending("error", await _refusal_for(self._ws, error))

    async def _apply(self, session: AISpeechToSpeechSession, frame: Any) -> None:
        """Pass one control frame to the session."""
        if isinstance(frame, SessionStartFrame):
            raise SessionRefusedError(
                CLOSE_BAD_REQUEST,
                "session_already_started",
                "This connection already has a session; send session.start once.",
            )
        if isinstance(frame, TextFrame):
            await session.send_text(frame.text)
            return
        if isinstance(frame, ToolResultFrame):
            if frame.tool_call_id not in self._pending_tool_calls:
                raise SessionRefusedError(
                    CLOSE_BAD_REQUEST,
                    "unknown_tool_call",
                    "No tool call with that tool_call_id is waiting for a result.",
                )
            self._pending_tool_calls.discard(frame.tool_call_id)
            await session.send_tool_result(
                frame.tool_call_id, frame.result, is_error=frame.is_error
            )
            return
        if isinstance(frame, TurnEndFrame):
            await self._end_turn(session)
            return
        if isinstance(frame, ImageFrame):
            await self._send_image(session, frame)

    async def _end_turn(self, session: AISpeechToSpeechSession) -> None:
        """End the user's turn, in manual turn detection (library 4.6.0)."""
        end_user_turn: Any = getattr(session, "end_user_turn", None)
        if end_user_turn is None:
            raise SessionRefusedError(
                CLOSE_BAD_REQUEST,
                "turn_end_unsupported",
                "turn.end cannot be used on this service yet.",
            )
        try:
            await end_user_turn()
        except ValueError as error:
            # Not a manual session: the model detects turns itself.
            raise SessionRefusedError(
                CLOSE_BAD_REQUEST, "turn_end_unsupported", str(error)
            ) from None

    async def _send_image(
        self, session: AISpeechToSpeechSession, frame: ImageFrame
    ) -> None:
        """Show the model one picture (library 4.6.0)."""
        send_image: Any = getattr(session, "send_image", None)
        if send_image is None:
            raise SessionRefusedError(
                CLOSE_BAD_REQUEST,
                "image_input_unsupported",
                "image frames cannot be used on this service yet.",
            )
        try:
            image: bytes = base64.b64decode(frame.data, validate=True)
        except (binascii.Error, ValueError):
            raise SessionRefusedError(
                CLOSE_BAD_REQUEST, "invalid_image", "data must be base64."
            ) from None
        try:
            await send_image(image, frame.mime_type)
        except NotImplementedError as error:
            raise SessionRefusedError(
                CLOSE_BAD_REQUEST, "image_input_unsupported", str(error)
            ) from None
        except ValueError as error:
            raise SessionRefusedError(
                CLOSE_BAD_REQUEST, "invalid_image", str(error)
            ) from None

    async def _finish(self, session: AISpeechToSpeechSession, ending: _Ending) -> None:
        """Log the session's end, then tell the client and close the socket."""
        usage: SpeechToSpeechUsage = _usage(session.usage)
        logger.info(
            "speech-to-speech session %s ended: reason=%s error=%s seconds=%.1f "
            "input_speech_tokens=%s input_text_tokens=%s output_speech_tokens=%s "
            "output_text_tokens=%s usd_cost=%s",
            session.session_id,
            ending.reason,
            ending.refusal.code if ending.refusal else None,
            session.duration_seconds,
            usage.input_speech_tokens,
            usage.input_text_tokens,
            usage.output_speech_tokens,
            usage.output_text_tokens,
            usage.usd_cost,
        )
        if ending.refusal is not None:
            await self._send(
                ErrorFrame(
                    code=ending.refusal.code, message=ending.refusal.message
                ).model_dump_json()
            )
        await self._send(
            SessionEndedFrame(reason=ending.reason, usage=usage).model_dump_json()
        )
        await self._close(
            ending.refusal.close_code if ending.refusal is not None else CLOSE_NORMAL
        )

    async def _refuse(self, refused: SessionRefusedError) -> None:
        """End a connection that never opened a session."""
        logger.warning(
            "speech-to-speech socket refused: %s (close %s)",
            refused.code,
            refused.close_code,
        )
        await self._send(
            ErrorFrame(code=refused.code, message=refused.message).model_dump_json()
        )
        await self._close(refused.close_code)

    async def _send(self, frame: bytes | str) -> None:
        """Send one frame; a client that has gone is noted, not raised."""
        async with self._send_lock:
            if self._client_gone:
                return
            try:
                if isinstance(frame, bytes):
                    await self._ws.send_bytes(frame)
                else:
                    await self._ws.send_text(frame)
            except _SEND_FAILURES:
                self._client_gone = True

    async def _close(self, code: int) -> None:
        """Close the socket, unless the client already has."""
        if self._client_gone:
            return
        with contextlib.suppress(*_SEND_FAILURES):
            await self._ws.close(code=code)


def _first_ending(
    done: set[asyncio.Task[Any]],
    events: asyncio.Task[_Ending],
    frames: asyncio.Task[_Ending],
) -> _Ending:
    """How the session ended, from whichever tasks finished first.

    A failure explains more than an orderly end, so it wins when two tasks
    finish together. The clock's end is the session's limit.
    """
    endings: list[_Ending] = [
        task.result() for task in (events, frames) if task in done
    ]
    for ending in endings:
        if ending.refusal is not None:
            return ending
    return endings[0] if endings else _Ending("max_duration")


__all__: list[str] = [
    "CLOSE_BAD_REQUEST",
    "CLOSE_FORBIDDEN",
    "CLOSE_NORMAL",
    "CLOSE_PROVIDER_ERROR",
    "CLOSE_RATE_LIMITED",
    "CLOSE_START_TIMEOUT",
    "CLOSE_UNAUTHORIZED",
    "SessionRefusedError",
    "close_code_for",
    "max_session_seconds",
    "router",
]
