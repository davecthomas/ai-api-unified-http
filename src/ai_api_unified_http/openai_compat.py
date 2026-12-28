# src/ai_api_unified_http/openai_compat.py

"""
OpenAI-compatible endpoints under /openai/v1.

An OpenAI SDK points at the service with one setting,
`base_url="https://<host>/openai/v1"`, and keeps its own request and response
shapes. Each request is translated to the same library calls the native /v1
routes make, so profiles, run grants, fallbacks, guardrails, and cost events
behave the same on both surfaces. The design is in
docs/gateway-capability-spec.md, section 1.

Model ids are `<engine>:<model>`, or a bare `<engine>` for its configured
default, the form the library uses for fallback candidates.

Tool turns. Claude, Gemini, and Bedrock keep provider data in a turn that an
OpenAI-shaped message cannot hold, such as thinking blocks and Gemini thought
signatures. The service holds no conversation state, so a turn with tool calls
carries its conversation token inside the first tool call's id, after `~`.
OpenAI clients echo tool call ids verbatim, so the next request replays the
turn exactly. The part before `~` is the provider's own id, which is what a
tool result is matched against.
"""

import base64
import binascii
import json
import logging
import struct
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any, Final, Literal

import ai_api_unified
from ai_api_unified import (
    AICompletionsPromptParamsBase,
    AIFactory,
    AIRequestCostReport,
    AIThinkingLevel,
    AITool,
    media_part,
    request_cost_scope,
)
from ai_api_unified.ai_provider_exceptions import AiProviderConfigurationError
from ai_api_unified.ai_provider_registry import get_ai_provider_spec
from ai_api_unified.middleware.observability_runtime import (
    get_observability_context,
    set_observability_context,
)
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from .caller_context import CALLER_ID_HEADER, namespaced_caller, sanitize_identifier
from .clients import (
    AUTO_ENGINE,
    deployment_models_config,
    get_completions_client,
    get_embeddings_client,
    is_auto,
)
from .conversation_token import InvalidConversationTokenError
from .fallback import (
    ServedRoute,
    outcome_fields,
    report_outcome_fields,
    served_route_of_report,
    served_route_of_result,
)
from .history_items import HistoryItemError, require_known_items
from .media_limits import TextTooLargeError, check_text_within_limit
from .profiles import ProfileScope
from .request_record import failed_request_fields
from .request_tags import apply_metadata_tags
from .routes_v1 import (
    _FORCED_TOOL_CHOICE,
    _billed_usd,
    _caller_of,
    _charged_on_failure,
    _client_for,
    _embed_batch,
    _expand_conversation_tokens,
    _pricing_client,
    _profile_scope,
    _record_run_spend,
    _turn_token,
    _usd_cost,
    _vector_from,
    may_fall_back,
)
from .run_grants import (
    RunGrant,
    RunGrantSpendLimitError,
    RunGrantStore,
    picodollars_to_usd,
    run_grant_store,
)
from .sandbox_ids import SandboxIdError, verified_sandbox_ids
from .streaming import (
    SSE_HEADERS,
    SSE_MEDIA_TYPE,
    iterate_in_one_context,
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

PREFIX: Final[str] = "/openai/v1"
CHAT_COMPLETIONS_PATH: Final[str] = f"{PREFIX}/chat/completions"
COST_HEADER: Final[str] = "X-AI-Cost-USD"
# The response key, beside OpenAI's own, that says which model answered, how
# the request was routed, and what it cost. OpenAI SDKs keep unknown keys, so
# a client reads it as an extra attribute and nothing else changes.
OUTCOME_KEY: Final[str] = "ai_api_unified"
# Separates a provider tool call id from the conversation token after it.
# Neither base64 nor any provider's id alphabet uses it.
TOOL_ID_SEPARATOR: Final[str] = "~"
OPENAI_ENGINES: Final[frozenset[str]] = frozenset({"openai"})
# Engines whose models GET /openai/v1/models names one by one, as
# `<engine>:<model>`.
# The other Bedrock engines (anthropic, nova, llama, mistral, ...) are the
# bedrock client with another default model, so their models appear once,
# under bedrock. Every engine is still listed bare.
LISTED_MODEL_ENGINES: tuple[str, ...] = (
    "claude",
    "openai",
    "openai-responses",
    "google-gemini",
    "bedrock",
)
# How long the engines' model lists are reused before they are read again.
MODEL_LIST_TTL_SECONDS: Final[float] = 300.0

# OpenAI request fields with no library equivalent. A silent drop would change
# what the caller asked for, so each is refused by name.
_UNSUPPORTED_FIELDS: Final[tuple[str, ...]] = (
    "logprobs",
    "top_logprobs",
    "logit_bias",
    "audio",
    "modalities",
    "prediction",
    "functions",
    "function_call",
    "web_search_options",
)
# Sampling fields forwarded as provider options to engines that take them.
# `temperature` is not among them: it is the library's own argument, which
# each engine sends through its own field or drops where the model takes
# only its default (library 4.0.0).
_SAMPLING_FIELDS: Final[tuple[str, ...]] = ("top_p", "stop", "seed")
_FINISH_REASONS: Final[dict[str, str]] = {
    "complete": "stop",
    "length": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}
_ERROR_TYPES: Final[dict[int, str]] = {
    401: "authentication_error",
    402: "insufficient_quota",
    403: "permission_error",
    404: "not_found_error",
    429: "rate_limit_error",
}

logger: Final[logging.Logger] = logging.getLogger(__name__)
# Listed in /openapi.json under their own tag, so the routes and their
# request shapes are discoverable. OpenAI's SDKs remain their clients: the
# response bodies are OpenAI's and are not modeled here.
router: APIRouter = APIRouter(prefix=PREFIX, tags=["openai-compatible"])


class OpenAIRequestError(Exception):
    """A request this surface refuses, rendered in OpenAI's error shape."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        param: str | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code: int = status_code
        self.message: str = message
        self.param: str | None = param
        self.code: str | None = code


def error_type_for(status_code: int) -> str:
    """OpenAI's error `type` for an HTTP status."""
    if status_code >= 500:
        return "api_error"
    return _ERROR_TYPES.get(status_code, "invalid_request_error")


def openai_error_body(
    status_code: int,
    message: str,
    *,
    param: str | None = None,
    code: str | None = None,
) -> dict[str, Any]:
    """Render an error in OpenAI's shape."""
    return {
        "error": {
            "message": message,
            "type": error_type_for(status_code),
            "param": param,
            "code": code,
        }
    }


def to_openai_error(status_code: int, body: Any) -> dict[str, Any]:
    """Convert any of the service's error bodies to OpenAI's shape.

    Handles the native envelope (`{error, detail}`), FastAPI's `{detail}`
    with a string or a validation list, and a body already in OpenAI's shape.
    """
    if (
        isinstance(body, dict)
        and isinstance(body.get("error"), dict)
        and "message" in body["error"]
    ):
        return body
    if not isinstance(body, dict):
        return openai_error_body(status_code, "The request failed.")
    detail: Any = body.get("detail")
    code: Any = body.get("error")
    if isinstance(detail, list) and detail:
        first: Any = detail[0] if isinstance(detail[0], dict) else {}
        location: list[str] = [
            str(part) for part in first.get("loc", []) if part != "body"
        ]
        return openai_error_body(
            status_code,
            str(first.get("msg", "The request is invalid.")),
            param=".".join(location) or None,
            code="invalid_request",
        )
    return {
        **openai_error_body(
            status_code,
            str(detail) if detail else str(code or "The request failed."),
            code=str(code) if isinstance(code, str) else None,
        ),
        **_failed_outcome(body),
    }


# What a failed request cost, as the service's own report on an answer
# (OUTCOME_KEY) leaves out the list of calls.
_FAILED_OUTCOME_FIELDS: Final[tuple[str, ...]] = (
    "usage",
    "usd_total",
    "billed_calls",
    "failed_calls",
    "unpriced_calls",
    "estimated_calls",
)


def _failed_outcome(fields: dict[str, Any]) -> dict[str, Any]:
    """What a failed request cost, under `OUTCOME_KEY` beside `error`.

    Args:
        fields: The service's error body, or `failed_request_fields`.

    Returns:
        dict[str, Any]: Empty when the request made no provider call, so
            the body is OpenAI's alone.
    """
    if fields.get("billed_calls") is None:
        return {}
    return {OUTCOME_KEY: {name: fields.get(name) for name in _FAILED_OUTCOME_FIELDS}}


class OpenAIErrorShapeMiddleware:
    """Rewrite JSON error responses under /openai/v1 into OpenAI's shape.

    Pure ASGI, so it sees errors from every layer: authentication, rate
    limiting, the error envelope, and the routes. Successful and streamed
    responses pass through untouched.
    """

    def __init__(self, app: Any) -> None:
        self.app: Any = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or not str(scope.get("path", "")).startswith(
            PREFIX + "/"
        ):
            await self.app(scope, receive, send)
            return
        start: dict[str, Any] = {}
        chunks: list[bytes] = []

        async def capture(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                headers: dict[bytes, bytes] = dict(message.get("headers", []))
                is_json_error: bool = message[
                    "status"
                ] >= 400 and b"application/json" in headers.get(b"content-type", b"")
                if not is_json_error:
                    await send(message)
                    return
                start.update(message)
                return
            if not start:
                await send(message)
                return
            chunks.append(message.get("body", b""))
            if message.get("more_body", False):
                return
            status: int = start["status"]
            try:
                body: Any = json.loads(b"".join(chunks) or b"null")
            except ValueError:
                body = None
            payload: bytes = json.dumps(to_openai_error(status, body)).encode()
            headers = [
                (name, value)
                for name, value in start.get("headers", [])
                if name.lower() != b"content-length"
            ]
            headers.append((b"content-length", str(len(payload)).encode()))
            await send({**start, "headers": headers})
            await send({"type": "http.response.body", "body": payload})

        await self.app(scope, receive, capture)


async def handle_openai_request_error(
    _request: Request, error: Exception
) -> JSONResponse:
    """Exception handler for `OpenAIRequestError`."""
    assert isinstance(error, OpenAIRequestError)
    return JSONResponse(
        status_code=error.status_code,
        content=openai_error_body(
            error.status_code, error.message, param=error.param, code=error.code
        ),
    )


class ChatMessage(BaseModel):
    """One OpenAI chat message. Unknown fields such as `name` are ignored."""

    model_config = ConfigDict(extra="allow")

    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI's chat completions request. Unknown fields are allowed through
    and checked against the unsupported list, so newer harmless fields such
    as `store` or `metadata` do not break a client."""

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    response_format: dict[str, Any] | None = None
    reasoning_effort: str | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = None
    stop: str | list[str] | None = None
    seed: int | None = None
    n: int | None = None
    parallel_tool_calls: bool | None = None
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    user: str | None = None


class EmbeddingsCompatRequest(BaseModel):
    """OpenAI's embeddings request."""

    model_config = ConfigDict(extra="allow")

    model: str
    input: str | list[Any]
    dimensions: int | None = Field(default=None, ge=1)
    encoding_format: Literal["float", "base64"] = "float"
    user: str | None = None


# --- Request translation -----------------------------------------------------


def parse_model(model: str | None, capability: str) -> tuple[str, str | None]:
    """Split `<engine>:<model>` and check the engine exists for the capability.

    For completions, an absent model or `auto` asks the difficulty router to
    pick one, and comes back as the `auto` engine with no model.

    Raises:
        OpenAIRequestError: 400 when absent on another capability, 404 for
            an unknown engine.
    """
    if capability == "completions" and (not model or is_auto(model)):
        return AUTO_ENGINE, None
    if not model:
        raise OpenAIRequestError(
            400, "model is required.", param="model", code="missing_model"
        )
    engine, _, model_name = model.partition(":")
    engine = engine.strip().lower()
    try:
        get_ai_provider_spec(capability, engine)
    except AiProviderConfigurationError as error:
        raise OpenAIRequestError(
            404,
            f"The model {model!r} does not exist. Use <engine>:<model> or a "
            f"bare <engine>; GET {PREFIX}/models lists them.",
            param="model",
            code="model_not_found",
        ) from error
    return engine, model_name.strip() or None


def _text_of(content: str | list[dict[str, Any]] | None, where: str) -> str:
    """Flatten message content to text; only text parts are supported."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    texts: list[str] = []
    for part in content:
        if part.get("type") != "text" or not isinstance(part.get("text"), str):
            raise OpenAIRequestError(
                400,
                f"{where}: content parts of type {part.get('type')!r} are not "
                "supported here; send text parts only.",
                param=where,
                code="unsupported_content",
            )
        texts.append(part["text"])
    return "".join(texts)


_MEDIA_PART_TYPES: Final[frozenset[str]] = frozenset({"image_url", "file"})


def _data_url(url: Any, where: str) -> tuple[bytes, str]:
    """Decode a `data:<mime>;base64,<data>` URL to its bytes and type.

    The service does not fetch a remote URL: reading one on a caller's
    behalf would let any caller make the service request addresses it can
    reach and the caller cannot.

    Raises:
        OpenAIRequestError: 400 for a remote URL or a malformed data URL.
    """
    text: str = url if isinstance(url, str) else ""
    if not text.startswith("data:"):
        raise OpenAIRequestError(
            400,
            f"{where}: only data URLs (data:<mime>;base64,...) are accepted; the "
            "service does not fetch remote URLs.",
            param=where,
            code="unsupported_content",
        )
    header, separator, data = text[5:].partition(",")
    mime_type, _, encoding = header.partition(";")
    if not separator or encoding != "base64" or not mime_type:
        raise OpenAIRequestError(
            400,
            f"{where}: expected data:<mime>;base64,<data>.",
            param=where,
            code="invalid_content",
        )
    try:
        return base64.b64decode(data, validate=True), mime_type.strip().lower()
    except (binascii.Error, ValueError) as error:
        raise OpenAIRequestError(
            400, f"{where}: the data is not valid base64.", param=where
        ) from error


def _user_content(
    content: str | list[dict[str, Any]] | None, index: int
) -> str | list[dict[str, Any]]:
    """A user message's content in the library's shape.

    Text alone becomes a string. Content carrying images or files becomes the
    library's provider-neutral parts (text parts and `media_part`s), which
    every engine translates, so it works with history, tools, structured
    output, and sampling options, and on any engine or fallback.

    Raises:
        OpenAIRequestError: 400 for a `file_id` (the service has no file
            store for it to name), a remote URL, a malformed data URL, a type
            the library does not take, or a part of another kind.
    """
    where: str = f"messages[{index}].content"
    if not isinstance(content, list) or not any(
        part.get("type") in _MEDIA_PART_TYPES for part in content
    ):
        return _text_of(content, where)
    parts: list[dict[str, Any]] = []
    for position, part in enumerate(content):
        at: str = f"{where}[{position}]"
        kind: Any = part.get("type")
        filename: str | None = None
        if kind == "text" and isinstance(part.get("text"), str):
            parts.append({"type": "text", "text": part["text"]})
            continue
        if kind == "image_url":
            data, mime_type = _data_url((part.get("image_url") or {}).get("url"), at)
        elif kind == "file":
            file_part: dict[str, Any] = part.get("file") or {}
            if file_part.get("file_id"):
                raise OpenAIRequestError(
                    400,
                    f"{at}: file_id is not supported; send the file inline as "
                    "file_data.",
                    param=at,
                    code="unsupported_content",
                )
            data, mime_type = _data_url(file_part.get("file_data"), at)
            filename = file_part.get("filename") or None
        else:
            raise OpenAIRequestError(
                400,
                f"{at}: content parts of type {kind!r} are not supported; send "
                "text, image_url, or file parts.",
                param=at,
                code="unsupported_content",
            )
        try:
            parts.append(media_part(data, mime_type, filename=filename))
        except ValueError as error:
            raise OpenAIRequestError(
                400, f"{at}: {error}", param=at, code="unsupported_content"
            ) from error
    return parts


def native_tool_call_id(tool_call_id: str) -> str:
    """The provider's own id, without the conversation token after `~`."""
    return tool_call_id.split(TOOL_ID_SEPARATOR, 1)[0]


def _assistant_with_tool_calls(
    message: ChatMessage, engine: str, index: int
) -> dict[str, Any]:
    """Translate an assistant turn that made tool calls.

    The token in a tool call id replays the turn exactly. Without one, the
    history came from somewhere else, and only an OpenAI engine can take an
    OpenAI-shaped turn as sent.
    """
    for call in message.tool_calls or []:
        call_id: str = str(call.get("id", ""))
        if TOOL_ID_SEPARATOR in call_id:
            return {
                "role": "assistant",
                "content": call_id.split(TOOL_ID_SEPARATOR, 1)[1],
            }
    if engine in OPENAI_ENGINES:
        return {
            "role": "assistant",
            "content": _text_of(message.content, f"messages[{index}].content") or None,
            "tool_calls": [
                {**call, "id": native_tool_call_id(str(call.get("id", "")))}
                for call in message.tool_calls or []
            ],
        }
    raise OpenAIRequestError(
        400,
        f"messages[{index}]: an assistant turn with tool_calls must be one this "
        f"service returned, with its tool call ids unchanged. The {engine} "
        "engine needs provider data that an OpenAI-shaped turn does not carry.",
        param=f"messages[{index}].tool_calls",
        code="unsupported_tool_history",
    )


def translate_messages(
    messages: list[ChatMessage], engine: str
) -> tuple[str, list[dict[str, Any]]]:
    """Split OpenAI messages into a system prompt and library history.

    Returns:
        tuple[str, list[dict[str, Any]]]: The system prompt, and history in
            the library's plain shape with conversation tokens and neutral
            tool results still to be expanded.
    """
    system_parts: list[str] = []
    history: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        where: str = f"messages[{index}].content"
        if message.role in ("system", "developer"):
            system_parts.append(_text_of(message.content, where))
        elif message.role == "user":
            history.append(
                {"role": "user", "content": _user_content(message.content, index)}
            )
        elif message.role == "assistant":
            if message.tool_calls:
                history.append(_assistant_with_tool_calls(message, engine, index))
            else:
                history.append(
                    {"role": "assistant", "content": _text_of(message.content, where)}
                )
        else:
            if not message.tool_call_id:
                raise OpenAIRequestError(
                    400,
                    f"messages[{index}]: a tool message needs tool_call_id.",
                    param=f"messages[{index}].tool_call_id",
                )
            history.append(
                {
                    "type": "tool_result",
                    "tool_call_id": native_tool_call_id(message.tool_call_id),
                    "result": {"output": _text_of(message.content, where)},
                    "is_error": False,
                }
            )
    return "\n\n".join(part for part in system_parts if part), history


def translate_tools(tools: list[dict[str, Any]] | None) -> list[AITool] | None:
    """Convert OpenAI function tools to library tools."""
    if not tools:
        return None
    converted: list[AITool] = []
    for index, tool in enumerate(tools):
        function: Any = tool.get("function")
        if tool.get("type") != "function" or not isinstance(function, dict):
            raise OpenAIRequestError(
                400,
                f"tools[{index}]: only function tools are supported.",
                param=f"tools[{index}].type",
                code="unsupported_tool_type",
            )
        converted.append(
            AITool(
                name=function["name"],
                description=function.get("description") or "",
                input_schema=function.get("parameters")
                or {"type": "object", "properties": {}},
                strict=bool(function.get("strict", False)),
            )
        )
    return converted


def translate_tool_choice(
    tool_choice: str | dict[str, Any] | None, tools: list[AITool] | None
) -> tuple[str | None, list[AITool] | None]:
    """Map OpenAI's tool_choice onto the library's forced tool name.

    Returns:
        tuple: The tool name to force, or None for the model's choice; and
            the tools to send, which `none` empties.
    """
    if tool_choice is None or tool_choice == "auto":
        return None, tools
    if tool_choice == "none":
        return None, None
    if tool_choice == "required":
        if tools is not None and len(tools) == 1:
            return tools[0].name, tools
        # Library 3.43.0 requires one of several tools without naming which.
        # Read at call time, so the route widens when the library does.
        any_tool: str | None = getattr(ai_api_unified, "AI_TOOL_CHOICE_ANY", None)
        if tools and any_tool is not None:
            return any_tool, tools
        raise OpenAIRequestError(
            400,
            "tool_choice 'required' is supported with exactly one tool on this "
            "deployment; name the function to force instead.",
            param="tool_choice",
            code="unsupported_parameter",
        )
    if isinstance(tool_choice, dict):
        function: Any = tool_choice.get("function")
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            return function["name"], tools
    raise OpenAIRequestError(400, "tool_choice is not recognized.", param="tool_choice")


def reject_unsupported(request: ChatCompletionRequest) -> None:
    """Refuse fields with no library equivalent, naming the field."""
    extra: dict[str, Any] = request.model_extra or {}
    for field in _UNSUPPORTED_FIELDS:
        if extra.get(field) not in (None, False):
            raise OpenAIRequestError(
                400,
                f"{field} is not supported by this service.",
                param=field,
                code="unsupported_parameter",
            )
    if request.n not in (None, 1):
        raise OpenAIRequestError(
            400, "n above 1 is not supported.", param="n", code="unsupported_parameter"
        )
    if request.parallel_tool_calls is False:
        raise OpenAIRequestError(
            400,
            "parallel_tool_calls false is not supported.",
            param="parallel_tool_calls",
            code="unsupported_parameter",
        )


def _thinking(reasoning_effort: str | None) -> str | None:
    """Map reasoning_effort to the library's thinking level."""
    if reasoning_effort is None:
        return None
    level: str = "off" if reasoning_effort == "none" else reasoning_effort
    try:
        return AIThinkingLevel(level).value
    except ValueError as error:
        raise OpenAIRequestError(
            400,
            f"reasoning_effort {reasoning_effort!r} is not supported.",
            param="reasoning_effort",
            code="unsupported_parameter",
        ) from error


def _provider_options(request: ChatCompletionRequest) -> dict[str, Any] | None:
    """Sampling fields and the thinking level, as library provider options."""
    options: dict[str, Any] = {
        field: getattr(request, field)
        for field in _SAMPLING_FIELDS
        if getattr(request, field) is not None
    }
    thinking: str | None = _thinking(request.reasoning_effort)
    if thinking is not None:
        options["thinking_level"] = thinking
    if _include_reasoning(request):
        options["include_thinking"] = True
    return options or None


def _include_reasoning(request: ChatCompletionRequest) -> bool:
    """Whether the request asked for the model's reasoning text.

    `include_reasoning` is not an OpenAI field. It is the extension other
    OpenAI-compatible gateways use, sent from an OpenAI SDK with
    `extra_body={"include_reasoning": True}`; the text comes back as the
    message's `reasoning_content`.
    """
    # Only a real true: "false" or 1 must not return reasoning, which can
    # repeat the system prompt.
    return (request.model_extra or {}).get("include_reasoning") is True


def _temperature_kwargs(request: ChatCompletionRequest) -> dict[str, Any]:
    """The library's temperature argument, when the request set one."""
    return {} if request.temperature is None else {"temperature": request.temperature}


def _response_schema(response_format: dict[str, Any] | None) -> dict[str, Any] | None:
    """The JSON schema a response_format asks for, or None for text."""
    if response_format is None or response_format.get("type") == "text":
        return None
    if response_format.get("type") == "json_object":
        return {"type": "object"}
    if response_format.get("type") == "json_schema":
        schema: Any = (response_format.get("json_schema") or {}).get("schema")
        if isinstance(schema, dict):
            return schema
    raise OpenAIRequestError(
        400,
        "response_format must be text, json_object, or json_schema with a schema.",
        param="response_format",
    )


def _apply_user(http_request: Request, user: str | None) -> None:
    """Attribute the call to OpenAI's `user` field when X-Caller-Id is absent.

    A grant's attribution comes from the grant, and a user token's from the
    token, so the field is ignored then. The context is this request task's
    own, so it needs no reset.
    """
    if (
        user is None
        or getattr(http_request.state, "run_grant", None) is not None
        or getattr(http_request.state, "user_token", None) is not None
    ):
        return
    if http_request.headers.get(CALLER_ID_HEADER) is not None:
        return
    caller: str | None = sanitize_identifier(user)
    if caller is None:
        return
    context: Any = get_observability_context()
    set_observability_context(
        caller_id=namespaced_caller(
            getattr(http_request.state, "api_key_label", "unauthenticated"), caller
        ),
        session_id=context.session_id,
        workflow_id=context.workflow_id,
        tags=dict(context.tags),
    )


# --- Response shaping --------------------------------------------------------


def openai_usage(usage: Any) -> dict[str, Any]:
    """OpenAI's usage object from the library's token usage.

    Anthropic's 5m and 1h cache writes are counted outside input_tokens and
    are added back. OpenAI's 30m and 12h writes (library 4.17.0) are already
    inside it, so they are not.
    """
    cache_writes: int = (getattr(usage, "cache_write_5m_tokens", None) or 0) + (
        getattr(usage, "cache_write_1h_tokens", None) or 0
    )
    prompt: int = (getattr(usage, "input_tokens", None) or 0) + cache_writes
    completion: int = getattr(usage, "output_tokens", None) or 0
    body: dict[str, Any] = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }
    details: dict[str, int] = {}
    cached: int | None = getattr(usage, "cached_input_tokens", None)
    if cached:
        details["cached_tokens"] = cached
    audio: Any = getattr(usage, "audio_input_tokens", None)
    if isinstance(audio, int) and audio:
        details["audio_tokens"] = audio
    if details:
        body["prompt_tokens_details"] = details
    reasoning: int | None = getattr(usage, "reasoning_tokens", None)
    if reasoning:
        body["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    return body


def report_usage(report: AIRequestCostReport | None) -> dict[str, Any]:
    """OpenAI's usage object summed from a request's billed calls."""
    prompt: int = 0
    completion: int = 0
    for item in report.calls if report is not None else []:
        prompt += item.input_tokens or 0
        completion += item.output_tokens or 0
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


def openai_tool_calls(turn: Any, token: str | None) -> list[dict[str, Any]]:
    """OpenAI tool calls, with the turn's token on the first id."""
    calls: list[dict[str, Any]] = []
    for position, call in enumerate(turn.tool_calls):
        call_id: str = str(call.id)
        if position == 0 and token is not None:
            call_id = f"{call_id}{TOOL_ID_SEPARATOR}{token}"
        calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.input, separators=(",", ":")),
                },
            }
        )
    return calls


def _finish_reason(value: str) -> str:
    """OpenAI's finish_reason for the library's."""
    return _FINISH_REASONS.get(value, "stop")


def _completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex}"


def _json_response(body: dict[str, Any], usd_cost: str | None) -> JSONResponse:
    headers: dict[str, str] = {COST_HEADER: usd_cost} if usd_cost is not None else {}
    return JSONResponse(content=body, headers=headers)


# --- Chat completions --------------------------------------------------------


async def _check_grant_spend(grant: RunGrant, store: RunGrantStore) -> None:
    """Refuse a run that has spent its limit, as the native turn route does."""
    spent: int = await store.spent_picodollars(grant.run_id)
    if spent >= grant.spend_limit_picodollars():
        raise RunGrantSpendLimitError(
            grant.run_id, picodollars_to_usd(spent), str(grant.spend_limit_usd)
        )


def _is_live_stream(
    request: ChatCompletionRequest,
    history: list[dict[str, Any]],
    grant: RunGrant | None,
) -> bool:
    """Whether the library's text stream can serve this request as asked.

    It takes one prompt and a system prompt, and nothing else: no tools, no
    history, no token limit, no sampling options. A grant's spend must be
    recorded per call, which the buffered path does.
    """
    return (
        request.stream
        and grant is None
        and not request.tools
        and request.response_format is None
        and request.max_tokens is None
        and request.max_completion_tokens is None
        and _provider_options(request) is None
        # The prompt stream takes no temperature; the conversation call does.
        and request.temperature is None
        and len(history) == 1
        and history[0].get("role") == "user"
        # Images and files go on the conversation call, which has history.
        and isinstance(history[0].get("content"), str)
        # The prompt stream runs no output guardrail checks.
        and not output_checks_configured()
    )


@router.post("/chat/completions", summary="OpenAI chat completions")
async def chat_completions(
    http_request: Request, request: ChatCompletionRequest
) -> Any:
    """OpenAI chat completions over the library's conversation call."""
    reject_unsupported(request)
    try:
        # The media body limit is for images and PDFs; text keeps the
        # general limit. Covers /openai/v1/responses, which comes here.
        check_text_within_limit(request)
    except TextTooLargeError as error:
        raise OpenAIRequestError(
            413, str(error), param="messages", code="request_too_large"
        ) from error
    grant: RunGrant | None = getattr(http_request.state, "run_grant", None)
    if grant is not None:
        if request.model and parse_model(request.model, "completions") != (
            grant.engine,
            grant.model,
        ):
            raise OpenAIRequestError(
                400,
                "A grant key runs only its granted model; omit model or send "
                f"{grant.engine}:{grant.model}.",
                param="model",
            )
        engine, model = grant.engine, grant.model
    else:
        engine, model = parse_model(request.model, "completions")
    _apply_user(http_request, request.user)
    # OpenAI's own field for a caller's labels. Metadata that breaks the tag
    # rules is left off the events rather than refused: OpenAI accepts it.
    apply_metadata_tags((request.model_extra or {}).get("metadata"))

    system_prompt, history = translate_messages(request.messages, engine)
    tools: list[AITool] | None = translate_tools(request.tools)
    tool_choice: str | None
    tool_choice, tools = translate_tool_choice(request.tool_choice, tools)
    schema: dict[str, Any] | None = _response_schema(request.response_format)
    if schema is not None and tools:
        raise OpenAIRequestError(
            400,
            "response_format with a JSON schema cannot be combined with tools.",
            param="response_format",
        )
    try:
        # A token from /v1/conversations/turn can carry a sealed sandbox id;
        # it is kept only for the caller it was issued to.
        history = verified_sandbox_ids(
            _expand_conversation_tokens(history), _caller_of(http_request)
        )
        validate_tool_results(history)
    except (
        InvalidConversationTokenError,
        InvalidToolResultError,
        SandboxIdError,
    ) as error:
        raise OpenAIRequestError(400, str(error), param="messages") from error

    store: RunGrantStore | None = None
    if grant is not None:
        store = run_grant_store(http_request.app)
        assert store is not None  # the authenticator found the grant in it
        await _check_grant_spend(grant, store)

    scope: ProfileScope | None = await _profile_scope(http_request, engine, model=model)
    client: Any = _client_for(scope, engine, model, may_fall_back(http_request, True))
    max_tokens: int | None = request.max_completion_tokens or request.max_tokens
    include_usage: bool = bool((request.stream_options or {}).get("include_usage"))

    if _is_live_stream(request, history, grant):
        params: AICompletionsPromptParamsBase | None = (
            AICompletionsPromptParamsBase(system_prompt=system_prompt)
            if system_prompt
            else None
        )
        chunks: Iterator[str] = client.send_prompt_streaming(
            history[0]["content"], other_params=params
        )
        return StreamingResponse(
            _live_stream(
                chunks,
                request.model or engine,
                include_usage,
                # Which model served, and its tier, are known once it ends.
                route=lambda report: served_route_of_report(
                    client, engine, model, report
                ),
            ),
            media_type=SSE_MEDIA_TYPE,
            headers=SSE_HEADERS,
        )

    history = shape_tool_results(client, history)
    try:
        # After shaping: a result answering a tool search becomes an item.
        require_known_items(history)
    except HistoryItemError as error:
        raise OpenAIRequestError(400, str(error), param="messages") from error
    # Streamed on the conversation call: history, tools, media, and sampling
    # included. A grant's spend is recorded per turn and a stream skips output
    # guardrail checks, so those run buffered and are sent as chunks below,
    # as is structured output, which has no stream.
    if (
        request.stream
        and grant is None
        and schema is None
        and not output_checks_configured()
    ):
        try:
            # An error before the first event (a refused tool_choice, media
            # the model cannot take, a blocked input) is raised here and
            # answered as the buffered call's 4xx, not as a 200 stream.
            events: AsyncIterator[Any] = await peek_first_event(
                client.asend_conversation_streaming(
                    system_prompt,
                    history,
                    tools=tools,
                    tool_choice=tool_choice,
                    max_response_tokens=max_tokens,
                    provider_options=_provider_options(request),
                    **_temperature_kwargs(request),
                )
            )
        except ValueError as error:
            if tool_choice is None or _FORCED_TOOL_CHOICE not in str(error):
                raise
            raise OpenAIRequestError(
                400, str(error), param="tool_choice", code="unsupported_parameter"
            ) from error
        return StreamingResponse(
            _turn_stream(
                events,
                client=client,
                scope=scope,
                engine=engine,
                model=model,
                model_id=request.model or _model_id(engine, model),
                include_usage=include_usage,
                include_reasoning=_include_reasoning(request),
            ),
            media_type=SSE_MEDIA_TYPE,
            headers=SSE_HEADERS,
        )
    message: dict[str, Any]
    finish: str
    result: Any
    if schema is not None:
        result = await _charged_on_failure(
            client.asend_structured_output(
                None,
                response_schema=schema,
                system_prompt=system_prompt or None,
                messages=history,
                **({"max_response_tokens": max_tokens} if max_tokens else {}),
                provider_options=_provider_options(request),
                **_temperature_kwargs(request),
            ),
            store,
            grant,
        )
        message = {
            "role": "assistant",
            "content": (
                json.dumps(result.data) if result.data is not None else result.raw_text
            ),
        }
        finish = _finish_reason(result.finish_reason.value)
    else:
        try:
            result = await _charged_on_failure(
                client.asend_conversation(
                    system_prompt,
                    history,
                    tools=tools,
                    tool_choice=tool_choice,
                    max_response_tokens=max_tokens,
                    provider_options=_provider_options(request),
                    **_temperature_kwargs(request),
                ),
                store,
                grant,
            )
        except ValueError as error:
            if tool_choice is None or _FORCED_TOOL_CHOICE not in str(error):
                raise
            raise OpenAIRequestError(
                400, str(error), param="tool_choice", code="unsupported_parameter"
            ) from error
        tool_calls: list[dict[str, Any]] = (
            openai_tool_calls(result, _turn_token(client, result))
            if result.tool_calls
            else []
        )
        message = {"role": "assistant", "content": result.text}
        if tool_calls:
            message["tool_calls"] = tool_calls
        # The field OpenAI-compatible servers (DeepSeek, vLLM) use, returned
        # only when the request opted in with include_reasoning.
        reasoning: Any = getattr(result, "thinking_text", None)
        if _include_reasoning(request) and isinstance(reasoning, str) and reasoning:
            message["reasoning_content"] = reasoning
        finish = _finish_reason(result.finish_reason.value)

    route: ServedRoute = served_route_of_result(client, engine, model, result)
    usd_cost: str | None = _usd_cost(
        _pricing_client(client, route, scope), result.usage, result
    )
    if bool(getattr(result, "cache_hit", False)):
        usd_cost = "0"
    if grant is not None and store is not None:
        await _record_run_spend(store, grant, _billed_usd(result, usd_cost))

    completion_id: str = _completion_id()
    created: int = int(time.time())
    # A routed request asked for no model, so it is told the one that
    # answered, as OpenAI names the snapshot behind an alias.
    model_id: str = (
        _model_id(route.engine, route.model)
        if route.routed
        else request.model or _model_id(engine, model)
    )
    usage: dict[str, Any] = openai_usage(result.usage)
    outcome: dict[str, Any] = _outcome(
        route, {**outcome_fields(result), "usd_cost": usd_cost}
    )
    resolution: Any = getattr(result, "temperature", None)
    if resolution is not None and hasattr(resolution, "model_dump"):
        # What the request's temperature became on this engine.
        outcome["temperature"] = resolution.model_dump()
    if request.stream:
        return StreamingResponse(
            _buffered_stream(
                completion_id,
                created,
                model_id,
                message,
                finish,
                usage,
                include_usage,
                outcome,
            ),
            media_type=SSE_MEDIA_TYPE,
            headers={
                **SSE_HEADERS,
                **({COST_HEADER: usd_cost} if usd_cost is not None else {}),
            },
        )
    return _json_response(
        {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": usage,
            OUTCOME_KEY: outcome,
        },
        usd_cost,
    )


def _model_id(engine: str, model: str | None) -> str:
    """The `<engine>:<model>` id, or the bare engine for its default."""
    return f"{engine}:{model}" if model else engine


def _outcome(route: ServedRoute, fields: dict[str, Any]) -> dict[str, Any]:
    """The service's own report on a request, under `OUTCOME_KEY`.

    Args:
        route: Which engine and model answered.
        fields: `route_tier`, `route_method`, `usd_cost`, and `usd_total`,
            and `thinking` when it is known.

    Returns:
        dict[str, Any]: The engine and model that answered, whether a
            fallback did, the routing, and the cost.
    """
    return {
        "engine": route.engine,
        "model": route.model,
        "served_by_fallback": route.served_by_fallback,
        "route_tier": fields.get("route_tier"),
        "route_method": fields.get("route_method"),
        "thinking": fields.get("thinking"),
        "usd_cost": fields.get("usd_cost"),
        "usd_total": fields.get("usd_total"),
    }


def _chunk(
    completion_id: str,
    created: int,
    model_id: str,
    delta: dict[str, Any] | None,
    finish: str | None = None,
    usage: dict[str, Any] | None = None,
    outcome: dict[str, Any] | None = None,
) -> str:
    """One `chat.completion.chunk` frame."""
    body: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": (
            []
            if delta is None
            else [{"index": 0, "delta": delta, "finish_reason": finish}]
        ),
    }
    if usage is not None:
        body["usage"] = usage
    if outcome is not None:
        body[OUTCOME_KEY] = outcome
    return f"data: {json.dumps(body, separators=(',', ':'))}\n\n"


_DONE: Final[str] = "data: [DONE]\n\n"


async def _buffered_stream(
    completion_id: str,
    created: int,
    model_id: str,
    message: dict[str, Any],
    finish: str,
    usage: dict[str, Any],
    include_usage: bool,
    outcome: dict[str, Any],
) -> AsyncIterator[str]:
    """A finished turn sent as OpenAI stream chunks.

    The outcome rides on the stream's last chunk: the usage chunk when the
    caller asked for one, else the finish chunk.
    """
    if message.get("reasoning_content"):
        # Present only when the request set include_reasoning.
        yield _chunk(
            completion_id,
            created,
            model_id,
            {"role": "assistant", "reasoning_content": message["reasoning_content"]},
        )
    yield _chunk(
        completion_id,
        created,
        model_id,
        {"role": "assistant", "content": message.get("content") or ""},
    )
    if message.get("tool_calls"):
        yield _chunk(
            completion_id,
            created,
            model_id,
            {
                "tool_calls": [
                    {"index": position, **call}
                    for position, call in enumerate(message["tool_calls"])
                ]
            },
        )
    yield _chunk(
        completion_id,
        created,
        model_id,
        {},
        finish,
        outcome=None if include_usage else outcome,
    )
    if include_usage:
        yield _chunk(
            completion_id, created, model_id, None, usage=usage, outcome=outcome
        )
    yield _DONE


async def _turn_stream(
    events: AsyncIterator[Any],
    *,
    client: Any,
    scope: ProfileScope | None,
    engine: str,
    model: str | None,
    model_id: str,
    include_usage: bool,
    include_reasoning: bool,
) -> AsyncIterator[str]:
    """A streamed conversation turn as OpenAI stream chunks.

    Text deltas as they arrive (`reasoning_content` deltas too when the
    request asked), then the turn's tool calls whole, the finish chunk, and
    the usage chunk carrying the outcome, then `[DONE]`: the shape the
    buffered stream sends, so the Responses route converts both the same
    way. A silent stretch sends an SSE keepalive comment. A failure goes
    in-band as one error frame: a provider failure's message, or the type of
    any other (see stream_error_detail).
    """
    completion_id: str = _completion_id()
    created: int = int(time.time())
    yield _chunk(completion_id, created, model_id, {"role": "assistant", "content": ""})
    # False until the turn is over: closed before then, it may go unmetered.
    finished: bool = False
    try:
        async for event in with_keepalive(events):
            if event is None:
                yield SSE_KEEPALIVE
                continue
            if event.text:
                yield _chunk(completion_id, created, model_id, {"content": event.text})
            elif event.thinking and include_reasoning:
                yield _chunk(
                    completion_id,
                    created,
                    model_id,
                    {"reasoning_content": event.thinking},
                )
            elif event.turn is not None:
                finished = True
                for frame in _turn_end_chunks(
                    event.turn,
                    client=client,
                    scope=scope,
                    engine=engine,
                    model=model,
                    ids=(completion_id, created, model_id),
                    include_usage=include_usage,
                ):
                    yield frame
    except Exception as error:  # noqa: BLE001 - the status line is already sent
        finished = True
        logger.warning("openai-compatible turn stream failed: %s", type(error).__name__)
        yield "data: " + json.dumps(
            {
                **openai_error_body(502, stream_error_detail(error, "The stream")),
                **_failed_outcome(failed_request_fields(error)),
            }
        ) + "\n\n"
        return
    finally:
        if not finished:
            log_closed_early("An OpenAI-compatible streamed turn", engine, 0)
    yield _DONE


def _turn_end_chunks(
    turn: Any,
    *,
    client: Any,
    scope: ProfileScope | None,
    engine: str,
    model: str | None,
    ids: tuple[str, int, str],
    include_usage: bool,
) -> list[str]:
    """The chunks that close a streamed turn: its tool calls, the finish
    chunk, and the usage chunk, with the outcome on the last of them."""
    completion_id, created, model_id = ids
    frames: list[str] = []
    tool_calls: list[dict[str, Any]] = (
        openai_tool_calls(turn, _turn_token(client, turn)) if turn.tool_calls else []
    )
    if tool_calls:
        frames.append(
            _chunk(
                completion_id,
                created,
                model_id,
                {
                    "tool_calls": [
                        {"index": position, **call}
                        for position, call in enumerate(tool_calls)
                    ]
                },
            )
        )
    route: ServedRoute = served_route_of_result(client, engine, model, turn)
    if route.routed:
        # A routed request asked for no model; its closing chunks name the
        # one that answered, as the buffered response does.
        model_id = _model_id(route.engine, route.model)
    usd_cost: str | None = _usd_cost(
        _pricing_client(client, route, scope), turn.usage, turn
    )
    outcome: dict[str, Any] = _outcome(
        route, {**outcome_fields(turn), "usd_cost": usd_cost}
    )
    resolution: Any = getattr(turn, "temperature", None)
    if resolution is not None and hasattr(resolution, "model_dump"):
        outcome["temperature"] = resolution.model_dump()
    finish: str = _finish_reason(turn.finish_reason.value)
    frames.append(
        _chunk(
            completion_id,
            created,
            model_id,
            {},
            finish,
            outcome=None if include_usage else outcome,
        )
    )
    if include_usage:
        frames.append(
            _chunk(
                completion_id,
                created,
                model_id,
                None,
                usage=openai_usage(turn.usage),
                outcome=outcome,
            )
        )
    return frames


async def _live_stream(
    chunks: Iterator[str],
    model_id: str,
    include_usage: bool,
    route: Callable[[AIRequestCostReport | None], ServedRoute],
) -> AsyncIterator[str]:
    """The library's text stream as OpenAI stream chunks.

    The status line is already sent when a chunk fails, so a failure goes
    in-band as one error frame and the stream ends without `[DONE]`. The
    frame names the exception type, never its message, which can quote the
    prompt.

    The last chunk carries the outcome, read from the request cost report
    once the stream has ended. A stream does not report the thinking level.
    """
    completion_id: str = _completion_id()
    created: int = int(time.time())
    yield _chunk(completion_id, created, model_id, {"role": "assistant", "content": ""})
    report: AIRequestCostReport | None = None
    try:
        with request_cost_scope("send_prompt_streaming") as scope:
            async for text in iterate_in_one_context(chunks):
                if text:
                    yield _chunk(completion_id, created, model_id, {"content": text})
        report = scope.report
    except Exception as error:  # noqa: BLE001 - the status line is already sent
        logger.warning("openai-compatible stream failed: %s", type(error).__name__)
        yield "data: " + json.dumps(
            {
                **openai_error_body(502, f"The stream failed: {type(error).__name__}."),
                **_failed_outcome(failed_request_fields(error)),
            }
        ) + "\n\n"
        return
    outcome: dict[str, Any] = _outcome(route(report), report_outcome_fields(report))
    yield _chunk(
        completion_id,
        created,
        model_id,
        {},
        "stop",
        outcome=None if include_usage else outcome,
    )
    if include_usage:
        yield _chunk(
            completion_id,
            created,
            model_id,
            None,
            usage=report_usage(report),
            outcome=outcome,
        )
    yield _DONE


# --- Embeddings and models ---------------------------------------------------


def _embedding_value(vector: list[float], encoding_format: str) -> list[float] | str:
    """A vector as floats, or as base64 of little-endian float32."""
    if encoding_format == "float":
        return vector
    return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")


@router.post("/embeddings", summary="OpenAI embeddings")
async def embeddings(http_request: Request, request: EmbeddingsCompatRequest) -> Any:
    """OpenAI embeddings over the library's batch embeddings call."""
    engine, model = parse_model(request.model, "embeddings")
    inputs: list[Any] = (
        [request.input] if isinstance(request.input, str) else request.input
    )
    if not inputs or not all(isinstance(item, str) for item in inputs):
        raise OpenAIRequestError(
            400,
            "input must be a string or a non-empty list of strings; token arrays "
            "are not supported.",
            param="input",
        )
    if request.dimensions is not None:
        raise OpenAIRequestError(
            400,
            "dimensions is not supported; the engine's configured dimensions apply.",
            param="dimensions",
            code="unsupported_parameter",
        )
    _apply_user(http_request, request.user)
    profile: ProfileScope | None = await _profile_scope(
        http_request, engine, model=model
    )
    client: Any = get_embeddings_client(engine, model, scope=profile)
    with request_cost_scope("generate_embeddings_batch") as scope:
        results: list[dict[str, Any]] = await _embed_batch(client, inputs)
    report: AIRequestCostReport | None = scope.report
    prompt_tokens: int = report_usage(report)["prompt_tokens"]
    usd_cost: str | None = (
        str(report.total_usd)
        if report is not None and report.calls and not report.unpriced_calls
        else None
    )
    return _json_response(
        {
            "object": "list",
            "data": [
                {
                    "object": "embedding",
                    "index": index,
                    "embedding": _embedding_value(
                        _vector_from(result), request.encoding_format
                    ),
                }
                for index, result in enumerate(results)
            ],
            "model": request.model,
            "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens},
        },
        usd_cost,
    )


def _configured_ids(config: Any | None) -> list[str]:
    """Model ids from the deployment's models.json selections."""
    ids: list[str] = []
    for section in ("completions", "embeddings"):
        selection: Any = getattr(config, section, None) if config is not None else None
        engine: Any = getattr(selection, "engine", None)
        if engine:
            model: Any = getattr(selection, "model", None)
            ids.append(f"{engine}:{model}" if model else str(engine))
    return ids


def _read_engine_model_ids() -> list[str]:
    """`<engine>:<model>` for every model each listed engine names.

    The names come from the engine's pooled client, as `/v1/models` reads
    them, so the two lists agree. An engine whose client cannot be built
    here, for want of a key or an extra, is left out rather than failing
    the whole list.
    """
    ids: list[str] = []
    for engine in LISTED_MODEL_ENGINES:
        try:
            client: Any = get_completions_client(engine, None)
            names: list[str] = AIFactory.list_completion_models(client)
        except Exception as error:  # noqa: BLE001 - one engine must not empty the list
            logger.info("model list skips %s: %s", engine, type(error).__name__)
            continue
        ids.extend(f"{engine}:{name}" for name in names)
    return ids


# (monotonic expiry, ids): building a client can cost a provider round trip,
# so the engines' lists are read at most once per MODEL_LIST_TTL_SECONDS.
_engine_model_ids_cache: tuple[float, list[str]] | None = None


def _engine_model_ids() -> list[str]:
    """The engines' `<engine>:<model>` ids, read again once they expire."""
    global _engine_model_ids_cache
    now: float = time.monotonic()
    cached: tuple[float, list[str]] | None = _engine_model_ids_cache
    if cached is not None and cached[0] > now:
        return cached[1]
    ids: list[str] = _read_engine_model_ids()
    _engine_model_ids_cache = (now + MODEL_LIST_TTL_SECONDS, ids)
    return ids


def reset_model_list_cache() -> None:
    """Forget the engines' model lists; the next listing reads them again."""
    global _engine_model_ids_cache
    _engine_model_ids_cache = None


@router.get("/models", summary="OpenAI model list")
async def list_models() -> JSONResponse:
    """The model ids chat completions and embeddings accept: the
    deployment's configured models, `auto` for difficulty routing, every
    completions and embeddings engine bare for its default model, and
    `<engine>:<model>` for each model the claude, openai, openai-responses,
    google-gemini and bedrock engines name. Ids the deployment's allow and
    deny lists refuse are left out."""
    from ai_api_unified.ai_provider_registry import DICT_TUPLE_AI_PROVIDER_REGISTRY

    config: Any | None = deployment_models_config()
    engine_ids: list[str] = [
        engine
        for capability, engine in DICT_TUPLE_AI_PROVIDER_REGISTRY
        if capability in ("completions", "embeddings")
    ]
    engine_ids += await run_in_threadpool(_engine_model_ids)
    policy: Any = getattr(config, "policy", None)
    ids: list[str] = [*_configured_ids(config), AUTO_ENGINE]
    for model_id in engine_ids:
        engine, _, model = model_id.partition(":")
        if policy is None or policy.is_allowed(engine, model):
            ids.append(model_id)
    return JSONResponse(
        content={
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": 0,
                    "owned_by": "ai-api-unified",
                }
                for model_id in dict.fromkeys(ids)
            ],
        }
    )
