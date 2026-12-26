# src/ai_api_unified_http/openai_responses.py

"""
OpenAI's Responses API at /openai/v1/responses.

OpenAI's SDKs and its Agents SDK now call the Responses API by default. Each
request is translated to the equivalent chat completions request and run by
the chat route in openai_compat.py, so profiles, routing, run grants, user
tokens, images, fallbacks, guardrails, and cost behave exactly as they do
there. The chat result, or its stream, is then translated back.

The service keeps no state, so what needs stored responses is refused by
name: `previous_response_id`, `conversation`, and `background`. A caller
carries the conversation itself by sending the earlier output items back in
`input`, which the SDKs support. Function calls round-trip as on the chat
route: the first `call_id` of a turn carries the turn after `~`, and the
caller sends it back unchanged.

Only function tools are supported; OpenAI's built-in tools (web search, file
search, code interpreter, and others) run on OpenAI's side and have no
equivalent here.
"""

import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any, Final

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, ValidationError

from .openai_compat import (
    COST_HEADER,
    OUTCOME_KEY,
    PREFIX,
    ChatCompletionRequest,
    OpenAIRequestError,
    chat_completions,
)
from .streaming import SSE_HEADERS, SSE_MEDIA_TYPE

RESPONSES_PATH: Final[str] = f"{PREFIX}/responses"

# Request fields that need state this service does not keep, or tools it does
# not run. A silent drop would change what the caller asked for.
_UNSUPPORTED_FIELDS: Final[dict[str, str]] = {
    "previous_response_id": (
        "previous_response_id is not supported: responses are not stored. Send "
        "the earlier output items back in input instead."
    ),
    "conversation": "conversation is not supported: conversations are not stored.",
    "background": "background is not supported: responses are not stored.",
    "prompt": "prompt templates are not supported.",
}

# Chat request names in an error's `param`, renamed to this request's.
_PARAM_NAMES: Final[tuple[tuple[str, str], ...]] = (
    ("messages", "input"),
    ("max_completion_tokens", "max_output_tokens"),
    ("max_tokens", "max_output_tokens"),
    ("response_format", "text.format"),
    ("reasoning_effort", "reasoning.effort"),
)

_INCOMPLETE_REASONS: Final[dict[str, str]] = {
    "length": "max_output_tokens",
    "content_filter": "content_filter",
}

router: APIRouter = APIRouter(prefix=PREFIX, tags=["openai-compatible"])


class ResponsesRequest(BaseModel):
    """OpenAI's Responses request. Unknown fields are allowed through, so a
    newer harmless field does not break a client."""

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    input: str | list[dict[str, Any]]
    instructions: str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    max_output_tokens: int | None = None
    reasoning: dict[str, Any] | None = None
    text: dict[str, Any] | None = None
    temperature: float | None = None
    top_p: float | None = None
    parallel_tool_calls: bool | None = None
    stream: bool = False
    user: str | None = None
    safety_identifier: str | None = None


# --- Request translation -----------------------------------------------------


def _refuse(message: str, param: str | None = None) -> OpenAIRequestError:
    return OpenAIRequestError(400, message, param=param, code="unsupported_parameter")


def _content_parts(content: Any, where: str) -> str | list[dict[str, Any]]:
    """Responses content parts as chat content parts."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise OpenAIRequestError(
            400, f"{where} must be a string or a list.", param=where
        )
    parts: list[dict[str, Any]] = []
    for position, part in enumerate(content):
        kind: Any = part.get("type") if isinstance(part, dict) else None
        if kind in ("input_text", "output_text", "text"):
            parts.append({"type": "text", "text": part.get("text", "")})
        elif kind == "input_image":
            parts.append(
                {"type": "image_url", "image_url": {"url": part.get("image_url")}}
            )
        elif kind == "input_file":
            parts.append(
                {
                    "type": "file",
                    "file": {
                        key: part[key]
                        for key in ("file_data", "file_id", "filename")
                        if key in part
                    },
                }
            )
        elif kind == "refusal":
            parts.append({"type": "text", "text": part.get("refusal", "")})
        else:
            raise _refuse(
                f"{where}[{position}]: content of type {kind!r} is not supported.",
                f"{where}[{position}]",
            )
    return parts


def chat_messages(body: ResponsesRequest) -> list[dict[str, Any]]:
    """The chat messages a Responses request's instructions and input make.

    Consecutive function calls become one assistant message with several tool
    calls, as the chat route expects them.
    """
    messages: list[dict[str, Any]] = []
    if body.instructions:
        messages.append({"role": "system", "content": body.instructions})
    if isinstance(body.input, str):
        messages.append({"role": "user", "content": body.input})
        return messages
    for index, item in enumerate(body.input):
        where: str = f"input[{index}]"
        kind: Any = item.get("type", "message")
        if kind == "message":
            messages.append(
                {
                    "role": item.get("role", "user"),
                    "content": _content_parts(item.get("content"), f"{where}.content"),
                }
            )
        elif kind == "function_call":
            call: dict[str, Any] = {
                "id": item.get("call_id", ""),
                "type": "function",
                "function": {
                    "name": item.get("name", ""),
                    "arguments": item.get("arguments", "{}"),
                },
            }
            last: dict[str, Any] | None = messages[-1] if messages else None
            if (
                last is not None
                and last["role"] == "assistant"
                and "tool_calls" in last
            ):
                last["tool_calls"].append(call)
            else:
                messages.append(
                    {"role": "assistant", "content": None, "tool_calls": [call]}
                )
        elif kind == "function_call_output":
            output: Any = item.get("output", "")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item.get("call_id", ""),
                    "content": (
                        output if isinstance(output, str) else json.dumps(output)
                    ),
                }
            )
        elif kind == "reasoning":
            # A reasoning item from an earlier output. The turn it belongs to
            # is replayed from the function call's id, so it carries nothing
            # the service needs.
            continue
        else:
            raise _refuse(f"{where}: items of type {kind!r} are not supported.", where)
    return messages


def chat_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Responses function tools as chat tools; any other tool is refused."""
    if tools is None:
        return None
    converted: list[dict[str, Any]] = []
    for index, tool in enumerate(tools):
        if tool.get("type") != "function":
            raise _refuse(
                f"tools[{index}]: {tool.get('type')!r} tools are OpenAI's own and "
                "are not supported; only function tools are.",
                f"tools[{index}]",
            )
        converted.append(
            {
                "type": "function",
                "function": {
                    key: tool[key]
                    for key in ("name", "description", "parameters")
                    if key in tool
                },
            }
        )
    return converted


def chat_tool_choice(choice: str | dict[str, Any] | None) -> Any:
    """Responses tool_choice as chat's."""
    if isinstance(choice, dict) and choice.get("type") == "function":
        return {"type": "function", "function": {"name": choice.get("name")}}
    if isinstance(choice, dict):
        raise _refuse(
            "tool_choice names a tool type that is not supported.", "tool_choice"
        )
    return choice


def chat_response_format(text: dict[str, Any] | None) -> dict[str, Any] | None:
    """Responses `text.format` as chat's response_format."""
    fmt: Any = (text or {}).get("format")
    if not isinstance(fmt, dict) or fmt.get("type") in (None, "text"):
        return None
    if fmt.get("type") == "json_schema":
        return {
            "type": "json_schema",
            "json_schema": {
                "name": fmt.get("name", "output"),
                "schema": fmt.get("schema"),
            },
        }
    return {"type": fmt.get("type")}


def to_chat_request(body: ResponsesRequest) -> ChatCompletionRequest:
    """The chat request that does what a Responses request asks.

    Raises:
        OpenAIRequestError: 400 for a field that needs stored state, a tool
            type the service does not run, or an input item it cannot read.
    """
    extra: dict[str, Any] = body.model_extra or {}
    for field, message in _UNSUPPORTED_FIELDS.items():
        if extra.get(field) not in (None, False):
            raise _refuse(message, field)
    try:
        return ChatCompletionRequest(
            model=body.model,
            messages=chat_messages(body),
            tools=chat_tools(body.tools),
            tool_choice=chat_tool_choice(body.tool_choice),
            max_completion_tokens=body.max_output_tokens,
            response_format=chat_response_format(body.text),
            reasoning_effort=(body.reasoning or {}).get("effort"),
            temperature=body.temperature,
            top_p=body.top_p,
            parallel_tool_calls=body.parallel_tool_calls,
            stream=body.stream,
            # Always: the usage chunk carries the outcome the last event needs.
            stream_options={"include_usage": True} if body.stream else None,
            user=body.user or body.safety_identifier,
            # Carried for the chat route, which takes it as the call's tags.
            **({"metadata": extra["metadata"]} if "metadata" in extra else {}),
            # A reasoning summary is Responses' opt-in for reasoning text.
            **(
                {"include_reasoning": True}
                if (body.reasoning or {}).get("summary") not in (None, "none")
                else {}
            ),
        )
    except ValidationError as error:
        # An input item the chat shape cannot hold, such as an unknown role.
        first: dict[str, Any] = error.errors()[0]
        raise OpenAIRequestError(
            400, f"input: {first.get('msg', 'invalid')}.", param="input"
        ) from error


# --- Response translation ----------------------------------------------------


def _response_id() -> str:
    return f"resp_{uuid.uuid4().hex}"


def _item_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def responses_usage(usage: dict[str, Any] | None) -> dict[str, Any]:
    """Chat usage as Responses usage."""
    usage = usage or {}
    return {
        "input_tokens": usage.get("prompt_tokens", 0),
        "input_tokens_details": {
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get(
                "cached_tokens", 0
            )
        },
        "output_tokens": usage.get("completion_tokens", 0),
        "output_tokens_details": {
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
                "reasoning_tokens", 0
            )
        },
        "total_tokens": usage.get("total_tokens", 0),
    }


def _message_item(text: str, status: str = "completed") -> dict[str, Any]:
    return {
        "type": "message",
        "id": _item_id("msg"),
        "role": "assistant",
        "status": status,
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _function_call_item(call: dict[str, Any]) -> dict[str, Any]:
    function: dict[str, Any] = call.get("function") or {}
    return {
        "type": "function_call",
        "id": _item_id("fc"),
        "call_id": call.get("id", ""),
        "name": function.get("name", ""),
        "arguments": function.get("arguments", "{}"),
        "status": "completed",
    }


def _response_body(
    response_id: str,
    created_at: int,
    model: str,
    output: list[dict[str, Any]],
    finish: str | None,
    usage: dict[str, Any] | None,
    outcome: dict[str, Any] | None,
    status: str | None = None,
) -> dict[str, Any]:
    """A Responses `response` object."""
    incomplete: str | None = _INCOMPLETE_REASONS.get(finish or "")
    body: dict[str, Any] = {
        "id": response_id,
        "object": "response",
        "created_at": created_at,
        "status": status or ("incomplete" if incomplete else "completed"),
        "model": model,
        "output": output,
        "incomplete_details": {"reason": incomplete} if incomplete else None,
        "error": None,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": responses_usage(usage) if usage is not None else None,
    }
    if outcome is not None:
        body[OUTCOME_KEY] = outcome
    return body


def from_chat_body(chat: dict[str, Any]) -> dict[str, Any]:
    """A buffered chat completion as a Responses `response`."""
    choice: dict[str, Any] = (chat.get("choices") or [{}])[0]
    message: dict[str, Any] = choice.get("message") or {}
    output: list[dict[str, Any]] = []
    reasoning: Any = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        # Present only when the request asked for a reasoning summary.
        output.append(
            {
                "type": "reasoning",
                "id": f"rs_{uuid.uuid4().hex}",
                "summary": [{"type": "summary_text", "text": reasoning}],
            }
        )
    if message.get("content") or not message.get("tool_calls"):
        output.append(_message_item(message.get("content") or ""))
    output.extend(_function_call_item(call) for call in message.get("tool_calls") or [])
    return _response_body(
        _response_id(),
        int(chat.get("created", time.time())),
        chat.get("model", ""),
        output,
        choice.get("finish_reason"),
        chat.get("usage"),
        chat.get(OUTCOME_KEY),
    )


def _rename_param(param: str | None) -> str | None:
    if param is None:
        return None
    for chat_name, responses_name in _PARAM_NAMES:
        if param.startswith(chat_name):
            return responses_name
    return param


# --- Streaming ---------------------------------------------------------------


class _EventWriter:
    """Numbers and frames Responses stream events."""

    def __init__(self) -> None:
        self.sequence: int = 0

    def __call__(self, event_type: str, **fields: Any) -> str:
        payload: dict[str, Any] = {
            "type": event_type,
            "sequence_number": self.sequence,
            **fields,
        }
        self.sequence += 1
        return f"event: {event_type}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"


async def from_chat_stream(chunks: AsyncIterator[Any]) -> AsyncIterator[str]:
    """A chat completion stream as a Responses event stream.

    Works on the chat route's live stream and on its buffered one: both send
    text deltas, then any tool calls whole, then the finish chunk, then the
    usage chunk carrying the outcome, then `[DONE]`. A failure frame from a
    live stream becomes `error` and `response.failed`.
    """
    emit: _EventWriter = _EventWriter()
    response_id: str = _response_id()
    created_at: int = int(time.time())
    model: str = ""
    output: list[dict[str, Any]] = []
    message: dict[str, Any] | None = None
    text_parts: list[str] = []
    finish: str | None = None
    usage: dict[str, Any] | None = None
    outcome: dict[str, Any] | None = None
    started: bool = False
    reasoning_id: str | None = None
    reasoning_parts: list[str] = []

    def open_reasoning() -> list[str]:
        """Start the reasoning item a `reasoning_content` delta belongs to."""
        nonlocal reasoning_id, reasoning_parts
        if reasoning_id is not None:
            return []
        reasoning_id = f"rs_{uuid.uuid4().hex}"
        reasoning_parts = []
        return [
            emit(
                "response.output_item.added",
                output_index=len(output),
                item={"type": "reasoning", "id": reasoning_id, "summary": []},
            ),
            emit(
                "response.reasoning_summary_part.added",
                item_id=reasoning_id,
                output_index=len(output),
                summary_index=0,
                part={"type": "summary_text", "text": ""},
            ),
        ]

    def close_reasoning() -> list[str]:
        """Finish the open reasoning item, as buffered Responses returns it."""
        nonlocal reasoning_id
        if reasoning_id is None:
            return []
        index: int = len(output)
        text: str = "".join(reasoning_parts)
        part: dict[str, Any] = {"type": "summary_text", "text": text}
        item: dict[str, Any] = {
            "type": "reasoning",
            "id": reasoning_id,
            "summary": [part],
        }
        frames: list[str] = [
            emit(
                "response.reasoning_summary_text.done",
                item_id=reasoning_id,
                output_index=index,
                summary_index=0,
                text=text,
            ),
            emit(
                "response.reasoning_summary_part.done",
                item_id=reasoning_id,
                output_index=index,
                summary_index=0,
                part=part,
            ),
            emit("response.output_item.done", output_index=index, item=item),
        ]
        output.append(item)
        reasoning_id = None
        return frames

    def close_message() -> list[str]:
        nonlocal message
        if message is None:
            return []
        index: int = len(output)
        text: str = "".join(text_parts)
        message["content"][0]["text"] = text
        message["status"] = "completed"
        output.append(message)
        frames: list[str] = [
            emit(
                "response.output_text.done",
                item_id=message["id"],
                output_index=index,
                content_index=0,
                text=text,
            ),
            emit(
                "response.content_part.done",
                item_id=message["id"],
                output_index=index,
                content_index=0,
                part=message["content"][0],
            ),
            emit("response.output_item.done", output_index=index, item=message),
        ]
        message = None
        return frames

    buffer: str = ""
    async for raw in chunks:
        buffer += raw.decode() if isinstance(raw, bytes) else raw
        while "\n\n" in buffer:
            frame, buffer = buffer.split("\n\n", 1)
            if frame.startswith(":"):
                # An SSE keepalive comment: passed on, so this client's
                # connection stays alive too.
                yield frame + "\n\n"
                continue
            data: str = frame.removeprefix("data: ").strip()
            if data == "[DONE]":
                for line in [*close_reasoning(), *close_message()]:
                    yield line
                yield emit(
                    "response.completed",
                    response=_response_body(
                        response_id, created_at, model, output, finish, usage, outcome
                    ),
                )
                return
            chunk: dict[str, Any] = json.loads(data)
            if "error" in chunk and "choices" not in chunk:
                failure: dict[str, Any] = chunk["error"]
                # OpenAI's error event: its own `type` is the event's, so the
                # error body's `type` is not carried over.
                yield emit(
                    "error",
                    code=failure.get("code"),
                    message=failure.get("message", "The stream failed."),
                    param=failure.get("param"),
                )
                yield emit(
                    "response.failed",
                    response={
                        **_response_body(
                            response_id,
                            created_at,
                            model,
                            output,
                            None,
                            None,
                            chunk.get(OUTCOME_KEY),
                        ),
                        "status": "failed",
                        "error": chunk["error"],
                    },
                )
                return
            model = chunk.get("model", model)
            if not started:
                started = True
                shell: dict[str, Any] = _response_body(
                    response_id, created_at, model, [], None, None, None, "in_progress"
                )
                yield emit("response.created", response=shell)
                yield emit("response.in_progress", response=shell)
            usage = chunk.get("usage") or usage
            outcome = chunk.get(OUTCOME_KEY) or outcome
            for choice in chunk.get("choices") or []:
                delta: dict[str, Any] = choice.get("delta") or {}
                finish = choice.get("finish_reason") or finish
                reasoning: Any = delta.get("reasoning_content")
                if reasoning:
                    # Present only when the request asked for a summary.
                    for line in open_reasoning():
                        yield line
                    reasoning_parts.append(reasoning)
                    yield emit(
                        "response.reasoning_summary_text.delta",
                        item_id=reasoning_id,
                        output_index=len(output),
                        summary_index=0,
                        delta=reasoning,
                    )
                content: Any = delta.get("content")
                if content:
                    for line in close_reasoning():
                        yield line
                    if message is None:
                        message = _message_item("", status="in_progress")
                        text_parts = []
                        yield emit(
                            "response.output_item.added",
                            output_index=len(output),
                            item={**message, "content": []},
                        )
                        yield emit(
                            "response.content_part.added",
                            item_id=message["id"],
                            output_index=len(output),
                            content_index=0,
                            part={"type": "output_text", "text": "", "annotations": []},
                        )
                    text_parts.append(content)
                    yield emit(
                        "response.output_text.delta",
                        item_id=message["id"],
                        output_index=len(output),
                        content_index=0,
                        delta=content,
                    )
                for call in delta.get("tool_calls") or []:
                    for line in [*close_reasoning(), *close_message()]:
                        yield line
                    item: dict[str, Any] = _function_call_item(call)
                    index = len(output)
                    yield emit(
                        "response.output_item.added",
                        output_index=index,
                        item={**item, "arguments": "", "status": "in_progress"},
                    )
                    yield emit(
                        "response.function_call_arguments.delta",
                        item_id=item["id"],
                        output_index=index,
                        delta=item["arguments"],
                    )
                    yield emit(
                        "response.function_call_arguments.done",
                        item_id=item["id"],
                        output_index=index,
                        arguments=item["arguments"],
                    )
                    output.append(item)
                    yield emit(
                        "response.output_item.done", output_index=index, item=item
                    )


# --- Route -------------------------------------------------------------------


@router.post("/responses", summary="OpenAI Responses API")
async def create_response(http_request: Request, body: ResponsesRequest) -> Any:
    """OpenAI's Responses API, served by the chat completions route."""
    chat_request: ChatCompletionRequest = to_chat_request(body)
    try:
        result: Any = await chat_completions(http_request, chat_request)
    except OpenAIRequestError as error:
        error.param = _rename_param(error.param)
        raise
    if isinstance(result, StreamingResponse):
        return StreamingResponse(
            from_chat_stream(result.body_iterator),
            media_type=SSE_MEDIA_TYPE,
            headers=SSE_HEADERS,
        )
    chat: dict[str, Any] = json.loads(result.body)
    headers: dict[str, str] = (
        {COST_HEADER: result.headers[COST_HEADER]}
        if COST_HEADER in result.headers
        else {}
    )
    return JSONResponse(content=from_chat_body(chat), headers=headers)
