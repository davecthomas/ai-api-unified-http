# src/ai_api_unified_http/sandbox_ids.py

"""
A provider code sandbox carried across turns, only by the caller it ran for.

When a model runs code, the provider keeps the files in a sandbox (a
container) for later turns, and the conversation's history names it:

- Claude: library 4.15.0 puts a `container_id` key on the assistant message
  of an unfinished turn, and sends the next request in that sandbox.
- OpenAI: the library sends the turn's output items back verbatim. A
  `code_interpreter_call` item carries `container_id`, a hosted `shell_call`
  carries `environment.container_id`, and a file the code wrote is cited
  with a `container_id`. With an automatic container, OpenAI reuses an
  active one that an earlier item in the context used.

Every caller shares this service's provider keys, so any sandbox id works for
any of them: a caller who sent another caller's id would reach that caller's
files. History is the caller's to send, and a conversation token is not
signed, so the service cannot take a `container_id` on trust.

So each id leaves the service with a seal beside it: HMAC-SHA256, under the
user token signing key (`HTTP_USER_TOKEN_SECRETS`), over the caller's label
and the id. On the way back in, a `container_id` is kept only when its seal
verifies for the same caller, and every seal is removed before the history
reaches the library. One that does not verify is handled by where it sits:

- On a Claude assistant message it is removed, and the next turn starts a
  fresh sandbox.
- Anywhere else (an OpenAI item) the history is refused with
  SandboxIdError. OpenAI needs the id to replay the item, and removing the
  item can strand the reasoning or output that belongs with it, so there is
  no safe edit to make.

A deployment with no signing key seals nothing and lets no id out, so its
Claude turns that ran code start a fresh sandbox on the next one.
builtin_tools.py refuses OpenAI's sandbox tools on such a deployment, since a
history without their ids could not be replayed.

Only items the model wrote are read: assistant messages and provider output
items, at any depth. What the caller wrote (user, system and tool messages,
tool results, function outputs) is passed on untouched, so a caller's own
data that happens to use the name `container_id` is never changed.
"""

import hmac
import logging
from collections.abc import Callable
from hashlib import sha256
from typing import Any, Final

from .user_tokens import signing_keys

CONTAINER_ID_KEY: Final[str] = "container_id"
SEAL_KEY: Final[str] = "container_seal"
_ASSISTANT: Final[str] = "assistant"
# Messages and items the caller wrote, which can hold its own data.
_CALLER_ROLES: Final[frozenset[str]] = frozenset(
    {"user", "system", "developer", "tool"}
)
_CALLER_TYPES: Final[frozenset[str]] = frozenset(
    {"tool_result", "function_call_output", "custom_tool_call_output"}
)
# Keeps a sandbox seal from ever matching a user token's signature.
_DOMAIN: Final[bytes] = b"ai-api-unified-http sandbox id v1\x00"

logger: Final[logging.Logger] = logging.getLogger(__name__)

Node = dict[str, Any]


class SandboxIdError(ValueError):
    """A history names a provider sandbox that was not issued to the caller."""


def sandbox_ids_kept() -> bool:
    """Whether this deployment can seal sandbox ids, and so let them out."""
    return bool(signing_keys())


def _seal(key: bytes, caller: str, container_id: str) -> str:
    """The seal for one caller's sandbox id under one key."""
    message: bytes = (
        _DOMAIN + caller.encode("utf-8") + b"\x00" + container_id.encode("utf-8")
    )
    return hmac.new(key, message, sha256).hexdigest()


def _model_written(item: Any) -> bool:
    """Whether a history entry is one the model wrote: assistant or output."""
    if not isinstance(item, dict):
        return False
    return (
        item.get("role") not in _CALLER_ROLES and item.get("type") not in _CALLER_TYPES
    )


def _rebuilt(value: Any, visit: Callable[[Node, bool], Node], top: bool) -> Any:
    """A copy of a JSON value with `visit` applied to every object, inside out.

    `visit` is told whether the object is the history entry itself.
    """
    if isinstance(value, dict):
        return visit(
            {key: _rebuilt(inner, visit, False) for key, inner in value.items()},
            top,
        )
    if isinstance(value, list):
        return [_rebuilt(inner, visit, False) for inner in value]
    return value


def _each_model_item(
    messages: list[dict[str, Any]], visit: Callable[[Node, bool], Node]
) -> list[dict[str, Any]]:
    """The history with `visit` applied throughout the items the model wrote."""
    return [
        _rebuilt(message, visit, True) if _model_written(message) else message
        for message in messages
    ]


def _sandbox_id(node: Node) -> str | None:
    """The object's sandbox id, when it names one."""
    container_id: Any = node.get(CONTAINER_ID_KEY)
    return container_id if isinstance(container_id, str) and container_id else None


def _without(node: Node, *keys: str) -> Node:
    """The object without the given keys."""
    return {key: value for key, value in node.items() if key not in keys}


def seal_sandbox_ids(
    messages: list[dict[str, Any]], caller: str
) -> list[dict[str, Any]]:
    """Seal every sandbox id in a turn's messages for the caller.

    Args:
        messages: What `extend_messages_with_turn` appended for the turn.
        caller: The label the request is attributed to.

    Returns:
        list[dict[str, Any]]: The messages, each `container_id` sealed, or
            removed when the deployment has no signing key.
    """
    keys: list[bytes] = signing_keys()

    def visit(node: Node, top: bool) -> Node:
        container_id: str | None = _sandbox_id(node)
        if container_id is None:
            return node
        rest: Node = _without(node, CONTAINER_ID_KEY, SEAL_KEY)
        if not keys:
            return rest
        return {
            **rest,
            CONTAINER_ID_KEY: container_id,
            SEAL_KEY: _seal(keys[0], caller, container_id),
        }

    return _each_model_item(messages, visit)


def verified_sandbox_ids(
    messages: list[dict[str, Any]], caller: str
) -> list[dict[str, Any]]:
    """Keep each sandbox id in a history only when it was sealed for the caller.

    Args:
        messages: The history, conversation tokens already expanded.
        caller: The label the request is attributed to.

    Returns:
        list[dict[str, Any]]: The history with every seal removed from what
            the model wrote, and an unverified id removed from a Claude
            assistant message.

    Raises:
        SandboxIdError: An id anywhere else does not verify for the caller.
    """
    keys: list[bytes] = signing_keys()

    def visit(node: Node, top: bool) -> Node:
        container_id: str | None = _sandbox_id(node)
        if container_id is None:
            return _without(node, SEAL_KEY) if SEAL_KEY in node else node
        seal: Any = node.get(SEAL_KEY)
        rest: Node = _without(node, CONTAINER_ID_KEY, SEAL_KEY)
        if isinstance(seal, str) and any(
            hmac.compare_digest(_seal(key, caller, container_id), seal) for key in keys
        ):
            return {**rest, CONTAINER_ID_KEY: container_id}
        if top and node.get("role") == _ASSISTANT:
            logger.info("dropped a sandbox id the caller was not issued")
            return rest
        raise SandboxIdError(
            "The history names a code sandbox (container_id) that was not "
            "issued to this caller. Send the history as this service returned "
            "it, or start a new conversation."
        )

    return _each_model_item(messages, visit)


def without_sandbox_ids(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A turn's messages with no sandbox id, for a route that names no caller."""

    def visit(node: Node, top: bool) -> Node:
        if CONTAINER_ID_KEY not in node and SEAL_KEY not in node:
            return node
        return _without(node, CONTAINER_ID_KEY, SEAL_KEY)

    return _each_model_item(messages, visit)
