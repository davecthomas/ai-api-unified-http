# src/ai_api_unified_http/sandbox_ids.py

"""
A provider code sandbox carried across turns, only by the caller it ran for.

When a model runs code, the provider keeps the files in a sandbox (a
container) for later turns, and the conversation's history names it:

- Claude: library 4.15.0 takes a `container_id` key off the top of an
  assistant message and sends the next request in that sandbox.
- OpenAI: the library sends the turn's output items back verbatim. A
  `code_interpreter_call` item carries `container_id`, a hosted `shell_call`
  carries `environment.container_id`, and a file the code wrote is cited
  with a `container_file_citation`. With an automatic container, OpenAI
  reuses an active one that an earlier item in the context used.

Every caller shares this service's provider keys, so any sandbox id works for
any of them: a caller who sent another caller's id would reach that caller's
files. History is the caller's to send, and a conversation token is not
signed, so the service cannot take a `container_id` on trust.

So each id leaves the service with a seal beside it: HMAC-SHA256, under the
user token signing key (`HTTP_USER_TOKEN_SECRETS`), over the caller's label
and the id. On the way back in, a `container_id` is kept only when its seal
verifies for the same caller, and every seal is removed before the history
reaches the library. One that does not verify is handled by where it sits:

- On top of an assistant message it is removed, and the next Claude turn
  starts a fresh sandbox.
- In an OpenAI object the history is refused with SandboxIdError. OpenAI
  needs the id to replay the item, and removing the item can strand the
  reasoning or output that belongs with it, so there is no safe edit to make.

A deployment with no signing key seals nothing and lets no id out, so its
Claude turns that ran code start a fresh sandbox on the next one.
builtin_tools.py refuses OpenAI's sandbox tools on such a deployment, since a
history without their ids could not be replayed.

Only the places a provider reads a sandbox id from are touched: the top of
any assistant message, and OpenAI's `code_interpreter_call` and
`container_file_citation` objects and a `shell_call`'s `environment`, at any
depth of an entry that is not the caller's own. A plain message the caller
wrote (user, system, developer, tool) and a tool result are passed on
untouched. A caller's role on a provider item, or a caller's type on an
assistant message, does not make it the caller's. A tool call's arguments
are copied as they are, since the caller's own tools define them: a tool that
takes a `container_id` keeps it.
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
# A caller's plain message: a role with no type, or OpenAI's `message`.
_PLAIN_TYPES: Final[frozenset[Any]] = frozenset({None, "message"})
# OpenAI objects whose own `container_id` names a sandbox.
_SANDBOX_TYPES: Final[frozenset[str]] = frozenset(
    {"code_interpreter_call", "container_file_citation"}
)
_SHELL_CALL: Final[str] = "shell_call"
_ENVIRONMENT: Final[str] = "environment"
# Fields that hold a tool call's arguments, as the caller's tool defines them.
_ARGUMENT_KEYS: Final[frozenset[str]] = frozenset(
    {"input", "args", "arguments", "action"}
)
# Keeps a sandbox seal from ever matching a user token's signature.
# v2 binds the seal to where the id sits, so it cannot be moved elsewhere.
_DOMAIN: Final[bytes] = b"ai-api-unified-http sandbox id v2\x00"
# Where an id sits: on an assistant message (Claude's), or in an OpenAI object.
_ON_ASSISTANT: Final[bytes] = b"assistant"
_IN_OPENAI_ITEM: Final[bytes] = b"openai"

logger: Final[logging.Logger] = logging.getLogger(__name__)

Node = dict[str, Any]
# Applied where a sandbox id sits; told whether it is on an assistant message.
Action = Callable[[Node, bool], Node]


class SandboxIdError(ValueError):
    """A history names a provider sandbox that was not issued to the caller."""


def sandbox_ids_kept() -> bool:
    """Whether this deployment can seal sandbox ids, and so let them out."""
    return bool(signing_keys())


def _seal(key: bytes, caller: str, on_assistant: bool, container_id: str) -> str:
    """The seal for one caller's sandbox id, where it sits, under one key."""
    place: bytes = _ON_ASSISTANT if on_assistant else _IN_OPENAI_ITEM
    message: bytes = b"\x00".join(
        (_DOMAIN + caller.encode("utf-8"), place, container_id.encode("utf-8"))
    )
    return hmac.new(key, message, sha256).hexdigest()


def _read(item: Any) -> bool:
    """Whether a history entry is read: anything but the caller's own."""
    if not isinstance(item, dict):
        return False
    role: Any = item.get("role")
    kind: Any = item.get("type")
    if not isinstance(role, str | None) or not isinstance(kind, str | None):
        # Malformed: read it, and let the library refuse its shape.
        return True
    if role in _CALLER_ROLES:
        return kind not in _PLAIN_TYPES
    return not (role is None and kind in _CALLER_TYPES)


def _at_sandbox(node: Node, top: bool, action: Action) -> Node:
    """Apply `action` where a provider reads a sandbox id, and nowhere else."""
    kind: Any = node.get("type")
    if top and node.get("role") == _ASSISTANT:
        # require_known_items refuses a typed item with this role, so an
        # assistant message holds no OpenAI object of its own.
        return action(node, True)
    if isinstance(kind, str) and kind in _SANDBOX_TYPES:
        return action(node, False)
    environment: Any = node.get(_ENVIRONMENT)
    if kind == _SHELL_CALL and isinstance(environment, dict):
        return {**node, _ENVIRONMENT: action(environment, False)}
    return node


def _rebuilt(value: Any, action: Action, top: bool) -> Any:
    """A copy of a JSON value with `action` applied at its sandbox ids.

    Inside out, so a nested object is handled before the one holding it. A
    tool call's arguments are copied as they are.
    """
    if isinstance(value, dict):
        inner: Node = {
            key: item if key in _ARGUMENT_KEYS else _rebuilt(item, action, False)
            for key, item in value.items()
        }
        return _at_sandbox(inner, top, action)
    if isinstance(value, list):
        return [_rebuilt(item, action, False) for item in value]
    return value


def _each_entry(messages: list[dict[str, Any]], action: Action) -> list[dict[str, Any]]:
    """The history with `action` applied in every entry that is read."""
    return [
        _rebuilt(message, action, True) if _read(message) else message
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

    def seal(node: Node, on_assistant: bool) -> Node:
        container_id: str | None = _sandbox_id(node)
        if container_id is None:
            return node
        rest: Node = _without(node, CONTAINER_ID_KEY, SEAL_KEY)
        if not keys:
            return rest
        return {
            **rest,
            CONTAINER_ID_KEY: container_id,
            SEAL_KEY: _seal(keys[0], caller, on_assistant, container_id),
        }

    return _each_entry(messages, seal)


def verified_sandbox_ids(
    messages: list[dict[str, Any]], caller: str
) -> list[dict[str, Any]]:
    """Keep each sandbox id in a history only when it was sealed for the caller.

    Args:
        messages: The history, conversation tokens already expanded.
        caller: The label the request is attributed to.

    Returns:
        list[dict[str, Any]]: The history with every seal removed, and an
            unverified id removed from the top of an assistant message.

    Raises:
        SandboxIdError: An id in an OpenAI object does not verify for the
            caller.
    """
    keys: list[bytes] = signing_keys()

    def verify(node: Node, on_assistant: bool) -> Node:
        raw: Any = node.get(CONTAINER_ID_KEY)
        if raw is None or raw == "":
            # Names no sandbox; only a stray seal goes.
            return _without(node, SEAL_KEY) if SEAL_KEY in node else node
        rest: Node = _without(node, CONTAINER_ID_KEY, SEAL_KEY)
        container_id: str | None = _sandbox_id(node)
        seal: Any = node.get(SEAL_KEY)
        if (
            container_id is not None
            and isinstance(seal, str)
            and any(
                hmac.compare_digest(
                    _seal(key, caller, on_assistant, container_id), seal
                )
                for key in keys
            )
        ):
            return {**rest, CONTAINER_ID_KEY: container_id}
        if on_assistant:
            logger.info("dropped a sandbox id the caller was not issued")
            return rest
        raise SandboxIdError(
            "The history names a code sandbox (container_id) that was not "
            "issued to this caller. Send the history as this service returned "
            "it, or start a new conversation."
        )

    return _each_entry(messages, verify)


def without_sandbox_ids(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A turn's messages with no sandbox id, for a route that names no caller."""

    def strip(node: Node, on_assistant: bool) -> Node:
        if CONTAINER_ID_KEY not in node and SEAL_KEY not in node:
            return node
        return _without(node, CONTAINER_ID_KEY, SEAL_KEY)

    return _each_entry(messages, strip)
