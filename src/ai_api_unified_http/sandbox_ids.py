# src/ai_api_unified_http/sandbox_ids.py

"""
A Claude code sandbox carried across turns, only by the caller it ran for.

When Claude runs code, the provider keeps the files in a sandbox
(a container) for later turns. Library 4.15.0 puts the sandbox's id on the
assistant message of an unfinished turn, as a `container_id` key that
`extend_messages_with_turn` adds and the library removes before the next
request, which it sends in that sandbox.

Every caller shares this service's provider key, so any sandbox id works for
any of them: a caller who sent another caller's id would reach that caller's
files. History is the caller's to send, and a conversation token is not
signed, so the service cannot take a `container_id` on trust.

So each id leaves the service with a seal: HMAC-SHA256, under the user token
signing key (`HTTP_USER_TOKEN_SECRETS`), over the caller's label and the id.
On the way back in, a `container_id` is kept only when its seal verifies for
the same caller, and the seal key is always removed before the history
reaches the library. A deployment with no signing key seals nothing and keeps
no id, so a Claude turn that ran code starts a fresh sandbox on the next one.
"""

import hmac
import logging
from hashlib import sha256
from typing import Any, Final

from .user_tokens import signing_keys

CONTAINER_ID_KEY: Final[str] = "container_id"
SEAL_KEY: Final[str] = "container_seal"
# The key sits on a Claude assistant message. An OpenAI history item has a
# `container_id` field of its own, which is left alone: OpenAI opens no
# sandbox from a replayed item.
_ASSISTANT: Final[str] = "assistant"
# Keeps a sandbox seal from ever matching a user token's signature.
_DOMAIN: Final[bytes] = b"ai-api-unified-http sandbox id v1\x00"

logger: Final[logging.Logger] = logging.getLogger(__name__)


def _seal(key: bytes, caller: str, container_id: str) -> str:
    """The seal for one caller's sandbox id under one key."""
    message: bytes = (
        _DOMAIN + caller.encode("utf-8") + b"\x00" + container_id.encode("utf-8")
    )
    return hmac.new(key, message, sha256).hexdigest()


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
    sealed: list[dict[str, Any]] = []
    for message in messages:
        container_id: Any = message.get(CONTAINER_ID_KEY)
        if (
            message.get("role") != _ASSISTANT
            or not isinstance(container_id, str)
            or not container_id
        ):
            sealed.append(message)
            continue
        rest: dict[str, Any] = {
            key: value for key, value in message.items() if key != CONTAINER_ID_KEY
        }
        if not keys:
            sealed.append(rest)
            continue
        sealed.append(
            {
                **rest,
                CONTAINER_ID_KEY: container_id,
                SEAL_KEY: _seal(keys[0], caller, container_id),
            }
        )
    return sealed


def verified_sandbox_ids(
    messages: list[dict[str, Any]], caller: str
) -> list[dict[str, Any]]:
    """Keep each sandbox id in a history only when it was sealed for the caller.

    Args:
        messages: The history, conversation tokens already expanded.
        caller: The label the request is attributed to.

    Returns:
        list[dict[str, Any]]: The history with every assistant message's
            seal removed, and its `container_id` too unless the seal
            verifies for this caller.
    """
    keys: list[bytes] = signing_keys()
    checked: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") != _ASSISTANT or (
            CONTAINER_ID_KEY not in message and SEAL_KEY not in message
        ):
            checked.append(message)
            continue
        container_id: Any = message.get(CONTAINER_ID_KEY)
        seal: Any = message.get(SEAL_KEY)
        rest: dict[str, Any] = {
            key: value
            for key, value in message.items()
            if key not in (CONTAINER_ID_KEY, SEAL_KEY)
        }
        if (
            isinstance(container_id, str)
            and isinstance(seal, str)
            and any(
                hmac.compare_digest(_seal(key, caller, container_id), seal)
                for key in keys
            )
        ):
            checked.append({**rest, CONTAINER_ID_KEY: container_id})
            continue
        if container_id is not None:
            logger.info("dropped a sandbox id the caller was not issued")
        checked.append(rest)
    return checked


def without_sandbox_ids(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A turn's messages with no sandbox id, for a route that names no caller."""
    return [
        (
            {key: value for key, value in message.items() if key != CONTAINER_ID_KEY}
            if message.get("role") == _ASSISTANT
            else message
        )
        for message in messages
    ]
