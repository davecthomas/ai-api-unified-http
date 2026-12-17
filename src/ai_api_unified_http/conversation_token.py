# src/ai_api_unified_http/conversation_token.py

"""
Opaque round-trip token for `AITurnResult.raw_content`.

The library needs the previous turn's provider content back verbatim to
continue a conversation, and the service holds no conversation state, so that
content has to travel through the client. It is engine-specific and its shape
changes with the provider and the library version, which makes it exactly the
kind of value a client must never read.

Wrapping it in an opaque token is what enforces that. Handing back raw JSON
would invite clients to parse it, and any field they came to depend on would
turn a provider's internal representation into this service's public contract.

The encoding is base64 of compact JSON, prefixed with a version tag. It is
deliberately **not** signed or encrypted:

- The content is the caller's own conversation, replayed back to them. There is
  nothing here they did not already send or receive.
- Signing would require key management and rotation for no confidentiality
  gain, and the service would still have to treat a decoded token as untrusted
  input, exactly as it does now.

What the version prefix buys is a clean failure. When the encoding changes, an
old token is rejected with a message telling the caller to start a new
conversation, rather than being fed to a provider as malformed content.

Versions:

- `v1` holds the turn's `raw_content`. Replay wraps it as the content of the
  caller's assistant message, which is the Anthropic and Bedrock shape only.
  OpenAI's `raw_content` is already a whole message and Gemini's is a parts
  list, so a v1 token from those engines never replayed. Still accepted, so a
  Claude conversation in flight across an upgrade continues.
- `v2` holds the messages the serving engine's own `extend_messages_with_turn`
  appends for the turn, in that engine's wire shape, and replay splices them
  in place of the caller's assistant message. A fallback client reads that
  shape to send the next turn back to the engine that produced it, for the
  shapes it recognizes (see docs/technical-design.md, "Model fallback").
- `v3` is v2 for a turn that holds bytes, such as Bedrock's encrypted
  reasoning (`reasoningContent.redactedContent`), which plain JSON cannot
  carry. Each bytes value is tagged so it reads back as bytes.

v2 and v3 are the library's own replay tokens
(`ai_api_unified.conversation_replay`, from 4.18.0), so the service and the
library pack a turn the same way. v1 is the service's alone.

No token is issued while PII redaction covers model output. The library then
redacts a turn's `text` and `thinking_text` but not its `raw_content`, which
must reach the provider as written, and a token carries that raw content to
the caller in a form anyone can decode. See `output_redaction_on`.
"""

import base64
import binascii
import json
import logging
import re
from typing import Any, Final

from ai_api_unified import conversation_replay
from ai_api_unified.middleware import MiddlewareConfig
from ai_api_unified.middleware.pii_redactor import (
    DIRECTION_INPUT_OUTPUT,
    DIRECTION_OUTPUT_ONLY,
)

logger: Final[logging.Logger] = logging.getLogger(__name__)

_RAW_CONTENT_VERSION: Final[str] = "v1"
# The versions replay still understands. New tokens are v2, or v3 when the
# turn holds bytes; v1 only for a model without tool use.
ACCEPTED_VERSIONS: Final[frozenset[str]] = frozenset(
    {
        _RAW_CONTENT_VERSION,
        conversation_replay.REPLAY_TOKEN_VERSION,
        conversation_replay.REPLAY_TOKEN_VERSION_TAGGED,
    }
)
_SEPARATOR: Final[str] = "."

# Any version-shaped prefix counts as a token attempt, not just the current
# one. A token from a future or retired version has to be rejected with a
# clear message; letting it fall through would replay "v99.eyJ..." to a
# provider as literal assistant text.
TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(r"^v\d+\.")


def output_redaction_on() -> bool:
    """Return whether the library's PII middleware redacts model output.

    The setting is process-wide: every client's middleware reads the same
    profile, `pii_redaction` in the models.json `middleware` list.

    Returns:
        bool: True when redaction is enabled with direction `output_only` or
            `input_output`.
    """
    settings: Any = MiddlewareConfig().get_pii_redaction_settings()
    return settings is not None and settings.direction in (
        DIRECTION_OUTPUT_ONLY,
        DIRECTION_INPUT_OUTPUT,
    )


def looks_like_conversation_token(value: object) -> bool:
    """Return whether a message content is an attempt at a conversation token."""
    return isinstance(value, str) and bool(TOKEN_PATTERN.match(value))


class InvalidConversationTokenError(ValueError):
    """Raised when a token cannot be decoded, or carries an unknown version."""


def _pack(version: str, value: Any) -> str:
    payload: bytes = json.dumps(value, separators=(",", ":")).encode("utf-8")
    body: str = base64.urlsafe_b64encode(payload).decode("ascii")
    return f"{version}{_SEPARATOR}{body}"


def encode_conversation_token(raw_content: Any) -> str | None:
    """Pack provider content into a v1 token.

    Used when the serving engine cannot shape its own turn (a model without
    tool-use support, whose `extend_messages_with_turn` refuses). Replay then
    wraps the content in the caller's assistant message.

    Content holding bytes, which v1's plain JSON cannot carry, is written
    instead as a v3 token of the message v1 replay would build,
    `{"role": "assistant", "content": raw_content}`.

    Args:
        raw_content: The library's `raw_content` for this turn.

    Returns:
        str | None: The token, or None when the turn carried no content, so
            the field is absent from the response rather than holding an
            encoded null. Also None, with a warning, when the content holds
            a value that is neither JSON nor bytes: the turn has already been
            paid for, so its text and tool calls still go back.
    """
    if raw_content is None:
        return None
    try:
        return _pack(_RAW_CONTENT_VERSION, raw_content)
    except (TypeError, ValueError):
        return encode_turn_messages([{"role": "assistant", "content": raw_content}])


def encode_turn_messages(messages: list[dict[str, Any]]) -> str | None:
    """Pack a turn's messages, in the serving engine's shape, into a token.

    Args:
        messages: What the engine's `extend_messages_with_turn` appended to
            an empty history for this turn.

    Returns:
        str | None: A v2 token, or v3 when the messages hold bytes. None when
            the turn produced no messages, or, with a warning, when they hold
            a value that is neither JSON nor bytes.
    """
    try:
        return conversation_replay.encode_turn_messages(messages)
    except conversation_replay.AIConversationReplayError as error:
        logger.warning("No conversation token for this turn: %s", error)
        return None


def decode_conversation_token(token: str) -> Any:
    """Unpack a token produced by `encode_conversation_token`.

    Args:
        token: The token the client echoed back.

    Returns:
        Any: For v1, the provider content. For v2 and v3,
            `{"messages": [...]}`, with v3's bytes restored.

    Raises:
        InvalidConversationTokenError: When the token is malformed or was
            produced by an encoding this version no longer accepts. Both are
            caller-fixable by starting a new conversation, so both map to 400.
    """
    version, separator, body = token.partition(_SEPARATOR)
    if not separator:
        raise InvalidConversationTokenError(
            "Malformed conversation token: expected a version prefix. Tokens "
            "come from a previous turn's response and are echoed back "
            "unmodified."
        )
    if version not in ACCEPTED_VERSIONS:
        raise InvalidConversationTokenError(
            f"Conversation token version {version!r} is not accepted by this "
            f"service version (expected one of {sorted(ACCEPTED_VERSIONS)}). "
            f"Start a new conversation."
        )
    if version != _RAW_CONTENT_VERSION:
        try:
            return {"messages": conversation_replay.decode_turn_messages(token)}
        except conversation_replay.AIConversationReplayError as e:
            raise InvalidConversationTokenError(
                f"{e} Echo the token back exactly as it was received."
            ) from e
    try:
        payload: bytes = base64.urlsafe_b64decode(body.encode("ascii"))
        return json.loads(payload.decode("utf-8"))
    except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError, ValueError) as e:
        raise InvalidConversationTokenError(
            f"Conversation token could not be decoded: {e}. Echo the token "
            f"back exactly as it was received."
        ) from e


def replay_messages(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the history entries a tokened assistant message stands for.

    Args:
        message: The caller's assistant message whose content is a token.

    Returns:
        list[dict[str, Any]]: For a v2 or v3 token, the engine-shaped
            messages it carries. For v1, the caller's message with the
            content decoded.

    Raises:
        InvalidConversationTokenError: When the token cannot be decoded.
    """
    token: str = message["content"]
    decoded: Any = decode_conversation_token(token)
    if token.startswith(f"{_RAW_CONTENT_VERSION}{_SEPARATOR}"):
        return [{**message, "content": decoded}]
    messages: list[dict[str, Any]] = decoded["messages"]
    return messages
