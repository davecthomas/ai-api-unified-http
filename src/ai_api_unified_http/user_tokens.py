# src/ai_api_unified_http/user_tokens.py

"""
Short-lived tokens for one end user, safe to hand to a browser.

An API key names an application, and `X-Caller-Id` is whatever that
application asserts. Neither can go to a browser: the key opens every
endpoint on the application's budget, and the header is the browser's to
forge. A user token is what the application's backend mints for one signed-in
user instead. It carries, and the service enforces:

- the user, which becomes the caller every cost event is attributed to,
  whatever `X-Caller-Id` or OpenAI's `user` field says;
- the model profile the user's calls run under, if any;
- the models the user may call, if restricted;
- the capabilities the user may use, which decide the endpoints it opens;
- an expiry no more than an hour out.

The token is `ut_<payload>.<signature>`: the payload is base64url JSON and
the signature is HMAC-SHA256 over it with a key from
`HTTP_USER_TOKEN_SECRETS`. The first key signs and every key verifies, so a
key is rotated by putting the new one first and removing the old one once the
tokens it signed have expired. Nothing is stored per token.

With `HTTP_REDIS_URL` set, a user's tokens can be revoked: the service records
the revocation time, and a token issued at or before it is refused. A Redis
that cannot be reached then fails the request with 503 rather than accepting
a token that may be revoked, as a grant key does.
"""

import base64
import binascii
import hmac
import json
import logging
import os
import secrets
import time
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any, Final

from redis.exceptions import RedisError

from .run_grants import RunGrantStore, RunGrantStoreUnavailableError

USER_TOKEN_SECRETS_ENV: Final[str] = "HTTP_USER_TOKEN_SECRETS"
USER_TOKEN_PREFIX: Final[str] = "ut_"
DEFAULT_TTL_SECONDS: Final[int] = 15 * 60
MAX_TTL_SECONDS: Final[int] = 60 * 60
# A secret shorter than this is a password, not a signing key.
MIN_SECRET_LENGTH: Final[int] = 32
_TOKEN_VERSION: Final[int] = 1

# The engine token that asks for routing, which a token's model list must name
# for the token to use it. Mirrors fallback.AUTO_ENGINE.
_AUTO: Final[str] = "auto"

# The method a WebSocket route is listed under below. A socket's upgrade is a
# GET, but naming it apart keeps a capability that opens a socket from also
# reading as one that opens an HTTP GET on the same path.
WEBSOCKET_METHOD: Final[str] = "WEBSOCKET"

# What each capability opens: (method, path) pairs, where a path ending in
# "/" opens everything under it. Listing the model catalog is always open, so
# an OpenAI SDK can list models with the token it calls with.
CAPABILITY_ROUTES: Final[dict[str, frozenset[tuple[str, str]]]] = {
    "completions": frozenset(
        {
            ("POST", "/v1/completions"),
            ("POST", "/v1/structured"),
            ("POST", "/v1/conversations/turn"),
            ("POST", "/v1/tokens/count"),
            ("POST", "/v1/route/preview"),
            ("POST", "/openai/v1/chat/completions"),
            ("POST", "/openai/v1/responses"),
        }
    ),
    "embeddings": frozenset(
        {
            ("POST", "/v1/embeddings"),
            ("GET", "/v1/embeddings/capabilities"),
            ("POST", "/v1/embeddings/multimodal"),
            ("POST", "/openai/v1/embeddings"),
        }
    ),
    "classification": frozenset(
        {
            ("POST", "/v1/classify/choice"),
            ("POST", "/v1/classify/predicate"),
            ("POST", "/v1/classify/score"),
            ("GET", "/v1/classify/capabilities"),
        }
    ),
    "images": frozenset({("POST", "/v1/images"), ("GET", "/v1/artifacts/")}),
    "videos": frozenset(
        {("POST", "/v1/videos"), ("GET", "/v1/videos/"), ("GET", "/v1/artifacts/")}
    ),
    "speech": frozenset(
        {
            ("POST", "/v1/speech"),
            ("POST", "/v1/speech/stream"),
            ("POST", "/v1/speech/dialogue"),
            ("POST", "/v1/speech/dialogue/stream"),
            ("GET", "/v1/voices"),
            ("GET", "/v1/artifacts/"),
            ("POST", "/v1/transcriptions"),
            ("GET", "/v1/transcriptions/engines"),
        }
    ),
    # Apart from "speech": a live session runs for minutes and can call the
    # application's tools, which a token minted for text to speech should
    # not open.
    "speech_to_speech": frozenset(
        {
            (WEBSOCKET_METHOD, "/v1/speech-to-speech"),
            ("GET", "/v1/speech-to-speech/capabilities"),
        }
    ),
}
_ALWAYS_OPEN: Final[frozenset[tuple[str, str]]] = frozenset(
    {("GET", "/openai/v1/models")}
)
DEFAULT_CAPABILITIES: Final[tuple[str, ...]] = ("completions",)

logger: Final[logging.Logger] = logging.getLogger(__name__)


class UserTokensNotConfiguredError(RuntimeError):
    """No signing key is set, so tokens can be neither issued nor accepted."""


class InvalidUserTokenError(ValueError):
    """The token is malformed, forged, expired, or revoked. Maps to 401."""


@dataclass(frozen=True)
class UserToken:
    """What a verified token grants.

    Attributes:
        issuer: Label of the API key that minted it; the application.
        user_id: The application's id for the user.
        capabilities: The capabilities it opens.
        models: The models it may call, or None for any.
        profile_id: The model profile its calls run under, or None.
        issued_at: Epoch second it was minted.
        expires_at: Epoch second after which it is refused.
        token_id: Random id, for logs.
    """

    issuer: str
    user_id: str
    capabilities: tuple[str, ...]
    models: tuple[str, ...] | None
    profile_id: str | None
    issued_at: int
    expires_at: int
    token_id: str = field(default_factory=lambda: secrets.token_hex(8))

    @property
    def caller(self) -> str:
        """The caller cost events and stored artifacts are attributed to."""
        return f"{self.issuer}:{self.user_id}"

    def opens(self, method: str, path: str) -> bool:
        """Whether the token's capabilities open this method and path."""
        if (method, path) in _ALWAYS_OPEN:
            return True
        for capability in self.capabilities:
            for allowed_method, allowed_path in CAPABILITY_ROUTES.get(
                capability, frozenset()
            ):
                if allowed_method != method:
                    continue
                if allowed_path.endswith("/"):
                    if path.startswith(allowed_path):
                        return True
                elif path == allowed_path:
                    return True
        return False

    def allows_model(self, engine: str, model: str | None) -> bool:
        """Whether the token may call this engine and model.

        A bare engine in the list allows any of its models; `engine:model`
        allows that model; `auto` allows routing. A request for an engine's
        default model needs the bare engine.
        """
        if self.models is None:
            return True
        requested_engine: str = engine.strip().lower()
        if requested_engine == _AUTO:
            return _AUTO in self.models
        if requested_engine in self.models:
            return True
        return model is not None and f"{requested_engine}:{model}" in self.models


def signing_keys() -> list[bytes]:
    """The configured keys, the signing key first; empty when none are set."""
    raw: str = os.environ.get(USER_TOKEN_SECRETS_ENV, "")
    return [entry.strip().encode() for entry in raw.split(",") if entry.strip()]


def verify_user_token_config() -> bool:
    """Check the signing keys at startup.

    Returns:
        bool: Whether user tokens are on.

    Raises:
        UserTokensNotConfiguredError: A key is set but too short to sign with.
    """
    keys: list[bytes] = signing_keys()
    for key in keys:
        if len(key) < MIN_SECRET_LENGTH:
            raise UserTokensNotConfiguredError(
                f"Every key in {USER_TOKEN_SECRETS_ENV} must be at least "
                f"{MIN_SECRET_LENGTH} characters; generate one with "
                "`openssl rand -hex 32`."
            )
    return bool(keys)


def looks_like_user_token(presented: str) -> bool:
    return presented.startswith(USER_TOKEN_PREFIX)


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(payload: str, key: bytes) -> str:
    return _b64encode(hmac.new(key, payload.encode("ascii"), sha256).digest())


def issue(token: UserToken) -> str:
    """Sign a token with the first configured key.

    Raises:
        UserTokensNotConfiguredError: No signing key is set.
    """
    keys: list[bytes] = signing_keys()
    if not keys:
        raise UserTokensNotConfiguredError(
            f"User tokens are not enabled on this deployment; set "
            f"{USER_TOKEN_SECRETS_ENV}."
        )
    body: dict[str, Any] = {
        "v": _TOKEN_VERSION,
        "iss": token.issuer,
        "sub": token.user_id,
        "cap": list(token.capabilities),
        "mdl": list(token.models) if token.models is not None else None,
        "pid": token.profile_id,
        "iat": token.issued_at,
        "exp": token.expires_at,
        "jti": token.token_id,
    }
    payload: str = _b64encode(json.dumps(body, separators=(",", ":")).encode())
    return f"{USER_TOKEN_PREFIX}{payload}.{_sign(payload, keys[0])}"


def verify(presented: str, now: float | None = None) -> UserToken:
    """Check a token's signature and expiry and return what it grants.

    Raises:
        UserTokensNotConfiguredError: No signing key is set.
        InvalidUserTokenError: Malformed, signed with no configured key, or
            expired. The message never repeats the token.
    """
    keys: list[bytes] = signing_keys()
    if not keys:
        raise UserTokensNotConfiguredError(
            "User tokens are not enabled on this deployment."
        )
    body_text: str = presented[len(USER_TOKEN_PREFIX) :]
    payload, separator, signature = body_text.partition(".")
    if not separator or not payload or not signature:
        raise InvalidUserTokenError("Malformed user token.")
    signature_bytes: bytes = signature.encode("ascii", "replace")
    if not any(
        hmac.compare_digest(_sign(payload, key).encode("ascii"), signature_bytes)
        for key in keys
    ):
        raise InvalidUserTokenError("User token signature does not verify.")
    try:
        body: dict[str, Any] = json.loads(_b64decode(payload))
        token: UserToken = UserToken(
            issuer=str(body["iss"]),
            user_id=str(body["sub"]),
            capabilities=tuple(str(item) for item in body["cap"]),
            models=(
                tuple(str(item) for item in body["mdl"])
                if body.get("mdl") is not None
                else None
            ),
            profile_id=body.get("pid"),
            issued_at=int(body["iat"]),
            expires_at=int(body["exp"]),
            token_id=str(body.get("jti", "")),
        )
    except (binascii.Error, ValueError, KeyError, TypeError) as error:
        # Signed by a configured key but unreadable: a bug, not an attack.
        raise InvalidUserTokenError("Malformed user token.") from error
    if body.get("v") != _TOKEN_VERSION:
        raise InvalidUserTokenError("Unsupported user token version.")
    if (time.time() if now is None else now) >= token.expires_at:
        raise InvalidUserTokenError("User token has expired.")
    return token


def _revoked_key(store: RunGrantStore, issuer: str, user_id: str) -> str:
    return f"{store.prefix}user-revoked:{issuer}:{user_id}"


async def revoke(store: RunGrantStore, issuer: str, user_id: str) -> int:
    """Refuse every token for the user issued up to now.

    Returns:
        int: The revocation time, as an epoch second.

    Raises:
        RunGrantStoreUnavailableError: Redis could not be reached.
    """
    revoked_at: int = int(time.time())
    try:
        # Kept as long as any token issued before it can live.
        await store.redis.set(
            _revoked_key(store, issuer, user_id),
            str(revoked_at),
            ex=MAX_TTL_SECONDS + 60,
        )
    except RedisError as error:
        raise RunGrantStoreUnavailableError(
            f"The revocation store is unavailable: {type(error).__name__}."
        ) from error
    return revoked_at


async def check_not_revoked(store: RunGrantStore | None, token: UserToken) -> None:
    """Refuse a token issued at or before its user's last revocation.

    Raises:
        InvalidUserTokenError: The token was revoked.
        RunGrantStoreUnavailableError: Redis could not be reached.
    """
    if store is None:
        return
    try:
        raw: str | bytes | None = await store.redis.get(
            _revoked_key(store, token.issuer, token.user_id)
        )
    except RedisError as error:
        raise RunGrantStoreUnavailableError(
            f"The revocation store is unavailable: {type(error).__name__}."
        ) from error
    if raw is not None and token.issued_at <= int(raw):
        raise InvalidUserTokenError("User token has been revoked.")
