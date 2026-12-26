# src/ai_api_unified_http/routes_user_tokens.py

"""
Mint and revoke user tokens (see user_tokens.py).

These take an API key: the application's backend mints a token for a user it
has signed in, and hands the token to that user's browser. A user token or a
grant key never reaches these routes, because neither opens them.
"""

import time
from datetime import UTC, datetime
from typing import Any, Final

from ai_api_unified.ai_provider_exceptions import AiProviderConfigurationError
from ai_api_unified.ai_provider_registry import get_ai_provider_spec
from fastapi import APIRouter, HTTPException, Request

from .caller_context import sanitize_identifier
from .profiles import issuer_of, resolve_profile
from .run_grants import RunGrantStore, run_grant_store
from .schemas import (
    ErrorResponse,
    UserTokenRequest,
    UserTokenResponse,
    UserTokenRevokeRequest,
    UserTokenRevokeResponse,
)
from .user_tokens import (
    USER_TOKEN_SECRETS_ENV,
    UserToken,
    issue,
    revoke,
    signing_keys,
)

USER_TOKENS_PREFIX: Final[str] = "/v1/user-tokens"

router: APIRouter = APIRouter(prefix=USER_TOKENS_PREFIX, tags=["user-tokens"])

_RESPONSES: Final[dict[int | str, dict[str, Any]]] = {
    400: {"model": ErrorResponse},
    401: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
    503: {"model": ErrorResponse},
}


def _require_enabled() -> None:
    if not signing_keys():
        raise HTTPException(
            status_code=503,
            detail=(
                "User tokens are not enabled on this deployment. Set "
                f"{USER_TOKEN_SECRETS_ENV} to a key from `openssl rand -hex 32`."
            ),
        )


def _user_id(raw: str) -> str:
    """The user id, refused when it would be changed to be logged safely."""
    cleaned: str | None = sanitize_identifier(raw)
    if cleaned is None or cleaned != raw:
        raise HTTPException(
            status_code=400,
            detail=(
                "user_id must be 1 to 128 characters with no control "
                "characters or surrounding spaces."
            ),
        )
    return cleaned


def _check_model(entry: str) -> str:
    """Refuse a model list entry naming no engine a token's call can name.

    Those are the engines of the routes that check a request against the
    list: completions, embeddings, classification, and voice when the request
    names its engine.
    """
    text: str = entry.strip()
    if text.lower() == "auto":
        return "auto"
    engine, _, model = text.partition(":")
    engine = engine.strip().lower()
    for capability in ("completions", "embeddings", "classification", "voice"):
        try:
            get_ai_provider_spec(capability, engine)
        except AiProviderConfigurationError:
            continue
        return f"{engine}:{model.strip()}" if model.strip() else engine
    raise HTTPException(
        status_code=400,
        detail=(
            f"models entry {entry!r} names no completions, embeddings, "
            "classification or voice engine. "
            "Use '<engine>', '<engine>:<model>', or 'auto'."
        ),
    )


@router.post("", responses=_RESPONSES, summary="Mint a token for one user")
async def mint_user_token(
    request: Request, body: UserTokenRequest
) -> UserTokenResponse:
    """Mint a short-lived token that acts for one user, within the given limits."""
    _require_enabled()
    issuer: str = issuer_of(request)
    user_id: str = _user_id(body.user_id)
    models: tuple[str, ...] | None = (
        tuple(dict.fromkeys(_check_model(entry) for entry in body.models))
        if body.models is not None
        else None
    )
    if body.profile_id is not None:
        # Read now, keys included, so a token is never handed out for a
        # profile its calls cannot use.
        await resolve_profile(request.app, issuer, body.profile_id)
    now: int = int(time.time())
    token: UserToken = UserToken(
        issuer=issuer,
        user_id=user_id,
        capabilities=tuple(dict.fromkeys(body.capabilities)),
        models=models,
        profile_id=body.profile_id,
        issued_at=now,
        expires_at=now + body.ttl_seconds,
    )
    return UserTokenResponse(
        token=issue(token),
        user_id=user_id,
        capabilities=list(token.capabilities),
        models=list(models) if models is not None else None,
        profile_id=body.profile_id,
        expires_at=datetime.fromtimestamp(token.expires_at, UTC).isoformat(),
    )


@router.post("/revoke", responses=_RESPONSES, summary="Revoke a user's tokens")
async def revoke_user_tokens(
    request: Request, body: UserTokenRevokeRequest
) -> UserTokenRevokeResponse:
    """Refuse every token issued so far for one of this key's users."""
    _require_enabled()
    store: RunGrantStore | None = run_grant_store(request.app)
    if store is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Revoking user tokens needs HTTP_REDIS_URL. Without it a token "
                "lives until it expires."
            ),
        )
    user_id: str = _user_id(body.user_id)
    revoked_at: int = await revoke(store, issuer_of(request), user_id)
    return UserTokenRevokeResponse(
        user_id=user_id,
        revoked_at=datetime.fromtimestamp(revoked_at, UTC).isoformat(),
    )
