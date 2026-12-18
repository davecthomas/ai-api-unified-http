# src/ai_api_unified_http/auth.py

"""
API-key authentication.

Provider credentials live only in the service environment, so every request
this service accepts spends money that the caller never had to hold a key for.
That inverts the usual risk: an unauthenticated endpoint here leaks no
information and instead lets anyone spend against the deployment's account.

The scheme is a shared secret in `Authorization: Bearer <key>`. Multiple keys
are supported so callers can be revoked and rotated one at a time, and each
key carries a label used in logs to name which caller made a request.

What this deliberately is not: a user identity system. Keys name calling
applications, not people, and the service stores no per-key state beyond the
label. Anything richer belongs behind a real identity provider.

Operator endpoints under `/v1/admin` take a separate key set,
`HTTP_ADMIN_KEYS`, with the same `label:key` form. A client key never opens
them, and with no admin keys configured they answer 403: the surface is off,
not open.

A grant key (`rg_...`, see run_grants.py) is the third kind of bearer. It is
looked up in the run-grant store, and it opens only
`POST /v1/conversations/turn`; anything else answers 403.

A user token (`ut_...`, see user_tokens.py) is the fourth. It is verified by
its signature, acts for one end user of the API key that minted it, and opens
only the endpoints of its capabilities.
"""

import asyncio
import contextlib
import hmac
import logging
import os
import re
from typing import Final

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import HTTPConnection
from starlette.responses import Response

from .paths import PUBLIC_PATHS
from .profiles import PROFILE_HEADER, PROFILE_ID_PATTERN, PROFILE_PATHS
from .rate_limit import (
    count_unauthenticated,
    rate_limit,
    too_many_requests,
    window_seconds,
)
from .routes_costs import COST_SUMMARY_PATH
from .run_grants import (
    GRANT_KEY_PATHS,
    TURN_RENEW_SECONDS,
    RunGrant,
    RunGrantStore,
    RunGrantStoreUnavailableError,
    looks_like_grant_key,
    run_grant_store,
)
from .schemas import ErrorResponse
from .user_tokens import (
    WEBSOCKET_METHOD,
    InvalidUserTokenError,
    UserToken,
    UserTokensNotConfiguredError,
    check_not_revoked,
    looks_like_user_token,
)
from .user_tokens import verify as verify_user_token

# Comma-separated keys. Each entry is either "key" or "label:key"; the label is
# for log attribution and never authenticates anything on its own.
API_KEYS_ENV: Final[str] = "HTTP_API_KEYS"

# Keys for the operator endpoints under ADMIN_PATH_PREFIX; same form as
# HTTP_API_KEYS. Unset means those endpoints answer 403 to everyone.
ADMIN_KEYS_ENV: Final[str] = "HTTP_ADMIN_KEYS"
ADMIN_PATH_PREFIX: Final[str] = "/v1/admin/"

# Opt-out for local development, where the service talks to a browser app on
# localhost and requiring a key would mean pasting one into the test page.
AUTH_DISABLED_ENV: Final[str] = "HTTP_AUTH_DISABLED"

__all__ = [
    "ADMIN_KEYS_ENV",
    "ADMIN_PATH_PREFIX",
    "API_KEYS_ENV",
    "AUTH_DISABLED_ENV",
    "PUBLIC_PATHS",
    "ApiKeyAuthMiddleware",
    "AuthNotConfiguredError",
    "auth_disabled",
    "authenticate_websocket",
    "load_api_keys",
    "verify_auth_configured",
]

_BEARER_PREFIX: Final[str] = "Bearer "

logger: Final[logging.Logger] = logging.getLogger(__name__)


class AuthNotConfiguredError(RuntimeError):
    """Raised at startup when neither keys nor an explicit opt-out are set."""


def auth_disabled() -> bool:
    """Return whether the operator explicitly turned authentication off."""
    return os.environ.get(AUTH_DISABLED_ENV, "").strip().lower() in {"1", "true", "yes"}


def load_api_keys() -> dict[str, str]:
    """Parse configured client keys into a key-to-label mapping.

    Returns:
        dict[str, str]: Secret to label. An unlabeled entry gets the label
            "unnamed", so log attribution always has something to print.
    """
    return _parse_keys(os.environ.get(API_KEYS_ENV, ""))


def load_admin_keys() -> dict[str, str]:
    """Parse configured admin keys; empty when the operator set none."""
    return _parse_keys(os.environ.get(ADMIN_KEYS_ENV, ""))


UNNAMED_LABEL: Final[str] = "unnamed"


def _parse_keys(raw: str) -> dict[str, str]:
    """Parse a comma-separated `label:key` list into secret-to-label."""
    keys: dict[str, str] = {}
    for entry in raw.split(","):
        cleaned: str = entry.strip()
        if not cleaned:
            continue
        if ":" in cleaned:
            label, _, secret = cleaned.partition(":")
            label = label.strip()
            secret = secret.strip()
        else:
            label, secret = UNNAMED_LABEL, cleaned
        if secret:
            keys[secret] = label or UNNAMED_LABEL
    return keys


def verify_auth_configured() -> None:
    """Fail startup when the service would accept unauthenticated spend.

    Turning authentication off is allowed, but only as a deliberate act. The
    failure mode this prevents is a deployment that simply forgot to set keys
    and therefore serves paid endpoints to anyone who can reach the port.

    Raises:
        AuthNotConfiguredError: When no keys are set and no explicit opt-out
            was given.
    """
    if auth_disabled():
        logger.warning(
            "authentication is DISABLED via %s; every caller can spend "
            "provider credits through this service",
            AUTH_DISABLED_ENV,
        )
        return
    keys: dict[str, str] = load_api_keys()
    if keys:
        _warn_on_shared_unnamed(keys)
        return
    raise AuthNotConfiguredError(
        f"No API keys are configured, so every v1 endpoint would accept "
        f"unauthenticated requests that spend provider credits. Set "
        f"{API_KEYS_ENV} to one or more comma-separated keys "
        f'(for example "webapp:$(openssl rand -hex 32)"), or set '
        f"{AUTH_DISABLED_ENV}=1 to run without authentication on purpose."
    )


def _warn_on_shared_unnamed(keys: dict[str, str]) -> None:
    """Warn when two or more client keys have no label.

    The label is how the service tells callers apart: their artifacts, video
    jobs, batches, profiles and cost lines are kept by label. Keys with no
    label all get "unnamed", so the apps holding them share all of that.
    """
    unnamed: int = sum(1 for label in keys.values() if label == UNNAMED_LABEL)
    if unnamed > 1:
        logger.warning(
            "%d keys in %s have no label, so the apps holding them share one "
            "caller name (%s) and can read each other's artifacts, jobs and "
            "batches. Give each app's key its own label: label:key.",
            unnamed,
            API_KEYS_ENV,
            UNNAMED_LABEL,
        )


def _match_key(presented: str, keys: dict[str, str]) -> str | None:
    """Return the label for a presented key, or None when it matches nothing.

    Comparison uses `hmac.compare_digest` against every configured key so the
    time taken does not depend on how far along the key matched.

    Both sides are encoded first. `compare_digest` refuses two `str` arguments
    when either holds a character outside ASCII, and header values arrive
    decoded from raw bytes, so a caller could otherwise put one byte above 0x7f
    in the header and raise `TypeError` out of the authenticator. Encoding
    makes that byte an ordinary non-match.
    """
    presented_bytes: bytes = presented.encode("utf-8", "surrogateescape")
    matched: str | None = None
    for secret, label in keys.items():
        if hmac.compare_digest(presented_bytes, secret.encode("utf-8")):
            matched = label
    return matched


class ApiKeyAuthMiddleware(BaseHTTPMiddleware):
    """Reject requests that do not present a configured API key.

    Runs as middleware rather than a per-route dependency so a new route is
    protected by existing, and forgetting to add a dependency cannot quietly
    expose a paid endpoint.
    """

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        """Authenticate the request, then pass it along."""
        if request.url.path in PUBLIC_PATHS:
            return await call_next(request)

        # CORS preflight carries no Authorization header by design, so the
        # browser can never satisfy auth on an OPTIONS request.
        if request.method == "OPTIONS":
            return await call_next(request)

        header: str = request.headers.get("authorization", "")
        presented: str = (
            header[len(_BEARER_PREFIX) :].strip()
            if header.startswith(_BEARER_PREFIX)
            else ""
        )

        # Checked before the opt-out: a grant key carries the run's model and
        # spend limit, which apply whether or not API keys are required.
        if looks_like_grant_key(presented):
            return await _dispatch_grant_key(request, call_next, presented)
        # Also before the opt-out: the token's user, models, and capabilities
        # bind whoever holds it.
        if looks_like_user_token(presented):
            refusal: JSONResponse | None = await _accept_user_token(
                request, presented, request.method
            )
            return refusal or await call_next(request)

        if auth_disabled():
            return _read_profile_header(request) or await call_next(request)

        return await _accept_api_key(request, presented) or await call_next(request)


async def authenticate_websocket(
    websocket: HTTPConnection, presented: str
) -> JSONResponse | None:
    """Authenticate a WebSocket connection, which the middleware never sees.

    Starlette's HTTP middleware passes WebSocket connections through
    untouched, so a socket route calls this itself. It runs the checks the
    middleware runs and sets the same state: an API key, whose upgrade
    request may name a profile with `X-Model-Profile`, or a user token whose
    capabilities open `WEBSOCKET <path>`. A grant key opens only conversation
    turns, so a valid one is refused with 403.

    Args:
        websocket: The connection, before any provider call.
        presented: The bearer key or token, from the upgrade request's
            `Authorization` header or the connection's first frame; empty
            when the caller sent none.

    Returns:
        JSONResponse | None: None when the caller is accepted. Otherwise the
            response the HTTP path would have answered, whose status and body
            the route turns into an error frame and a close code.
    """
    if looks_like_grant_key(presented):
        found: RunGrant | JSONResponse = await _find_grant(websocket, presented)
        if isinstance(found, JSONResponse):
            return found
        logger.warning(
            "refused grant key for run %s on %s %s",
            found.run_id,
            WEBSOCKET_METHOD,
            websocket.url.path,
        )
        return _forbidden(_grant_key_scope())
    if looks_like_user_token(presented):
        return await _accept_user_token(websocket, presented, WEBSOCKET_METHOD)
    if auth_disabled():
        return _read_profile_header(websocket)
    return await _accept_api_key(websocket, presented)


async def _accept_api_key(
    connection: HTTPConnection, presented: str
) -> JSONResponse | None:
    """Match an API key or admin key and record its label, or refuse it.

    Returns:
        JSONResponse | None: The refusal, or None once
            `connection.state.api_key_label` is set.
    """
    if not presented:
        return await _refuse(connection, "Missing bearer token.")

    path: str = connection.url.path
    bool_admin: bool = path.startswith(ADMIN_PATH_PREFIX)
    if bool_admin:
        admin_keys: dict[str, str] = load_admin_keys()
        if not admin_keys:
            # Off, not open: nothing can be presented that would work.
            return _forbidden(f"Admin endpoints are not enabled; set {ADMIN_KEYS_ENV}.")
        label: str | None = _match_key(presented, admin_keys)
        if label is None:
            logger.warning("rejected request to %s: unknown admin key", path)
            return await _refuse(connection, "Unknown admin key.")
    else:
        label = None
        if path == COST_SUMMARY_PATH:
            # The cost summary also opens to an admin key, which sees
            # every caller's spend instead of only its own label's.
            label = _match_key(presented, load_admin_keys())
            connection.state.is_admin = label is not None
        label = label or _match_key(presented, load_api_keys())
        if label is None:
            logger.warning("rejected request to %s: unknown key", path)
            return await _refuse(connection, "Unknown API key.")

    # Downstream handlers and logs identify the caller by label; the key
    # itself is never stored on the request or written anywhere.
    connection.state.api_key_label = label
    # Read only once the key is known to be good, so a caller with no key
    # learns nothing from it.
    return _read_profile_header(connection)


async def _find_grant(
    connection: HTTPConnection, grant_key: str
) -> RunGrant | JSONResponse:
    """Look up a grant key's run grant, or return the refusal for it."""
    store: RunGrantStore | None = run_grant_store(connection.app)
    if store is None:
        return await _refuse(
            connection, "Run grants are not enabled on this deployment."
        )
    try:
        grant: RunGrant | None = await store.find(grant_key)
    except RunGrantStoreUnavailableError as error:
        body = ErrorResponse(error="run_grant_store_unavailable", detail=str(error))
        return JSONResponse(status_code=503, content=body.model_dump())
    if grant is None:
        logger.warning(
            "rejected request to %s: unknown, expired or revoked grant key",
            connection.url.path,
        )
        return await _refuse(connection, "Unknown, expired or revoked grant key.")
    return grant


def _grant_key_scope() -> str:
    """The 403 detail for a grant key used where it does not open."""
    return f"A grant key opens only POST {' and POST '.join(sorted(GRANT_KEY_PATHS))}."


async def _dispatch_grant_key(
    request: Request, call_next: RequestResponseEndpoint, grant_key: str
) -> Response:
    """Authenticate a grant key and attach its run grant to the request.

    The issuer's label stands in for the API key label, so logs and cost
    events name the application that issued the grant. The route reads
    `request.state.run_grant` for the model and the spend limit.
    """
    found: RunGrant | JSONResponse = await _find_grant(request, grant_key)
    if isinstance(found, JSONResponse):
        return found
    grant: RunGrant = found
    store: RunGrantStore | None = run_grant_store(request.app)
    # _find_grant has already refused when grants are off.
    assert store is not None
    if request.method != "POST" or request.url.path not in GRANT_KEY_PATHS:
        logger.warning(
            "refused grant key for run %s on %s %s",
            grant.run_id,
            request.method,
            request.url.path,
        )
        return _forbidden(_grant_key_scope())
    if request.headers.get(PROFILE_HEADER) is not None:
        # A sandbox holds the grant key. Which profile a run is served under
        # is the issuer's decision, recorded in the grant, and never the
        # sandbox's.
        logger.warning(
            "refused %s on a grant key for run %s", PROFILE_HEADER, grant.run_id
        )
        return _forbidden(
            f"{PROFILE_HEADER} cannot be sent with a grant key; the grant "
            "names the run's profile."
        )
    request.state.api_key_label = grant.issuer
    request.state.run_grant = grant
    # One turn per run at a time, so concurrent turns cannot all pass the
    # spend check before any is charged (run_grants.py).
    try:
        token: str | None = await store.begin_turn(grant)
    except RunGrantStoreUnavailableError as error:
        body = ErrorResponse(error="run_grant_store_unavailable", detail=str(error))
        return JSONResponse(status_code=503, content=body.model_dump())
    if token is None:
        body = ErrorResponse(
            error="run_grant_turn_in_flight",
            detail=(
                f"Run {grant.run_id!r} already has a turn in flight; a run "
                "takes one turn at a time. Retry when it finishes."
            ),
        )
        return JSONResponse(
            status_code=429, content=body.model_dump(), headers={"Retry-After": "1"}
        )
    renewing: asyncio.Task[None] = asyncio.create_task(
        _renew_turn_slot(store, grant, token)
    )
    try:
        return await call_next(request)
    finally:
        renewing.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await renewing
        # A missed release is not a lockout: the slot expires within
        # TURN_SLOT_SECONDS once nothing renews it.
        for _ in range(2):
            try:
                await store.end_turn(grant, token)
                break
            except RunGrantStoreUnavailableError:
                continue


async def _renew_turn_slot(store: RunGrantStore, grant: RunGrant, token: str) -> None:
    """Keep the run's turn slot while this turn runs, however long it takes."""
    while True:
        await asyncio.sleep(TURN_RENEW_SECONDS)
        try:
            if not await store.renew_turn(grant, token):
                return
        except RunGrantStoreUnavailableError:
            # The next renewal tries again; the slot outlives one miss.
            continue


async def _accept_user_token(
    connection: HTTPConnection, presented: str, method: str
) -> JSONResponse | None:
    """Verify a user token and attach what it grants, or refuse it.

    The issuing key's label stands in for the API key label, so the token's
    spend counts against the application. The user it names is the caller,
    which the caller context and the rate limiter read from
    `connection.state.user_token`.

    Args:
        connection: The request, or a WebSocket.
        presented: The token.
        method: The HTTP method, or WEBSOCKET_METHOD for a socket; with the
            path, what the token's capabilities must open.

    Returns:
        JSONResponse | None: The refusal, or None once the state is set.
    """
    path: str = connection.url.path
    try:
        token: UserToken = verify_user_token(presented)
    except (InvalidUserTokenError, UserTokensNotConfiguredError) as error:
        logger.warning("rejected user token on %s: %s", path, error)
        return await _refuse(connection, str(error))
    if not auth_disabled() and token.issuer not in set(load_api_keys().values()):
        # The application's key was removed, which ends its users' tokens too.
        logger.warning(
            "rejected user token %s: issuer %r has no API key",
            token.token_id,
            token.issuer,
        )
        return await _refuse(connection, "The key that issued this token is gone.")
    try:
        await check_not_revoked(run_grant_store(connection.app), token)
    except RunGrantStoreUnavailableError as error:
        body = ErrorResponse(error="run_grant_store_unavailable", detail=str(error))
        return JSONResponse(status_code=503, content=body.model_dump())
    except InvalidUserTokenError as error:
        return await _refuse(connection, str(error))
    if not token.opens(method, path):
        logger.warning("refused user token %s on %s %s", token.token_id, method, path)
        return _forbidden(
            f"This user token opens {', '.join(token.capabilities)}, which does "
            f"not include {method} {path}."
        )
    if connection.headers.get(PROFILE_HEADER) is not None:
        return _forbidden(
            f"{PROFILE_HEADER} cannot be sent with a user token; the token "
            "names its profile."
        )
    connection.state.api_key_label = token.issuer
    connection.state.user_token = token
    if token.profile_id is not None and path in PROFILE_PATHS:
        connection.state.model_profile_id = token.profile_id
    return None


_PROFILE_ID: Final[re.Pattern[str]] = re.compile(PROFILE_ID_PATTERN)


def _read_profile_header(request: HTTPConnection) -> JSONResponse | None:
    """Record the model profile an API key's request names, or refuse it.

    `X-Model-Profile` asks for a call to be served with one profile's keys.
    It is honored only on the endpoints that can do that. Anywhere else the
    call would run on the service's own keys while the caller believes
    otherwise, so the header is refused there rather than ignored.

    Returns:
        JSONResponse | None: A 400 for a malformed id or an endpoint that
            cannot serve a profile; None when there is no header or it is
            usable, in which case `request.state.model_profile_id` holds it.
    """
    profile_id: str | None = request.headers.get(PROFILE_HEADER)
    if profile_id is None:
        return None
    profile_id = profile_id.strip()
    if not _PROFILE_ID.match(profile_id):
        body = ErrorResponse(
            error="invalid_model_profile",
            detail=f"{PROFILE_HEADER} is not a valid profile id.",
        )
        return JSONResponse(status_code=400, content=body.model_dump())
    if request.url.path not in PROFILE_PATHS:
        body = ErrorResponse(
            error="model_profile_not_supported",
            detail=(
                f"{PROFILE_HEADER} is not supported on {request.url.path}: the "
                "call would run on the service's own provider keys. It is "
                f"honored on {', '.join(sorted(PROFILE_PATHS))}."
            ),
            profile_id=profile_id,
        )
        return JSONResponse(status_code=400, content=body.model_dump())
    request.state.model_profile_id = profile_id
    return None


async def _refuse(request: HTTPConnection, detail: str) -> JSONResponse:
    """Refuse a request that presented no usable key, counting it first.

    `RateLimitMiddleware` runs inside this one, because it keys on the label
    resolved here, so a request refused here never reaches the counter. Without
    counting, a caller holding no key can retry without bound: every attempt
    costs a log line, and on a metered log sink that is the caller spending the
    deployment's money without ever authenticating.

    Once the address is over budget the answer becomes 429 rather than 401.
    Both refuse the request; the 429 also tells the caller when to stop.

    Args:
        request: The request being refused.
        detail: Why the key was not accepted.

    Returns:
        JSONResponse: A 401, or a 429 once the caller is over budget.
    """
    allowed, resets_in = await count_unauthenticated(request)
    if not allowed:
        return too_many_requests(rate_limit(), window_seconds(), resets_in)
    return _unauthorized(detail)


def _forbidden(detail: str) -> JSONResponse:
    """Build the 403 body for an admin surface that is switched off."""
    body = ErrorResponse(error="forbidden", detail=detail)
    return JSONResponse(status_code=403, content=body.model_dump())


def _unauthorized(detail: str) -> JSONResponse:
    """Build the 401 body, matching the service-wide error shape."""
    body = ErrorResponse(error="unauthorized", detail=detail)
    return JSONResponse(
        status_code=401,
        content=body.model_dump(),
        # RFC 9110: a 401 states the scheme the client should use.
        headers={"WWW-Authenticate": "Bearer"},
    )
