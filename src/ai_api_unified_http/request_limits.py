# src/ai_api_unified_http/request_limits.py

"""
Ceiling on the size of a request body.

The rate limiter counts requests, which bounds how *often* a caller can spend
but not how much any one call costs. A prompt is billed by the token, so a
single oversized body can cost more than the whole rest of the window, and the
limiter reports the caller as well inside their budget while it happens.

A request that declares `Content-Length` is refused before its body is read,
so an oversized one costs the service nothing beyond the headers. A request
sent chunked declares no length, so its body is read up to the limit before
the route sees it, and refused the moment it passes the limit. Every route
reads the whole body to parse it anyway, so holding it first costs no more
memory than the route would use.
"""

import logging
import os
from typing import Final

from fastapi.responses import JSONResponse
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .schemas import ErrorResponse

# Largest accepted request body. Zero disables the check.
MAX_REQUEST_BYTES_ENV: Final[str] = "HTTP_MAX_REQUEST_BYTES"

# 1 MiB. Comfortably above any reasonable prompt, conversation history, or
# embeddings batch, and far below the size at which one request becomes an
# interesting way to spend someone else's provider budget.
DEFAULT_MAX_REQUEST_BYTES: Final[int] = 1_048_576

_METHODS_WITH_BODIES: Final[frozenset[str]] = frozenset({"POST", "PUT", "PATCH"})

logger: Final[logging.Logger] = logging.getLogger(__name__)


def max_request_bytes() -> int:
    """Return the configured body ceiling in bytes, or 0 when disabled."""
    raw: str = os.environ.get(
        MAX_REQUEST_BYTES_ENV, str(DEFAULT_MAX_REQUEST_BYTES)
    ).strip()
    try:
        value: int = int(raw)
    except ValueError:
        logger.warning(
            "%s=%r is not an integer; falling back to %s",
            MAX_REQUEST_BYTES_ENV,
            raw,
            DEFAULT_MAX_REQUEST_BYTES,
        )
        return DEFAULT_MAX_REQUEST_BYTES
    return max(value, 0)


class RequestSizeLimitMiddleware:
    """Refuse a request whose body exceeds the configured ceiling.

    Plain ASGI rather than `BaseHTTPMiddleware`, because counting a chunked
    body means wrapping the `receive` channel the route reads from.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app: ASGIApp = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Check the declared or counted length, then pass the request along."""
        limit: int = max_request_bytes()
        if (
            scope["type"] != "http"
            or limit == 0
            or scope["method"] not in _METHODS_WITH_BODIES
        ):
            await self.app(scope, receive, send)
            return

        raw: str | None = Headers(scope=scope).get("content-length")
        if raw is not None:
            try:
                declared: int = int(raw)
            except ValueError:
                await _refused(
                    400,
                    "invalid_request",
                    f"Content-Length {raw!r} is not an integer.",
                )(scope, receive, send)
                return
            if declared > limit:
                await _too_large(scope, declared, limit)(scope, receive, send)
                return
            await self.app(scope, receive, send)
            return

        # No declared length: read the body before the route does, stopping
        # as soon as it passes the limit.
        messages: list[Message] = []
        received: int = 0
        while True:
            message: Message = await receive()
            messages.append(message)
            if message["type"] != "http.request":
                break
            received += len(message.get("body", b""))
            if received > limit:
                await _too_large(scope, received, limit, bool_counted=True)(
                    scope, receive, send
                )
                return
            if not message.get("more_body", False):
                break

        async def replay() -> Message:
            """Hand the held messages to the route, then the live channel."""
            if messages:
                return messages.pop(0)
            # A streaming response listens here for the client disconnecting.
            return await receive()

        await self.app(scope, replay, send)


def _too_large(
    scope: Scope, size: int, limit: int, bool_counted: bool = False
) -> JSONResponse:
    """Log and build the 413 for a body over the limit."""
    logger.warning(
        "refused %s %s: body of %s%s bytes is over the %s byte limit",
        scope["method"],
        scope["path"],
        "at least " if bool_counted else "",
        size,
        limit,
    )
    described: str = f"at least {size}" if bool_counted else str(size)
    return _refused(
        413,
        "request_too_large",
        (
            f"Request body is {described} bytes, over the limit of "
            f"{limit}. Split the work across calls, or raise "
            f"{MAX_REQUEST_BYTES_ENV} on the deployment."
        ),
    )


def _refused(status_code: int, error: str, detail: str) -> JSONResponse:
    """Build a refusal in the service-wide error shape."""
    body = ErrorResponse(error=error, detail=detail)
    return JSONResponse(status_code=status_code, content=body.model_dump())
