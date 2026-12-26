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

# Largest accepted body on the routes that take images, PDFs, and files.
MAX_MEDIA_REQUEST_BYTES_ENV: Final[str] = "HTTP_MAX_MEDIA_REQUEST_BYTES"
# 28 MiB: the library takes up to 20 MB of media inline per message, which
# base64 grows by a third (about 26.7 MiB), plus the JSON around it.
DEFAULT_MAX_MEDIA_REQUEST_BYTES: Final[int] = 28 * 1_048_576
# The routes whose bodies may carry media, so they get the media limit.
MEDIA_PATHS: Final[frozenset[str]] = frozenset(
    {
        "/v1/completions",
        "/v1/structured",
        "/v1/conversations/turn",
        "/v1/embeddings/multimodal",
        # Recorded audio, base64-encoded; the library refuses over 19 MB.
        "/v1/transcriptions",
        # First and last frames and reference images.
        "/v1/videos",
        "/openai/v1/chat/completions",
        "/openai/v1/responses",
    }
)

_METHODS_WITH_BODIES: Final[frozenset[str]] = frozenset({"POST", "PUT", "PATCH"})

logger: Final[logging.Logger] = logging.getLogger(__name__)


def _env_bytes(name: str, default: int) -> int:
    """A byte count from the environment, or the default when unset or bad."""
    raw: str = os.environ.get(name, str(default)).strip()
    try:
        value: int = int(raw)
    except ValueError:
        logger.warning(
            "%s=%r is not an integer; falling back to %s", name, raw, default
        )
        return default
    return max(value, 0)


def max_request_bytes() -> int:
    """Return the configured body ceiling in bytes, or 0 when disabled."""
    return _env_bytes(MAX_REQUEST_BYTES_ENV, DEFAULT_MAX_REQUEST_BYTES)


def max_media_request_bytes() -> int:
    """Return the body ceiling for media routes, never below the general one."""
    general: int = max_request_bytes()
    media: int = _env_bytes(
        MAX_MEDIA_REQUEST_BYTES_ENV, DEFAULT_MAX_MEDIA_REQUEST_BYTES
    )
    if general == 0:
        return 0
    return max(media, general)


def limit_for(path: str) -> tuple[int, str]:
    """The body ceiling for one path, and the setting that raises it."""
    if path in MEDIA_PATHS:
        return max_media_request_bytes(), MAX_MEDIA_REQUEST_BYTES_ENV
    return max_request_bytes(), MAX_REQUEST_BYTES_ENV


class RequestSizeLimitMiddleware:
    """Refuse a request whose body exceeds the configured ceiling.

    Plain ASGI rather than `BaseHTTPMiddleware`, because counting a chunked
    body means wrapping the `receive` channel the route reads from.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app: ASGIApp = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Check the declared or counted length, then pass the request along."""
        limit: int
        setting: str
        limit, setting = (
            limit_for(scope.get("path", "")) if scope["type"] == "http" else (0, "")
        )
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
                await _too_large(scope, declared, limit, setting)(scope, receive, send)
                return
            await self.app(scope, receive, send)
            return

        # No declared length: read the body before the route does, stopping
        # as soon as it passes the limit. This runs before authentication,
        # so the held bytes cost the service memory whoever sent them: a
        # chunked body gets the general limit even on a media route. A media
        # upload over it declares Content-Length, which every HTTP client
        # sends for a JSON body.
        if limit > max_request_bytes():
            limit, setting = max_request_bytes(), MAX_REQUEST_BYTES_ENV
        messages: list[Message] = []
        received: int = 0
        while True:
            message: Message = await receive()
            messages.append(message)
            if message["type"] != "http.request":
                break
            received += len(message.get("body", b""))
            if received > limit:
                await _too_large(scope, received, limit, setting, bool_counted=True)(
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
    scope: Scope, size: int, limit: int, setting: str, bool_counted: bool = False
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
            f"{setting} on the deployment."
        ),
    )


def _refused(status_code: int, error: str, detail: str) -> JSONResponse:
    """Build a refusal in the service-wide error shape."""
    body = ErrorResponse(error=error, detail=detail)
    return JSONResponse(status_code=status_code, content=body.model_dump())
