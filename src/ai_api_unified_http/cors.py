# src/ai_api_unified_http/cors.py

"""
The browser origins this deployment serves.

CORS is the browser's contract for HTTP: a page from an origin not listed
here cannot read the response. Browsers apply no such check to WebSockets, so
the socket route reads the same list and refuses any other origin itself.
Without that check, any page a user visits could open a session on a
deployment that runs without authentication.
"""

import os
from typing import Final

# Browser callers need CORS. Default covers the local test web app
# (make webapp); deployments override with their web apps' origins.
DEFAULT_CORS_ORIGINS: Final[str] = "http://localhost:3000,http://127.0.0.1:3000"
CORS_ORIGINS_ENV: Final[str] = "HTTP_CORS_ORIGINS"


def cors_origins() -> list[str]:
    """Comma-separated origins from HTTP_CORS_ORIGINS, else the local default."""
    raw: str = os.environ.get(CORS_ORIGINS_ENV, DEFAULT_CORS_ORIGINS)
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def origin_allowed(origin: str | None) -> bool:
    """Whether a WebSocket from this `Origin` may connect.

    Args:
        origin: The upgrade request's `Origin` header. Browsers always send
            one; other clients usually do not.

    Returns:
        bool: True with no header, for an origin in the list, or when the
            list allows any origin with `*`.
    """
    if origin is None:
        return True
    allowed: list[str] = cors_origins()
    return "*" in allowed or origin.strip() in allowed
