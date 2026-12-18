# src/ai_api_unified_http/batch_ids.py

"""
Batch ids that work only for the caller that submitted the batch.

Every caller's batches go to the same provider account, on this service's
keys, so the provider's id alone would let any caller read, collect or
cancel any other caller's batch. The submit response therefore returns the
library's id with a stamp after it: `claude:msgbatch_01...~<stamp>`. The
stamp is an HMAC-SHA256 of the caller's label, the engine and the id, under
the service's secret (`HTTP_USER_TOKEN_SECRETS`, the key list user tokens and
sandbox ids use, with its own domain so a stamp means nothing elsewhere).
Status, results and cancel recompute it for the caller asking, and an id
whose stamp does not match is answered as if no such batch existed.

A stamp needs no storage, so it outlives restarts and scale-to-zero and lasts
as long as the provider keeps the batch. Rotation works as it does for user
tokens: the first key stamps, every listed key verifies. Without a key the
service cannot stamp or check, so the batch routes answer 503.
"""

import base64
import hmac
from hashlib import sha256
from typing import Final

from .user_tokens import USER_TOKEN_SECRETS_ENV, signing_keys

# Separates the library's id from the stamp. Neither the library's ids
# (`claude:msgbatch_...`, `batch_...`) nor base64url text contains it.
STAMP_SEPARATOR: Final[str] = "~"
_DOMAIN: Final[bytes] = b"ai-api-unified-http/batch-id/v1\x00"


class BatchIdsNotConfiguredError(RuntimeError):
    """Raised when the service has no secret to stamp batch ids with."""

    def __init__(self) -> None:
        super().__init__(
            f"Batches are off on this deployment: set {USER_TOKEN_SECRETS_ENV} "
            "to a secret of at least 32 characters, made with `openssl rand "
            "-hex 32`. The service stamps each batch id with it, so that only "
            "the caller that submitted a batch can read or cancel it."
        )


class BatchNotFoundError(LookupError):
    """Raised when a batch id was not issued to the caller presenting it."""


def batch_ids_on() -> bool:
    """Whether the service can stamp batch ids."""
    return bool(signing_keys())


def _stamp(key: bytes, caller: str, engine: str, batch_id: str) -> str:
    """The stamp for one caller's batch on one engine, under one key."""
    message: bytes = b"\x00".join(
        (
            _DOMAIN + caller.encode("utf-8"),
            engine.strip().lower().encode("utf-8"),
            batch_id.encode("utf-8"),
        )
    )
    digest: bytes = hmac.new(key, message, sha256).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def stamp_batch_id(caller: str, engine: str, batch_id: str) -> str:
    """Return the id a caller gets for its batch: the library's id, stamped.

    Args:
        caller: The label of the caller that submitted the batch.
        engine: The engine that holds it.
        batch_id: The library's id for it.

    Raises:
        BatchIdsNotConfiguredError: No secret is set.
    """
    keys: list[bytes] = signing_keys()
    if not keys:
        raise BatchIdsNotConfiguredError()
    return f"{batch_id}{STAMP_SEPARATOR}{_stamp(keys[0], caller, engine, batch_id)}"


def open_batch_id(caller: str, engine: str, presented: str) -> str:
    """Return the library's id inside a stamped id this caller was issued.

    Args:
        caller: The label of the caller asking.
        engine: The engine the caller says holds the batch.
        presented: The id from the request path.

    Returns:
        str: The library's id, to pass to the client.

    Raises:
        BatchIdsNotConfiguredError: No secret is set.
        BatchNotFoundError: The id has no stamp, or its stamp was not made
            for this caller and engine under any configured key. An id from
            before stamping (3.0.0) is one of these.
    """
    keys: list[bytes] = signing_keys()
    if not keys:
        raise BatchIdsNotConfiguredError()
    batch_id, separator, stamp = presented.rpartition(STAMP_SEPARATOR)
    if not separator or not batch_id or not stamp:
        raise BatchNotFoundError(presented)
    for key in keys:
        if hmac.compare_digest(_stamp(key, caller, engine, batch_id), stamp):
            return batch_id
    raise BatchNotFoundError(presented)
