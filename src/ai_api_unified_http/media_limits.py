# src/ai_api_unified_http/media_limits.py

"""
The text in a request that may carry media stays under the general limit.

The media routes take bodies up to HTTP_MAX_MEDIA_REQUEST_BYTES (28 MiB) so
images and PDFs fit, but that allowance is for the media. Everything else in
the body (prompts, history, tool schemas, and text files, which reach the
model as text) is held to HTTP_MAX_REQUEST_BYTES, as on any other route, so
a text-only request cannot use the larger limit to run up a bigger bill.
"""

from typing import Any, Final

from .request_limits import MAX_REQUEST_BYTES_ENV, max_request_bytes

# The types counted as media: images and PDFs. A text file is text.
_BINARY_MEDIA_PREFIXES: Final[tuple[str, ...]] = ("image/", "application/pdf")
# A small allowance per key and value for the JSON around them.
_PER_ITEM_BYTES: Final[int] = 4


class TextTooLargeError(ValueError):
    """The non-media part of a request is over the general body limit."""

    def __init__(self, size: int, limit: int) -> None:
        super().__init__(
            f"The request's text (everything but images and PDFs) is about "
            f"{size} bytes, over the limit of {limit}. Images and PDFs may "
            f"take the larger media limit; text may not. Split the work "
            f"across calls, or raise {MAX_REQUEST_BYTES_ENV} on the deployment."
        )
        self.size: int = size
        self.limit: int = limit


def _is_binary(mime_type: Any) -> bool:
    return isinstance(mime_type, str) and mime_type.strip().lower().startswith(
        _BINARY_MEDIA_PREFIXES
    )


def _is_binary_data_url(value: Any) -> bool:
    return (
        isinstance(value, str)
        and value.startswith("data:")
        and _is_binary(value[5:].split(";", 1)[0])
    )


def text_bytes(value: Any) -> int:
    """About how many bytes of `value` are not binary media.

    Skipped: a neutral media part's `data` when it is an image or a PDF, an
    attachment's `data` when it is one, and an OpenAI `image_url` or `file`
    data URL of either type.
    """
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        skip: set[str] = set()
        if "data" in value and _is_binary(value.get("mime_type")):
            # A neutral media part, or a native attachment.
            skip.add("data")
        if _is_binary_data_url(value.get("url")):
            # An OpenAI image_url part's inner object.
            skip.add("url")
        if _is_binary_data_url(value.get("file_data")):
            # An OpenAI file part's inner object.
            skip.add("file_data")
        return sum(
            len(str(key)) + _PER_ITEM_BYTES + text_bytes(item)
            for key, item in value.items()
            if key not in skip
        )
    if isinstance(value, (list, tuple)):
        return sum(_PER_ITEM_BYTES + text_bytes(item) for item in value)
    return _PER_ITEM_BYTES


def check_text_within_limit(request: Any) -> None:
    """Raise TextTooLargeError when a parsed request's text is over the limit.

    Args:
        request: The parsed request model.

    Raises:
        TextTooLargeError: The text is over HTTP_MAX_REQUEST_BYTES.
    """
    limit: int = max_request_bytes()
    if limit == 0:
        return
    dumped: Any = request.model_dump() if hasattr(request, "model_dump") else request
    size: int = text_bytes(dumped)
    if size > limit:
        raise TextTooLargeError(size, limit)
