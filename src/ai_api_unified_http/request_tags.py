# src/ai_api_unified_http/request_tags.py

"""
A client's own tags on the log and cost events its calls emit.

A request's `tags` label everything the call emits, cost events included,
as `tag_<name>` fields. A client uses them to split its spend or find its
calls by its own terms: a feature, an experiment arm, a customer of its own.

The library's rules apply, checked by `validate_observability_tags`: at most
20 tags, names of lowercase letters, digits and underscores, scalar values of
at most 128 characters. A name this service sets itself is also refused, so
a client cannot overwrite it: `team` and `project` (from the X-Team-Id and
X-Project-Id headers), `run_id`, the model profile's `profile_id` and
`credential_ref`, the library's top-level `tenant` and `purpose`, and any tag
already in the request's context, such as a run grant's own tags. Cost rollups group by key, team, project, user and model
only, so a client's tags label its spend and never move it to another group.

Tags are pushed into the request's context and never popped, as the model
profile's tags are. The request runs in its own task, whose context ends
with it, and a streamed response is produced after the route has returned,
in a task that copies the route's context. The library's `observability_tags`
block would pop the tags when the route returned, before the stream ran, and
take the profile's tags pushed inside the block with them.
"""

import logging
from collections.abc import Mapping
from typing import Any, Final

import ai_api_unified
import ai_api_unified.middleware as library_middleware
from ai_api_unified.middleware import get_observability_context
from ai_api_unified.middleware.observability_runtime import push_observability_tags

from .request_record import caller_is_application

# The library release that checks caller tags. On an earlier one, a request
# with tags is refused and a request without them is served as before.
TAGS_LIBRARY_VERSION: Final[str] = "4.11.0"

# Names this service sets on a request's events itself, whatever the client,
# and the library's two attribution tags it copies to top-level cost event
# fields outside the tag_ namespace: `tenant`, and `purpose`, which comes from
# the per-call purpose hint. Attribution is the API key's, its headers' or
# the grant's to set, never a browser's or a sandbox's.
SERVICE_TAG_KEYS: Final[frozenset[str]] = frozenset(
    {
        "team",
        "project",
        "run_id",
        "profile_id",
        "credential_ref",
        "tenant",
        "purpose",
    }
)

# The tag the library's per-call purpose hint sets.
PURPOSE_TAG: Final[str] = "purpose"

logger: Final[logging.Logger] = logging.getLogger(__name__)


class InvalidTagsError(Exception):
    """A request's tags broke a rule, or this service cannot take tags yet.

    Attributes:
        detail: Why, naming the tag when one tag is at fault.
        tag: The tag at fault, or None when the tags as a whole are.
    """

    def __init__(self, detail: str, tag: str | None = None) -> None:
        super().__init__(detail)
        self.detail: str = detail
        self.tag: str | None = tag


def tags_supported() -> bool:
    """Whether the installed library checks caller tags.

    Returns:
        bool: True from ai-api-unified 4.11.0.
    """
    return hasattr(library_middleware, "validate_observability_tags")


def _reserved_tag_keys() -> frozenset[str]:
    """The names a client may not use on this request.

    Returns:
        frozenset[str]: This service's own tag names, and every tag the
            request's context already carries, such as a run grant's.
    """
    present: Mapping[str, str] = get_observability_context().tags or {}
    return SERVICE_TAG_KEYS | frozenset(present)


def checked_tags(tags: Mapping[str, Any] | None) -> dict[str, str]:
    """Check a request's tags and return them as the events carry them.

    Args:
        tags: The client's tags, or None.

    Returns:
        dict[str, str]: The tags with every value as text. Empty for none.

    Raises:
        InvalidTagsError: A tag broke a rule, or the library predates tags.
    """
    if not tags:
        return {}
    if not tags_supported():
        raise InvalidTagsError(
            f"Tags cannot be used on this service yet: they need "
            f"ai-api-unified {TAGS_LIBRARY_VERSION}, and it runs "
            f"{ai_api_unified.__version__}."
        )
    try:
        return dict(
            library_middleware.validate_observability_tags(
                tags, extra_reserved_keys=_reserved_tag_keys()
            )
        )
    except library_middleware.AiObservabilityTagError as error:
        raise InvalidTagsError(str(error), error.key) from error


def apply_request_tags(
    tags: Mapping[str, Any] | None, purpose: str | None = None
) -> dict[str, str]:
    """Check a request's tags and purpose and add them to the rest of its events.

    Call before anything that can spend, so a bad tag costs nothing. The
    tags stay on the request's context until the request ends; see the
    module docstring for why they are not popped.

    Args:
        tags: The client's tags, or None.
        purpose: The request's `purpose`, or None. See `checked_purpose`.

    Returns:
        dict[str, str]: The tags added, the purpose not among them. Empty
            for none.

    Raises:
        InvalidTagsError: A tag or the purpose broke a rule, or the library
            predates tags.
    """
    checked: dict[str, str] = checked_tags(tags)
    stated: str | None = checked_purpose(purpose)
    if checked:
        push_observability_tags(checked)
    if stated is not None:
        push_observability_tags({PURPOSE_TAG: stated})
    return checked


def checked_purpose(purpose: str | None) -> str | None:
    """Check a request's `purpose`, the library's per-call purpose hint.

    The library takes the hint as a provider option and puts it on the
    call's events as the `purpose` tag, which the cost events carry as a
    top-level `purpose` field. Not every call takes provider options
    (embeddings, images and speech do not), so the service sets the same
    tag itself, before the call, on every route.

    `purpose` is attribution: it says what spend was for. So only a caller
    with a service API key may state it. A run grant key and a user token
    are refused, as a `tags` entry named `purpose` is.

    Args:
        purpose: The stated purpose, or None.

    Returns:
        str | None: The purpose as the events carry it; None for none.

    Raises:
        InvalidTagsError: The caller may not state one, or it breaks the
            rule for a tag's value.
    """
    if purpose is None:
        return None
    if not caller_is_application():
        raise InvalidTagsError(
            "purpose says what spend was for, so only a service API key may "
            "set it; a run grant key or a user token may not.",
            PURPOSE_TAG,
        )
    if not tags_supported():
        raise InvalidTagsError(
            f"purpose cannot be used on this service yet: it needs "
            f"ai-api-unified {TAGS_LIBRARY_VERSION}, and it runs "
            f"{ai_api_unified.__version__}."
        )
    try:
        # A purpose is a tag's value, so the library's rule for one applies.
        # It is checked under a stand-in name: `purpose` itself is reserved.
        checked: Mapping[str, str] = library_middleware.validate_observability_tags(
            {"stated_purpose": purpose}
        )
    except library_middleware.AiObservabilityTagError as error:
        raise InvalidTagsError(
            str(error).replace("stated_purpose", PURPOSE_TAG), PURPOSE_TAG
        ) from error
    return checked["stated_purpose"]


def apply_metadata_tags(metadata: Any) -> dict[str, str]:
    """Use an OpenAI request's `metadata` as its tags, when it can be.

    OpenAI accepts metadata these rules refuse, such as mixed-case names and
    values up to 512 characters, and a request that OpenAI would serve is
    never refused here over it. Metadata that breaks a rule is left off the
    events, with a warning naming the rule, never a value.

    Args:
        metadata: The request's `metadata`, whatever its type.

    Returns:
        dict[str, str]: The tags added. Empty when there were none to add.
    """
    if not metadata or not tags_supported():
        return {}
    if not isinstance(metadata, Mapping):
        logger.warning(
            "metadata left off the events: it is a %s, not an object",
            type(metadata).__name__,
        )
        return {}
    try:
        return apply_request_tags(metadata)
    except InvalidTagsError as error:
        # The library's message names the tag in repr, which escapes control
        # characters, and never quotes a value.
        logger.warning("metadata left off the events: %s", error.detail)
        return {}
