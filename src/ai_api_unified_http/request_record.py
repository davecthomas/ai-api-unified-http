# src/ai_api_unified_http/request_record.py

"""
The request record of an answer: its id, which model answered, and what
every provider call in it cost.

The library keeps one record per request, an `AIRequestCostReport`, and
writes it to the cost topic as an `ai_api_request_cost` event. That event
reaches the cost file. This module puts the same record on the HTTP answer,
so a caller can keep the id beside its own decision and can read which model
answered without reading the cost file.

**One HTTP request, one id.** Every HTTP request has an id before its first
provider call. It goes out as the `X-Request-Id` response header, even on a
stream, and a caller with a service API key can choose it by sending the
same header. The library's `set_request_id` (4.27.0) holds the id in
context, and every request the library opens there carries it as
`request_id`, a response cache hit included. The service sets it once per
HTTP request (`request_id_bound`), after authentication.

The library's records are otherwise as they were, and the library opens the
request for almost every call. A route that makes several library calls for
one answer (a video job's submit and download) writes one record per call,
all under the one id.

**Reading the record.** A result envelope carries it as `result.cost` and a
failed request as `exception.cost`. A call with no envelope (embeddings,
classification, images, speech, transcription, video, a batch's results) is
made inside `collected_records`, which uses the library's
`collect_request_cost_reports`.

**A request that failed can still cost money**: an answer cut off at the
token limit, a refusal the provider bills, a transcription one engine
answered in part. `request_id_bound` keeps every record of the HTTP request,
and `failed_request_fields` puts what they cost on the error body, whichever
error the route turned the failure into.

**Unknown is not free.** A call the provider charged for and the library
could not price counts in `unpriced_calls`, and the amounts it would be part
of are null. "0" means the provider charged nothing.

The record holds no prompt text, no answer text and no exception message.
The library tests that, and nothing here adds any.
"""

import re
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from decimal import Decimal
from typing import Any, Final

from ai_api_unified import (
    AIRequestCostReport,
    AITokenUsage,
    collect_request_cost_reports,
    reset_request_id,
    set_request_id,
)
from starlette.datastructures import MutableHeaders
from starlette.requests import HTTPConnection
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Carries the request's id: on a request, the caller's own; on every
# response, the one used.
REQUEST_ID_HEADER: Final[str] = "X-Request-Id"

# An id a caller may choose: what a UUID, a ULID, a trace id or a
# `prefix:serial` key looks like. Anything else is ignored, not refused: a
# proxy can add this header on its own, and a request must not fail for it.
_SUPPLIED_ID_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
)

_ID_NOTE: Final[str] = "request_id"
# Set once authentication has shown the caller holds a service API key.
_APPLICATION_NOTE: Final[str] = "application"
# Every library record that closed before the response started.
_REPORTS_NOTE: Final[str] = "reports"
# The batch id the caller presented, which is stamped for that caller.
_BATCH_ID_NOTE: Final[str] = "batch_id"

# What is known about the current HTTP request's record. A dict, not a
# value: the route runs in a task that works on a copy of the middleware's
# context, and only a shared object carries a change back out to it.
_NOTES: ContextVar[dict[str, Any] | None] = ContextVar(
    "ai_api_unified_http_request_record_notes", default=None
)


def new_request_id() -> str:
    """A fresh id, in the form the library mints its own."""
    return uuid.uuid4().hex


def supplied_request_id(value: str | None) -> str | None:
    """A caller's own id when it is one the service accepts, else None."""
    if value is None:
        return None
    stripped: str = value.strip()
    return stripped if _SUPPLIED_ID_PATTERN.fullmatch(stripped) else None


class RequestIdMiddleware:
    """Give every HTTP request an id and return it as `X-Request-Id`.

    Plain ASGI, and registered just inside CORS: the header is then on every
    response, an auth refusal and an enveloped 500 included, and it is set
    when the response starts, which for a stream is before its first event.

    The id minted here stands until `adopt_caller_request_id` replaces it
    with the caller's own, once authentication has said who is asking.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app: ASGIApp = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Serve one connection with its notes in place."""
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        notes: dict[str, Any] = {_ID_NOTE: new_request_id()}
        token: Token[dict[str, Any] | None] = _NOTES.set(notes)

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = notes[_ID_NOTE]
            await send(message)

        try:
            await self.app(
                scope, receive, send_with_id if scope["type"] == "http" else send
            )
        finally:
            _NOTES.reset(token)


def adopt_caller_request_id(connection: HTTPConnection) -> None:
    """Use the caller's own `X-Request-Id` as this request's id, when allowed.

    Called once authentication has run. A service API key may name the id:
    its holder is the application that keeps the audit trail. A run grant
    key and a user token may not. Each is handed to a sandbox or a browser,
    and one that could choose the id could write its spend under an id
    another request's record already carries.

    An id that is not accepted is ignored and the minted one stands; the
    response header says which id was used.
    """
    notes: dict[str, Any] | None = _NOTES.get()
    if notes is None:
        return
    state: Any = connection.state
    if getattr(state, "run_grant", None) is not None:
        return
    if getattr(state, "user_token", None) is not None:
        return
    notes[_APPLICATION_NOTE] = "1"
    supplied: str | None = supplied_request_id(
        connection.headers.get(REQUEST_ID_HEADER)
    )
    if supplied is not None:
        notes[_ID_NOTE] = supplied


def caller_is_application() -> bool:
    """Whether the caller holds a service API key, not a grant key or user token.

    What the application alone may set (its own request id, a call's
    `purpose`) is refused or ignored for the other two. True outside any
    HTTP request, where the caller is this process.
    """
    notes: dict[str, Any] | None = _NOTES.get()
    return notes is None or _APPLICATION_NOTE in notes


def current_request_id() -> str | None:
    """The current HTTP request's id; None outside any request."""
    notes: dict[str, Any] | None = _NOTES.get()
    return notes[_ID_NOTE] if notes is not None else None


@contextmanager
def request_id_bound(connection: HTTPConnection) -> Iterator[None]:
    """Settle this request's id and hand it to the library.

    Entered by the caller context middleware: after authentication, and in
    the context the route runs in and its stream is read in. The library
    reads the id when a request opens, and a stream's opens at its first
    read.

    Every record that closes inside is kept for `failed_request_fields`. A
    stream's closes after the response started, so it is not among them; the
    exception that ends a stream carries its own.
    """
    adopt_caller_request_id(connection)
    notes: dict[str, Any] | None = _NOTES.get()
    token: Any = set_request_id(current_request_id())
    try:
        with collect_request_cost_reports() as reports:
            if notes is not None:
                notes[_REPORTS_NOTE] = reports
            yield
    finally:
        reset_request_id(token)


def name_batch(batch_id: str) -> None:
    """Say which batch id the caller presented, for the calls that read it.

    The library's record names a batch by the library's own id. A caller
    knows its batch by the id stamped for it (batch_ids.py), so that is the
    one its answer's `calls` give.
    """
    notes: dict[str, Any] | None = _NOTES.get()
    if notes is not None:
        notes[_BATCH_ID_NOTE] = batch_id


def reports_of(source: Any) -> list[AIRequestCostReport]:
    """The request records a library object carries, in closing order.

    Args:
        source: A report; a list of them; a result envelope or an exception
            (`.cost`); a request scope (`.report`); or what
            `collected_records` yields (`.reports`). A test double with none
            of these reads as no record.

    Returns:
        list[AIRequestCostReport]: The records; empty when there are none.
    """
    if isinstance(source, AIRequestCostReport):
        return [source]
    if isinstance(source, (list, tuple)):
        return [item for item in source if isinstance(item, AIRequestCostReport)]
    for name in ("cost", "report"):
        value: Any = getattr(source, name, None)
        if isinstance(value, AIRequestCostReport):
            return [value]
    several: Any = getattr(source, "reports", None)
    if isinstance(several, (list, tuple)):
        return reports_of(several)
    return []


def request_id_of(source: Any = None) -> str | None:
    """The id an answer states: the HTTP request's, else the record's own.

    The two are the same on a request the service served: the library gives
    every record the id `request_id_bound` set.
    """
    current: str | None = current_request_id()
    if current is not None:
        return current
    reports: list[AIRequestCostReport] = reports_of(source)
    return reports[-1].request_id if reports else None


def _sum(values: Sequence[Any]) -> str | None:
    """The total of the amounts as a decimal string; None when one is unknown."""
    if any(value is None for value in values):
        return None
    return str(sum((Decimal(str(value)) for value in values), Decimal(0)))


def served_cost(calls: Sequence[Any]) -> str | None:
    """What the answer cost: every call the library marked served, added.

    A turn the provider paused and the engine resumed is one answer made of
    several calls, each marked served, so the first or the last of them is
    only part of the cost.

    A served call nobody charges for (a refusal Claude does not bill, a
    batch with no billed request) costs nothing, which is not the same as a
    cost the library could not work out.

    Returns:
        str | None: The amount as a decimal string; None when no call was
            served, or when one that was has no known cost.
    """
    served: list[Any] = [item for item in calls if item.served]
    if not served:
        return None
    return _sum(
        [
            Decimal(0) if item.usd_cost is None and not item.billed else item.usd_cost
            for item in served
        ]
    )


def _call_fields(item: Any) -> dict[str, Any]:
    """One provider call: what the cost event lists, and what it leaves out.

    The event's compact form drops the vendor, the library call that made
    the provider call, how long it took, how the route was chosen, the
    tokens read from a prompt cache, and whether the provider charged for
    the call. The line item has them. The event says a call's tokens are an
    estimate only when they are; here every call says which.

    A batch is named by the id its caller holds, and not at all when the
    route has not said which that is.
    """
    fields: dict[str, Any] = {
        "provider": item.provider,
        "operation": item.operation,
        "elapsed_ms": item.elapsed_ms,
        "route_method": item.route_method,
        "cached_input_tokens": item.cached_input_tokens,
        "billed": item.billed,
        **item.to_event_fields(),
        "estimated": item.estimated,
    }
    if fields.pop("batch_id", None) is not None:
        presented: Any = (_NOTES.get() or {}).get(_BATCH_ID_NOTE)
        if presented is not None:
            fields["batch_id"] = presented
    return fields


def record_fields(source: Any) -> dict[str, Any]:
    """The response fields that come from a request's record.

    The answering call is the last one the library marked as served, the one
    `served_by` names in the cost event. A turn the provider paused and the
    engine resumed has several served calls; the last one finished it.

    Several records are read as one: their calls in order, their amounts
    added.

    Args:
        source: Anything `reports_of` reads.

    Returns:
        dict[str, Any]: `request_id`, `provider`, `provider_reported_model`,
            `provider_response_id`, `usd_classifier`, `usd_wasted`, `calls`,
            and the record's own facts (`_request_fields`). Without a record
            every value but the id is null and `calls` is empty.
    """
    reports: list[AIRequestCostReport] = reports_of(source)
    calls: list[Any] = [item for report in reports for item in report.calls]
    served: Any = next((item for item in reversed(calls) if item.served), None)
    # A total that leaves out an unpriced call would read as complete.
    priced: bool = bool(reports) and not any(
        report.unpriced_calls for report in reports
    )
    return {
        "request_id": request_id_of(reports),
        "provider": served.provider if served is not None else None,
        "provider_reported_model": (
            getattr(served, "provider_reported_model", None)
            if served is not None
            else None
        ),
        "provider_response_id": (
            getattr(served, "provider_response_id", None)
            if served is not None
            else None
        ),
        "usd_classifier": (
            _sum([report.classifier_usd for report in reports]) if priced else None
        ),
        "usd_wasted": (
            _sum([report.wasted_usd for report in reports]) if priced else None
        ),
        "calls": [_call_fields(item) for item in calls],
        **_request_fields(reports),
    }


def _request_fields(reports: list[AIRequestCostReport]) -> dict[str, Any]:
    """The record's own facts: what it was, when, how long, and its counts.

    Several records are one answer: the first start, the time and the
    counts added, and the name of the last, which is the one that answered.
    """
    if not reports:
        return {
            "request_operation": None,
            "request_started_at_utc": None,
            "request_elapsed_ms": None,
            "billed_calls": None,
            "failed_calls": None,
            "unpriced_calls": None,
            "estimated_calls": None,
            "config_id": None,
            "config_version": None,
        }
    # Set by the library on every record, never by a caller: which
    # configuration built the client that answered.
    tags: Any = reports[-1].tags or {}
    return {
        "config_id": tags.get("config_id"),
        "config_version": tags.get("config_version"),
        "request_operation": reports[-1].operation,
        "request_started_at_utc": min(
            report.started_at_utc for report in reports
        ).isoformat(),
        "request_elapsed_ms": sum(report.elapsed_ms for report in reports),
        "billed_calls": sum(report.billed_calls for report in reports),
        "failed_calls": sum(report.failed_calls for report in reports),
        "unpriced_calls": sum(report.unpriced_calls for report in reports),
        "estimated_calls": sum(report.estimated_calls for report in reports),
    }


def media_outcome_fields(source: Any) -> dict[str, Any]:
    """The cost and record fields of an answer that carries no token usage.

    For embeddings, images, video, speech, transcription and a batch's
    results, which the service does not price. The amounts are the library's.

    Returns:
        dict[str, Any]: `record_fields`, plus `usd_cost`, what the answering
            call cost, and `usd_total`, everything the request spent. Both
            are "0" for an answer served from the response cache. Each is
            null when there is no record or an amount it counts is unknown.
    """
    reports: list[AIRequestCostReport] = reports_of(source)
    fields: dict[str, Any] = record_fields(reports)
    billed: list[AIRequestCostReport] = [
        report for report in reports if not report.cache_hit
    ]
    if reports and not billed:
        # Served from the response cache: no call, and nothing spent.
        return {**fields, "usd_cost": "0", "usd_total": "0"}
    calls: list[Any] = [item for report in billed for item in report.calls]
    served: bool = any(item.served for item in calls)
    cost: str | None = served_cost(calls)
    # A total is given only when it is whole: no call the library marked
    # unpriced, and an answering call whose own cost is known. The library
    # totals an unknown amount as zero, which would read as free.
    whole: bool = (
        any(report.calls for report in billed)
        and not any(report.unpriced_calls for report in billed)
        and not (served and cost is None)
    )
    return {
        **fields,
        "usd_cost": cost,
        "usd_total": _sum([report.total_usd for report in billed]) if whole else None,
    }


def billed_usage_of(source: Any) -> AITokenUsage | None:
    """The tokens the provider billed for an answer the caller did not get.

    Args:
        source: The failure, or the turn that turned out not to be an
            answer.

    Returns:
        AITokenUsage | None: None when the provider billed none, or reported
            none. A turn Claude declined keeps the tokens the provider
            counted in its `usage`, billed or not, so those of a refusal
            nobody bills are left out here.
    """
    if isinstance(source, BaseException):
        for error in _chain(source):
            usage: Any = getattr(error, "usage", None)
            if isinstance(usage, AITokenUsage):
                return usage
        return None
    reports: list[AIRequestCostReport] = reports_of(source)
    if reports and not any(report.billed_calls for report in reports):
        return None
    # Set by the engine when less than all of `usage` is billed: a turn that
    # was paused, billed, and then declined unbilled.
    billed: Any = getattr(source, "_billed_usage", None)
    if not isinstance(billed, AITokenUsage):
        billed = getattr(source, "usage", None)
    if not isinstance(billed, AITokenUsage) or billed == AITokenUsage():
        return None
    return billed


def _chain(error: BaseException) -> Iterator[BaseException]:
    """An error and the ones it was raised from, the outermost first."""
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _failed_reports(source: Any) -> list[AIRequestCostReport]:
    """Every record of the HTTP request so far, and the failure's own."""
    found: list[AIRequestCostReport] = list(
        (_NOTES.get() or {}).get(_REPORTS_NOTE) or []
    )
    own: list[AIRequestCostReport] = []
    if isinstance(source, BaseException):
        for error in _chain(source):
            own = reports_of(error)
            if own:
                break
    elif source is not None:
        own = reports_of(source)
    known: set[str] = {item.call_id for report in found for item in report.calls}
    found.extend(
        report
        for report in own
        if not any(item.call_id in known for item in report.calls)
    )
    return found


def failed_request_fields(source: Any = None) -> dict[str, Any]:
    """What a request that gave no answer cost, for its error body.

    Args:
        source: The failure, or a turn that turned out not to be an answer.

    Returns:
        dict[str, Any]: `usage`, `usd_total`, `billed_calls`,
            `failed_calls`, `unpriced_calls`, `estimated_calls` and `calls`;
            empty when no provider call was made. `usd_total` is "0" when the provider
            charged for none of the calls, and None when it charged for one
            the library could not price.
    """
    reports: list[AIRequestCostReport] = _failed_reports(source)
    calls: list[Any] = [item for report in reports for item in report.calls]
    if not calls:
        return {}
    unpriced: int = sum(report.unpriced_calls for report in reports)
    usage: AITokenUsage | None = billed_usage_of(source)
    return {
        "usage": usage.model_dump() if usage is not None else None,
        "usd_total": (
            None if unpriced else _sum([report.total_usd for report in reports])
        ),
        "billed_calls": sum(report.billed_calls for report in reports),
        "failed_calls": sum(report.failed_calls for report in reports),
        "unpriced_calls": unpriced,
        "estimated_calls": sum(report.estimated_calls for report in reports),
        "calls": [_call_fields(item) for item in calls],
    }


class CollectedRecords:
    """What `collected_records` yields: the records, once the block ends."""

    def __init__(self) -> None:
        self.reports: list[AIRequestCostReport] = []


@contextmanager
def collected_records() -> Iterator[CollectedRecords]:
    """Collect the record of every library request that closes inside.

    For a library call that returns no envelope to read the record from.
    The library opens and closes its own requests as it always did; this
    only keeps their reports. A failed request and a response cache hit are
    collected too, and so is a request that closes on a worker thread
    started inside the block.

    Yields:
        CollectedRecords: `collected.reports` is the library's list: it
            grows as each request closes, and is complete when the block
            ends, also when it ends by raising.
    """
    collected: CollectedRecords = CollectedRecords()
    with collect_request_cost_reports() as reports:
        collected.reports = reports
        yield collected
