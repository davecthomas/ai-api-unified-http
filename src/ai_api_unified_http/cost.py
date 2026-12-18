# src/ai_api_unified_http/cost.py

"""
Cost-event capture.

The library emits one structured record per call on the logger named by its
`emit_cost_topic` setting, carrying the cost attribution for that call. The
service neither computes nor duplicates that accounting; its only obligation
is that those records reach somewhere durable, because a dropped cost event is
spend with no record of who incurred it.

Capture is therefore a logging-handler concern rather than a code path through
request handling: nothing is threaded through the routes, and adding an
endpoint cannot forget to account for its own cost.

Startup attaches the handler and then verifies the topic has one. A
deployment that cannot record spend refuses to start rather than serving
traffic that quietly loses cost events (docs/requirements.md, hard
requirement 3).
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Final

from ai_api_unified.middleware import MiddlewareConfig
from ai_api_unified.middleware.structured_logging import (
    OTEL_EVENT_NAME_FIELD,
    STRUCTURED_FIELD_PREFIX,
)

# The library's default cost topic, used when its middleware profile does not
# override `emit_cost_topic`.
DEFAULT_COST_TOPIC: Final[str] = "ai_api_unified.observability.cost"

# Escape hatch for a deployment whose topic the service cannot resolve. The
# resolved library setting wins when both are present, because it is the one
# the library actually publishes on.
COST_TOPIC_ENV: Final[str] = "HTTP_COST_TOPIC"

# The configuration file this service ships: model selections and the
# middleware profile, in the library's models.json format. The library reads
# it from AI_MODELS_CONFIG; the service defaults that variable to this file so
# a stock deployment starts with cost emission already on. A deployment that
# still names a middleware YAML through the library's deprecated
# AI_MIDDLEWARE_CONFIG_PATH keeps it: a set path wins over the file's
# middleware section.
MODELS_CONFIG_ENV: Final[str] = "AI_MODELS_CONFIG"
DEFAULT_MODELS_CONFIG_PATH: Final[str] = "config/models.json"
MIDDLEWARE_CONFIG_PATH_ENV: Final[str] = "AI_MIDDLEWARE_CONFIG_PATH"

# Bootstrap sink. Expected to become a metrics pipeline, which is a handler
# swap rather than a change to how capture works.
DEFAULT_COST_LOG_PATH: Final[str] = "cost-events.jsonl"
COST_LOG_PATH_ENV: Final[str] = "HTTP_COST_LOG_PATH"
# The sink value that writes each event to standard output instead of a file.
# A container sets it: Cloud Run keeps stdout in Cloud Logging, and a file in
# its in-memory filesystem would grow with every call until the instance ends.
STDOUT_COST_SINK: Final[str] = "-"

_HANDLER_MARKER: Final[str] = "ai_api_unified_http_cost_sink"

logger: Final[logging.Logger] = logging.getLogger(__name__)


class CostEventNotCapturedError(RuntimeError):
    """Raised at startup when cost events would not be recorded.

    Covers both halves of the failure: nothing listening on the topic, and the
    library not emitting on it in the first place.
    """


def apply_default_models_config() -> None:
    """Point the library at this service's models.json when unset.

    Called before anything reads the library's configuration. A deployment
    that names its own file keeps it, and one that sets the variable blank
    keeps that too, because blank is the library's way of turning the file
    off. The default exists so a stock install starts with the shipped
    selections and cost emission already on.
    """
    if MODELS_CONFIG_ENV in os.environ:
        return
    default: Path = Path(DEFAULT_MODELS_CONFIG_PATH)
    if not default.exists():
        logger.warning(
            "%s is unset and %s is missing; the library will run with no "
            "model selections and its built-in middleware defaults, which do "
            "not emit cost events",
            MODELS_CONFIG_ENV,
            default,
        )
        return
    os.environ[MODELS_CONFIG_ENV] = str(default)
    logger.info("models config -> %s", default)


def _profile_location() -> str:
    """Name the file whose middleware section the library is reading."""
    yaml_path: str = os.environ.get(MIDDLEWARE_CONFIG_PATH_ENV, "")
    if yaml_path:
        return yaml_path
    return (
        f"the 'middleware' list in "
        f"{os.environ.get(MODELS_CONFIG_ENV) or DEFAULT_MODELS_CONFIG_PATH}"
    )


def _resolved_observability_settings() -> Any | None:
    """Return the library's resolved observability settings, or None when off."""
    return MiddlewareConfig().get_observability_settings()


# Attribute names the logging module puts on every record. Taken from an
# instance, because LogRecord.__dict__ on the class holds methods rather than
# the per-record attributes, and filtering against it lets `pathname`,
# `lineno`, `thread`, and the rest through into the sink.
_LOG_RECORD_ATTRIBUTES: Final[frozenset[str]] = frozenset(
    logging.LogRecord("", 0, "", 0, "", None, None).__dict__.keys()
) | {"message", "asctime", "taskName"}


def _structured_fields(record: logging.LogRecord) -> dict[str, Any]:
    """Extract the library's cost fields from a log record.

    The library logs the event as `"%s %s"` with args `(event_name, payload)`,
    so the structured data lives in the args tuple rather than on the record.
    Both shapes are read: the args payload, and any `extra=` attributes, so a
    change on either side still lands in the sink.

    Args:
        record: The cost event record.

    Returns:
        dict[str, Any]: Event name plus every structured field found.
    """
    fields: dict[str, Any] = {}

    args: Any = record.args
    if isinstance(args, (tuple, list)):
        for item in args:
            if isinstance(item, dict):
                fields.update(item)
            elif isinstance(item, str) and "event" not in fields:
                fields["event"] = item
    elif isinstance(args, dict):
        fields.update(args)

    # Anything attached via extra=, which is where a future library version
    # might put fields instead. The library's structured_fields copies
    # (`ai_api_unified.*` and `otel.event.name`, library 3.35.0) repeat values
    # already in the payload, for OpenTelemetry, and are left out.
    for key, value in record.__dict__.items():
        if (
            key not in _LOG_RECORD_ATTRIBUTES
            and key not in fields
            and not key.startswith(STRUCTURED_FIELD_PREFIX)
            and key != OTEL_EVENT_NAME_FIELD
        ):
            fields[key] = value

    if "event" not in fields:
        fields["event"] = record.getMessage()
    return fields


class JsonLinesCostHandler(logging.Handler):
    """Write each cost event as one JSON object per line.

    To a file, so it is appendable, greppable, and loadable by the metrics
    pipeline expected to replace it; or to standard output, where a log
    service such as Cloud Logging stores each line with its fields.
    """

    def __init__(self, path: Path | None) -> None:
        """Open the sink.

        Args:
            path: Destination file, whose parent directories are created, or
                None for standard output.
        """
        super().__init__()
        self.path: Path | None = path
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        # Marks this handler as ours so repeat attachment stays idempotent.
        self.name = _HANDLER_MARKER

    def emit(self, record: logging.LogRecord) -> None:
        """Append one cost event as a JSON object.

        A failing sink must not take down the request that produced the event,
        so write errors route through the logging error path.
        """
        try:
            payload: dict[str, Any] = {
                "timestamp": record.created,
                "level": record.levelname,
                "logger": record.name,
            }
            payload.update(_structured_fields(record))
            line: str = json.dumps(payload, default=str) + "\n"
            if self.path is None:
                _write_stdout(line)
            else:
                with self.path.open("a", encoding="utf-8") as sink:
                    sink.write(line)
        except Exception:  # noqa: BLE001 - logging must never raise into callers
            self.handleError(record)


def _write_stdout(line: str) -> None:
    """Write one event to standard output in a single system call.

    Several workers share one stdout pipe, and a pipe keeps a write whole
    only when it is one call of at most 4 KiB. A buffered `sys.stdout.write`
    may split a line across calls, so the line is encoded and handed to the
    file descriptor at once. Where stdout has no descriptor, as under a test's
    capture, it is written the ordinary way.
    """
    data: bytes = line.encode("utf-8")
    try:
        fd: int = sys.stdout.fileno()
    except (AttributeError, OSError, ValueError):
        sys.stdout.write(line)
        sys.stdout.flush()
        return
    # Text already buffered goes out first, so lines stay in order.
    sys.stdout.flush()
    view: memoryview = memoryview(data)
    while view:
        written: int = os.write(fd, view)
        view = view[written:]


def cost_topic() -> str:
    """Return the logger name the library emits cost events on.

    Resolved from the library's own middleware profile first, so the service
    listens where the library actually publishes. An explicit `HTTP_COST_TOPIC`
    is the fallback for a deployment whose profile the service cannot read.
    """
    settings = _resolved_observability_settings()
    if settings is not None and settings.emit_cost_topic:
        return str(settings.emit_cost_topic)
    return os.environ.get(COST_TOPIC_ENV, DEFAULT_COST_TOPIC)


def attach_cost_handler() -> logging.Handler | None:
    """Attach the JSON Lines sink to the cost topic.

    Idempotent: a second call with a sink already attached returns the existing
    handler rather than doubling every event.

    Returns:
        logging.Handler | None: The attached handler, or the existing one.
    """
    topic_logger: logging.Logger = logging.getLogger(cost_topic())
    for existing in topic_logger.handlers:
        if getattr(existing, "name", None) == _HANDLER_MARKER:
            return existing

    raw: str = os.environ.get(COST_LOG_PATH_ENV, DEFAULT_COST_LOG_PATH).strip()
    path: Path | None = None if raw == STDOUT_COST_SINK else Path(raw)
    handler: JsonLinesCostHandler = JsonLinesCostHandler(path)
    topic_logger.addHandler(handler)
    # Cost events are records the service must not drop, so the topic opts out
    # of whatever level the root logger is set to.
    topic_logger.setLevel(logging.INFO)
    # The topic keeps propagating, even to standard output, where the root
    # handler prints each event again as text: OpenTelemetry's log exporter
    # listens on the root logger, and cost events must reach it too.
    logger.info(
        "cost events -> %s (topic %s)",
        "standard output" if path is None else path,
        cost_topic(),
    )
    return handler


def verify_cost_capture() -> None:
    """Fail when cost events would not be recorded.

    Two independent things must hold, and checking only one of them is how
    this service shipped a startup gate that passed while recording nothing:

    1. The library must be emitting cost events. `emit_cost` defaults to
       **false**, so a deployment with no middleware profile publishes nothing
       and a handler waits on a silent topic.
    2. Something must be listening on the topic it publishes to.

    Raises:
        CostEventNotCapturedError: When either half fails.
    """
    settings = _resolved_observability_settings()
    if settings is None:
        raise CostEventNotCapturedError(
            f"The library's observability middleware is disabled, so no cost "
            f"events are emitted at all. Point {MODELS_CONFIG_ENV} at a "
            f"models.json whose 'middleware' list has an enabled "
            f"'observability' entry; this service ships one at "
            f"{DEFAULT_MODELS_CONFIG_PATH}. (A YAML profile named by "
            f"{MIDDLEWARE_CONFIG_PATH_ENV} wins over the file.)"
        )
    if not settings.emit_cost:
        raise CostEventNotCapturedError(
            f"The library's observability middleware is enabled but "
            f"emit_cost is false, which is its default, so no cost events are "
            f"produced. Set 'emit_cost: true' under the observability entry in "
            f"{_profile_location()}."
        )

    topic: str = cost_topic()
    topic_logger: logging.Logger = logging.getLogger(topic)
    if not topic_logger.handlers:
        raise CostEventNotCapturedError(
            f"No handler is attached to the cost topic {topic!r}, so every cost "
            f"event this service produces would be dropped. Set "
            f"{COST_LOG_PATH_ENV} to a writable path."
        )
    _verify_sink_writable(topic_logger)


def _verify_sink_writable(topic_logger: logging.Logger) -> None:
    """Fail when this service's cost file cannot be appended to.

    A handler that cannot write still counts as listening, so the check
    above passed while every event's amounts were lost: the image ran as a
    user that could not write its working directory, where the default file
    lives. Opening the file for append, as each event does, catches that.

    Raises:
        CostEventNotCapturedError: When the file cannot be opened for append.
    """
    for handler in topic_logger.handlers:
        path: Path | None = getattr(handler, "path", None)
        if getattr(handler, "name", None) != _HANDLER_MARKER or path is None:
            continue
        try:
            with path.open("a", encoding="utf-8"):
                pass
        except OSError as error:
            raise CostEventNotCapturedError(
                f"The cost log {str(path)!r} cannot be written ({error}), so "
                f"every cost event's amounts would be lost. Set "
                f"{COST_LOG_PATH_ENV} to a file this process can write, or to "
                f"{STDOUT_COST_SINK!r} to write each event to standard output."
            ) from error
