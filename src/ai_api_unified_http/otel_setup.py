# src/ai_api_unified_http/otel_setup.py

"""
OpenTelemetry export for traces, metrics, and logs.

The ai_api_unified library records a span and metrics for each provider call
through the OpenTelemetry API (its `opentelemetry` observability setting), and
can put its event fields on log records as `ai_api_unified.*` attributes (its
`structured_fields` setting). The API records nothing until an application
installs the SDK and exporters. This module does that for the service.

Export is off unless an OTLP endpoint is set, using the standard variables:

- `OTEL_EXPORTER_OTLP_ENDPOINT`, or a per-signal
  `OTEL_EXPORTER_OTLP_{TRACES,METRICS,LOGS}_ENDPOINT`, turns export on.
  Headers, protocol details, and timeouts come from the matching
  `OTEL_EXPORTER_OTLP_*` variables, which the exporters read themselves.
- `OTEL_{TRACES,METRICS,LOGS}_EXPORTER=none` turns one signal off.
- `OTEL_SDK_DISABLED=true` turns all of it off.
- `OTEL_SERVICE_NAME` and `OTEL_RESOURCE_ATTRIBUTES` set the resource. The
  service name defaults to `ai-api-unified-http`, and `service.version` is
  always the service's version.

Exported logs are every record at or above `LOG_LEVEL` on the root logger.
The cost topic and the library's own lines are among them, so a deployment
exporting logs should turn on the library's `structured_fields`. Without it a
library event's message is its whole payload rendered as text, and startup
warns.

Each gunicorn worker runs the app's lifespan and so installs its own
providers after the fork, which the SDK's background export threads need.
"""

import logging
import os
from dataclasses import dataclass
from typing import Any, Final

from ai_api_unified.__version__ import __version__ as library_version

from .__version__ import __version__ as service_version

DEFAULT_SERVICE_NAME: Final[str] = "ai-api-unified-http"
SDK_DISABLED_ENV: Final[str] = "OTEL_SDK_DISABLED"
ENDPOINT_ENV: Final[str] = "OTEL_EXPORTER_OTLP_ENDPOINT"
SIGNALS: Final[tuple[str, ...]] = ("traces", "metrics", "logs")

_HANDLER_NAME: Final[str] = __name__

logger: Final[logging.Logger] = logging.getLogger(__name__)


@dataclass(frozen=True)
class OtelExport:
    """Which signals this process exports. All False when export is off."""

    traces: bool = False
    metrics: bool = False
    logs: bool = False

    @property
    def enabled(self) -> bool:
        return self.traces or self.metrics or self.logs


# The providers this process installed, so shutdown flushes the same ones.
_installed: dict[str, Any] = {}


def _signal_endpoint_set(signal: str) -> bool:
    """Whether the shared endpoint or this signal's own endpoint is set."""
    return bool(
        os.environ.get(ENDPOINT_ENV, "").strip()
        or os.environ.get(f"OTEL_EXPORTER_OTLP_{signal.upper()}_ENDPOINT", "").strip()
    )


def requested_export() -> OtelExport:
    """Which signals the environment asks this process to export."""
    if os.environ.get(SDK_DISABLED_ENV, "").strip().lower() == "true":
        return OtelExport()
    wanted: dict[str, bool] = {}
    for signal in SIGNALS:
        exporter: str = (
            os.environ.get(f"OTEL_{signal.upper()}_EXPORTER", "").strip().lower()
        )
        wanted[signal] = exporter != "none" and _signal_endpoint_set(signal)
    return OtelExport(**wanted)


def _resource() -> Any:
    from opentelemetry.sdk.resources import SERVICE_NAME, SERVICE_VERSION, Resource

    # Resource.create reads OTEL_SERVICE_NAME and OTEL_RESOURCE_ATTRIBUTES.
    # Attributes passed here would override them, so the default name is
    # passed only when the environment names no service.
    detected: Any = Resource.create({})
    attributes: dict[str, str] = {
        SERVICE_VERSION: service_version,
        "ai_api_unified.version": library_version,
    }
    if str(detected.attributes.get(SERVICE_NAME, "")).startswith("unknown_service"):
        attributes[SERVICE_NAME] = DEFAULT_SERVICE_NAME
    return Resource.create(attributes)


def configure_opentelemetry(level: int = logging.INFO) -> OtelExport:
    """Install the SDK providers and OTLP exporters the environment asks for.

    Idempotent within a process: a second call installs nothing more.

    Args:
        level: The level of log records to export, the service's `LOG_LEVEL`.

    Returns:
        OtelExport: The signals now exported.
    """
    export: OtelExport = requested_export()
    if not export.enabled or _installed:
        return export

    from opentelemetry import metrics, trace

    resource: Any = _resource()

    if export.traces:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        tracer_provider: Any = TracerProvider(resource=resource)
        tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        trace.set_tracer_provider(tracer_provider)
        _installed["traces"] = tracer_provider

    if export.metrics:
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
            OTLPMetricExporter,
        )
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

        meter_provider: Any = MeterProvider(
            resource=resource,
            metric_readers=[PeriodicExportingMetricReader(OTLPMetricExporter())],
        )
        metrics.set_meter_provider(meter_provider)
        _installed["metrics"] = meter_provider

    if export.logs:
        from opentelemetry._logs import set_logger_provider
        from opentelemetry.exporter.otlp.proto.http._log_exporter import (
            OTLPLogExporter,
        )
        from opentelemetry.instrumentation.logging.handler import LoggingHandler
        from opentelemetry.sdk._logs import LoggerProvider
        from opentelemetry.sdk._logs.export import BatchLogRecordProcessor

        logger_provider: Any = LoggerProvider(resource=resource)
        logger_provider.add_log_record_processor(
            BatchLogRecordProcessor(OTLPLogExporter())
        )
        set_logger_provider(logger_provider)
        handler: logging.Handler = LoggingHandler(
            level=level, logger_provider=logger_provider
        )
        handler.name = _HANDLER_NAME
        logging.getLogger().addHandler(handler)
        _installed["logs"] = logger_provider

    logger.info(
        "OpenTelemetry export on: traces=%s metrics=%s logs=%s",
        export.traces,
        export.metrics,
        export.logs,
    )
    return export


def warn_on_unstructured_library_logs(
    export: OtelExport, observability_settings: Any | None
) -> None:
    """Say when exported logs or spans will miss what the library offers.

    Args:
        export: The signals this process exports.
        observability_settings: The library's resolved observability settings,
            or None when its observability middleware is off.
    """
    if not export.enabled:
        return
    if observability_settings is None:
        logger.warning(
            "OpenTelemetry export is on but the library's observability "
            "middleware is off, so provider calls record no spans or metrics"
        )
        return
    if (export.traces or export.metrics) and not getattr(
        observability_settings, "opentelemetry", False
    ):
        logger.warning(
            "OpenTelemetry export is on but the library's 'opentelemetry' "
            "observability setting is off, so provider calls record no spans "
            "or metrics"
        )
    if export.logs and not getattr(observability_settings, "structured_fields", False):
        logger.warning(
            "OpenTelemetry log export is on but the library's "
            "'structured_fields' setting is off, so each library event is "
            "exported with its whole payload as the message"
        )


def shutdown_opentelemetry() -> None:
    """Flush and stop the providers this process installed."""
    handler: logging.Handler
    root: logging.Logger = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "name", None) == _HANDLER_NAME:
            root.removeHandler(handler)
    for provider in list(_installed.values()):
        try:
            provider.shutdown()
        except Exception:  # noqa: BLE001 - shutdown must not fail the exit
            logger.warning("an OpenTelemetry provider failed to shut down")
    _installed.clear()
