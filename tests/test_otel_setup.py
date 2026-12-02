# tests/test_otel_setup.py

"""
OpenTelemetry export: off without an endpoint, each signal switchable, and
library events exported as structured log records and spans.

The OTLP exporters are replaced with in-memory ones, and the global provider
setters are faked, so no test sends anything or changes process globals.
"""

import io
import logging
from collections.abc import Iterator
from typing import Any

import pytest
from ai_api_unified.middleware.structured_logging import log_event
from opentelemetry import trace
from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter
from opentelemetry.sdk.metrics.export import ConsoleMetricExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from ai_api_unified_http import config, cost, otel_setup

_OTEL_VARIABLES: tuple[str, ...] = (
    "OTEL_SDK_DISABLED",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT",
    "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT",
    "OTEL_TRACES_EXPORTER",
    "OTEL_METRICS_EXPORTER",
    "OTEL_LOGS_EXPORTER",
    "OTEL_SERVICE_NAME",
    "OTEL_RESOURCE_ATTRIBUTES",
)


@pytest.fixture(autouse=True)
def _clean_otel_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in _OTEL_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    yield
    otel_setup.shutdown_opentelemetry()


@pytest.fixture
def exporters(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """In-memory exporters in place of OTLP, and the providers installed."""
    spans = InMemorySpanExporter()
    logs = InMemoryLogRecordExporter()
    installed: dict[str, Any] = {}
    monkeypatch.setattr(
        "opentelemetry.exporter.otlp.proto.http.trace_exporter.OTLPSpanExporter",
        lambda: spans,
    )
    monkeypatch.setattr(
        "opentelemetry.exporter.otlp.proto.http._log_exporter.OTLPLogExporter",
        lambda: logs,
    )
    monkeypatch.setattr(
        "opentelemetry.exporter.otlp.proto.http.metric_exporter.OTLPMetricExporter",
        lambda: ConsoleMetricExporter(out=io.StringIO()),
    )
    monkeypatch.setattr(
        "opentelemetry.trace.set_tracer_provider",
        lambda provider: installed.__setitem__("traces", provider),
    )
    monkeypatch.setattr(
        "opentelemetry.metrics.set_meter_provider",
        lambda provider: installed.__setitem__("metrics", provider),
    )
    monkeypatch.setattr(
        "opentelemetry._logs.set_logger_provider",
        lambda provider: installed.__setitem__("logs", provider),
    )
    return {"spans": spans, "logs": logs, "installed": installed}


class TestRequestedExport:
    def test_off_without_an_endpoint(self) -> None:
        assert otel_setup.requested_export() == otel_setup.OtelExport()
        assert otel_setup.configure_opentelemetry().enabled is False

    def test_the_shared_endpoint_turns_every_signal_on(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")
        assert otel_setup.requested_export() == otel_setup.OtelExport(
            traces=True, metrics=True, logs=True
        )

    def test_a_signal_can_be_turned_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")
        monkeypatch.setenv("OTEL_LOGS_EXPORTER", "none")
        assert otel_setup.requested_export() == otel_setup.OtelExport(
            traces=True, metrics=True, logs=False
        )

    def test_a_per_signal_endpoint_turns_on_that_signal_only(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://collector:4318/v1/traces"
        )
        assert otel_setup.requested_export() == otel_setup.OtelExport(traces=True)

    def test_sdk_disabled_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")
        monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
        assert otel_setup.requested_export().enabled is False


class TestConfigure:
    def test_installs_providers_and_a_root_log_handler(
        self, monkeypatch: pytest.MonkeyPatch, exporters: dict[str, Any]
    ) -> None:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")
        export = otel_setup.configure_opentelemetry(logging.INFO)
        assert export == otel_setup.OtelExport(traces=True, metrics=True, logs=True)
        assert set(exporters["installed"]) == {"traces", "metrics", "logs"}
        resource = exporters["installed"]["traces"].resource
        assert resource.attributes["service.name"] == "ai-api-unified-http"
        assert resource.attributes["service.version"]
        names = [getattr(h, "name", None) for h in logging.getLogger().handlers]
        assert otel_setup.__name__ in names

        # A second call installs nothing more.
        otel_setup.configure_opentelemetry(logging.INFO)
        names = [getattr(h, "name", None) for h in logging.getLogger().handlers]
        assert names.count(otel_setup.__name__) == 1

        otel_setup.shutdown_opentelemetry()
        names = [getattr(h, "name", None) for h in logging.getLogger().handlers]
        assert otel_setup.__name__ not in names

    def test_the_environment_names_the_service(
        self, monkeypatch: pytest.MonkeyPatch, exporters: dict[str, Any]
    ) -> None:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")
        monkeypatch.setenv("OTEL_SERVICE_NAME", "gateway-prod")
        otel_setup.configure_opentelemetry()
        resource = exporters["installed"]["traces"].resource
        assert resource.attributes["service.name"] == "gateway-prod"

    def test_a_library_event_exports_as_a_structured_record(
        self, monkeypatch: pytest.MonkeyPatch, exporters: dict[str, Any]
    ) -> None:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", "http://c:4318/v1/logs")
        otel_setup.configure_opentelemetry(logging.INFO)
        library_logger = logging.getLogger("ai_api_unified.test_otel_setup")
        library_logger.setLevel(logging.INFO)
        log_event(
            library_logger,
            logging.INFO,
            "ai_api_call_output",
            {"model_name": "gpt-6.1-sol", "caller_id": "user-42"},
            bool_structured=True,
        )
        exporters["installed"]["logs"].force_flush()
        records = [
            item.log_record
            for item in exporters["logs"].get_finished_logs()
            if item.log_record.event_name == "ai_api_call_output"
        ]
        assert len(records) == 1
        record = records[0]
        assert record.body == "ai_api_call_output"
        assert record.attributes["ai_api_unified.model_name"] == "gpt-6.1-sol"
        # Identifiers stay out unless the library's allowlist names them.
        assert "ai_api_unified.caller_id" not in record.attributes

    def test_spans_reach_the_exporter(
        self, monkeypatch: pytest.MonkeyPatch, exporters: dict[str, Any]
    ) -> None:
        monkeypatch.setenv(
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://c:4318/v1/traces"
        )
        otel_setup.configure_opentelemetry()
        provider = exporters["installed"]["traces"]
        with provider.get_tracer("test").start_as_current_span("chat gpt-6.1-sol"):
            assert trace.get_current_span().is_recording()
        provider.force_flush()
        assert [span.name for span in exporters["spans"].get_finished_spans()] == [
            "chat gpt-6.1-sol"
        ]


class TestStartupWarnings:
    class _Settings:
        def __init__(self, opentelemetry: bool, structured_fields: bool) -> None:
            self.opentelemetry = opentelemetry
            self.structured_fields = structured_fields

    def test_nothing_is_said_when_export_is_off(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=otel_setup.__name__):
            otel_setup.warn_on_unstructured_library_logs(otel_setup.OtelExport(), None)
        assert caplog.records == []

    def test_unstructured_library_logs_warn(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=otel_setup.__name__):
            otel_setup.warn_on_unstructured_library_logs(
                otel_setup.OtelExport(traces=True, logs=True),
                self._Settings(opentelemetry=True, structured_fields=False),
            )
        assert len(caplog.records) == 1
        assert "structured_fields" in caplog.records[0].getMessage()

    def test_library_spans_off_warns(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING, logger=otel_setup.__name__):
            otel_setup.warn_on_unstructured_library_logs(
                otel_setup.OtelExport(traces=True),
                self._Settings(opentelemetry=False, structured_fields=True),
            )
        assert "'opentelemetry'" in caplog.records[0].getMessage()

    def test_observability_off_warns(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING, logger=otel_setup.__name__):
            otel_setup.warn_on_unstructured_library_logs(
                otel_setup.OtelExport(metrics=True), None
            )
        assert "observability middleware is off" in caplog.records[0].getMessage()


def test_the_cost_sink_leaves_out_the_structured_copies() -> None:
    record = logging.LogRecord(
        "ai_api_unified.observability.cost",
        logging.INFO,
        __file__,
        1,
        "%s%.0s",
        ("ai_api_call_cost", {"model_name": "gpt-6.1-sol", "total_usd": "0.01"}),
        None,
    )
    record.__dict__["ai_api_unified.model_name"] = "gpt-6.1-sol"
    record.__dict__["otel.event.name"] = "ai_api_call_cost"
    fields = cost._structured_fields(record)
    assert fields == {
        "event": "ai_api_call_cost",
        "model_name": "gpt-6.1-sol",
        "total_usd": "0.01",
    }


def test_the_env_file_result_is_logged_after_setup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "service.env"
    path.write_text("A_TEST_PROVIDER_KEY=x\n", encoding="utf-8")
    monkeypatch.setenv(config.ENV_FILE_ENV, str(path))
    monkeypatch.delenv("A_TEST_PROVIDER_KEY", raising=False)
    with caplog.at_level(logging.INFO, logger=config.__name__):
        applied = config.load_env_file()
        assert caplog.records == []
        config.log_env_file_result(applied)
    assert caplog.records[0].getMessage() == f"loaded 1 variables from {path}"
