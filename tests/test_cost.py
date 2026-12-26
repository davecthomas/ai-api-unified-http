# tests/test_cost.py

"""
Cost capture is a hard requirement, so the tests cover the failure direction
as much as the happy one: a service that cannot record spend must refuse to
start rather than serve traffic that silently loses cost events.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any

import pytest
from ai_api_unified.middleware.request_cost import (
    OBSERVABILITY_EVENT_REQUEST_COST,
    AIRequestCostLineItem,
    request_cost_scope,
)

from ai_api_unified_http import cost


@pytest.fixture(autouse=True)
def isolated_topic(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Point each test at its own topic and sink.

    A unique topic per test matters: logging keeps loggers in a process-wide
    registry, so a shared name would leak handlers between tests. The key is
    the test name rather than id() of a fixture object, whose address CPython
    reuses after collection.
    """
    topic = f"test.cost.{request.node.name}"
    monkeypatch.setenv(cost.COST_TOPIC_ENV, topic)
    monkeypatch.setenv(cost.COST_LOG_PATH_ENV, str(tmp_path / "cost-events.jsonl"))
    yield
    logging.getLogger(topic).handlers.clear()


def _write_config(tmp_path: Path, *, observability: bool, emit_cost: bool) -> str:
    """Write a models.json holding only a middleware section; return its path."""
    entries: list[dict[str, object]] = []
    if observability:
        entries.append(
            {
                "name": "observability",
                "enabled": True,
                "settings": {"emit_cost": emit_cost},
            }
        )
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"middleware": entries}), encoding="utf-8")
    return str(path)


def _write_yaml_profile(tmp_path: Path, *, emit_cost: bool) -> str:
    """Write the pre-3.11 middleware YAML and return its path."""
    body = (
        "middleware:\n"
        "  - name: observability\n"
        "    enabled: true\n"
        "    settings:\n"
        f"      emit_cost: {str(emit_cost).lower()}\n"
    )
    path = tmp_path / "middleware.yaml"
    path.write_text(body, encoding="utf-8")
    return str(path)


class TestVerifyCostCapture:
    """Both halves must hold: the library must emit, and something must listen.

    Checking only the listener passes while nothing is recorded, because the
    library's emit_cost defaults to false and it then publishes to no one.
    """

    def test_fails_when_observability_middleware_is_off(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv(
            cost.MODELS_CONFIG_ENV,
            _write_config(tmp_path, observability=False, emit_cost=False),
        )
        cost.attach_cost_handler()
        with pytest.raises(cost.CostEventNotCapturedError) as caught:
            cost.verify_cost_capture()
        assert "observability" in str(caught.value)

    def test_fails_when_emit_cost_is_off(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # The library default. A handler is attached and listening, and still
        # nothing is ever recorded.
        monkeypatch.setenv(
            cost.MODELS_CONFIG_ENV,
            _write_config(tmp_path, observability=True, emit_cost=False),
        )
        cost.attach_cost_handler()
        with pytest.raises(cost.CostEventNotCapturedError) as caught:
            cost.verify_cost_capture()
        assert "emit_cost" in str(caught.value)

    def test_a_middleware_yaml_still_wins_over_the_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # The library deprecated AI_MIDDLEWARE_CONFIG_PATH in 3.11.0 but keeps
        # honouring it over the file's middleware section. A deployment that
        # still names a YAML must be checked against the YAML, since that is
        # what the library is reading, or the check would pass on the shipped
        # file while the YAML emits nothing.
        yaml_path = _write_yaml_profile(tmp_path, emit_cost=False)
        monkeypatch.setenv(cost.MIDDLEWARE_CONFIG_PATH_ENV, yaml_path)
        cost.attach_cost_handler()
        with pytest.raises(cost.CostEventNotCapturedError) as caught:
            cost.verify_cost_capture()
        assert "emit_cost" in str(caught.value)
        assert yaml_path in str(caught.value)

    def test_fails_when_nothing_is_listening(self) -> None:
        # Profile is fine (conftest points at the shipped one); no handler.
        with pytest.raises(cost.CostEventNotCapturedError) as caught:
            cost.verify_cost_capture()
        assert cost.COST_LOG_PATH_ENV in str(caught.value)

    def test_passes_when_the_library_emits_and_a_handler_listens(self) -> None:
        cost.attach_cost_handler()
        cost.verify_cost_capture()

    def test_shipped_profile_enables_cost_emission(self) -> None:
        # Guards the config file itself: if config/models.json ever loses
        # emit_cost from its middleware section, this fails rather than the
        # service silently under-recording.
        settings = cost._resolved_observability_settings()
        assert settings is not None
        assert settings.emit_cost is True


class TestModelsConfigDefault:
    def test_default_is_applied_when_unset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(cost.MODELS_CONFIG_ENV, raising=False)
        monkeypatch.chdir(Path(__file__).resolve().parent.parent)
        cost.apply_default_models_config()
        assert cost.DEFAULT_MODELS_CONFIG_PATH in os.environ[cost.MODELS_CONFIG_ENV]

    def test_an_operator_supplied_file_is_not_overridden(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        chosen = _write_config(tmp_path, observability=True, emit_cost=True)
        monkeypatch.setenv(cost.MODELS_CONFIG_ENV, chosen)
        cost.apply_default_models_config()
        assert os.environ[cost.MODELS_CONFIG_ENV] == chosen

    def test_a_blank_value_turns_the_file_off_and_is_kept(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Blank is the library's way of running without a file. Filling it
        # in would override a deliberate choice.
        monkeypatch.setenv(cost.MODELS_CONFIG_ENV, "")
        monkeypatch.chdir(Path(__file__).resolve().parent.parent)
        cost.apply_default_models_config()
        assert os.environ[cost.MODELS_CONFIG_ENV] == ""


def test_events_land_as_json_lines(tmp_path: Path) -> None:
    cost.attach_cost_handler()
    logging.getLogger(cost.cost_topic()).info(
        "ai_api_call_cost", extra={"engine": "claude", "cost_usd": 0.0012}
    )

    written = (tmp_path / "cost-events.jsonl").read_text(encoding="utf-8").strip()
    event = json.loads(written)
    assert event["event"] == "ai_api_call_cost"
    assert event["engine"] == "claude"
    assert event["cost_usd"] == 0.0012


def test_the_librarys_own_event_shape_is_flattened(tmp_path: Path) -> None:
    # The library logs "%s %s" with (event_name, payload), so the structured
    # fields live in args rather than on the record.
    cost.attach_cost_handler()
    logging.getLogger(cost.cost_topic()).info(
        "%s %s",
        "ai_api_call_cost",
        {"model": "claude-haiku-4-5", "usd_cost": "0.000035", "input_tokens": 15},
    )

    event = json.loads((tmp_path / "cost-events.jsonl").read_text(encoding="utf-8"))
    assert event["event"] == "ai_api_call_cost"
    assert event["model"] == "claude-haiku-4-5"
    assert event["usd_cost"] == "0.000035"
    assert event["input_tokens"] == 15


def test_logging_internals_are_not_written_to_the_sink(tmp_path: Path) -> None:
    # Filtering against LogRecord's class __dict__ catches only methods, which
    # let pathname, lineno, thread and the rest into every event.
    cost.attach_cost_handler()
    logging.getLogger(cost.cost_topic()).info(
        "%s %s", "ai_api_call_cost", {"model": "m"}
    )

    event = json.loads((tmp_path / "cost-events.jsonl").read_text(encoding="utf-8"))
    for noise in ("pathname", "lineno", "thread", "processName", "msg", "args"):
        assert noise not in event


def test_library_fields_pass_through_without_being_named(tmp_path: Path) -> None:
    # The handler forwards every non-standard record attribute rather than
    # listing known fields, so a new library field survives with no change here.
    cost.attach_cost_handler()
    logging.getLogger(cost.cost_topic()).info(
        "ai_api_call_cost", extra={"a_field_added_later": "carried"}
    )

    event = json.loads((tmp_path / "cost-events.jsonl").read_text(encoding="utf-8"))
    assert event["a_field_added_later"] == "carried"


def test_each_call_says_which_model_answered(tmp_path: Path) -> None:
    """Library 4.26.0 records the model the provider named and the provider's
    id for the answer on each call. The library's own request record goes
    through its own emit to the sink, so both keys reach the cost file as the
    library set them: null where the provider reported none, and never a
    copy of the model asked for."""
    sink: Path = tmp_path / "answered.jsonl"
    handler: cost.JsonLinesCostHandler = cost.JsonLinesCostHandler(sink)
    # The library emits on its default topic under the shipped config.
    topic: logging.Logger = logging.getLogger(cost.DEFAULT_COST_TOPIC)
    level: int = topic.level
    topic.setLevel(logging.INFO)
    topic.addHandler(handler)
    try:
        with request_cost_scope("send_prompt") as scope:
            scope.record(
                AIRequestCostLineItem(
                    call_id="call-failed",
                    provider="openai",
                    provider_engine="openai",
                    model="gpt-6-luna",
                    operation="send_prompt",
                    outcome="error",
                    error_type="TimeoutError",
                )
            )
            scope.record(
                AIRequestCostLineItem(
                    call_id="call-bedrock",
                    provider="bedrock",
                    provider_engine="bedrock",
                    model="us.anthropic.claude-sonnet-5-6",
                    operation="send_prompt",
                    provider_response_id="aws-request-1",
                )
            )
            scope.record(
                AIRequestCostLineItem(
                    call_id="call-claude",
                    provider="anthropic",
                    provider_engine="claude",
                    model="claude-sonnet-5-6",
                    operation="send_prompt",
                    provider_reported_model="claude-sonnet-5-6-20261101",
                    provider_response_id="msg_01",
                    served=True,
                )
            )
    finally:
        topic.removeHandler(handler)
        topic.setLevel(level)

    rows: list[dict[str, Any]] = [
        json.loads(line) for line in sink.read_text(encoding="utf-8").splitlines()
    ]
    (event,) = [row for row in rows if row["event"] == OBSERVABILITY_EVENT_REQUEST_COST]
    assert event["request_id"] == scope.request_id
    answered: dict[str, tuple[Any, Any, Any]] = {
        call["call_id"]: (
            call["model"],
            call["provider_reported_model"],
            call["provider_response_id"],
        )
        for call in event["calls"]
    }
    assert answered == {
        "call-failed": ("gpt-6-luna", None, None),
        "call-bedrock": ("us.anthropic.claude-sonnet-5-6", None, "aws-request-1"),
        "call-claude": (
            "claude-sonnet-5-6",
            "claude-sonnet-5-6-20261101",
            "msg_01",
        ),
    }


def test_attach_is_idempotent() -> None:
    first = cost.attach_cost_handler()
    second = cost.attach_cost_handler()

    assert first is second
    assert len(logging.getLogger(cost.cost_topic()).handlers) == 1


def test_repeat_attachment_does_not_double_events(tmp_path: Path) -> None:
    cost.attach_cost_handler()
    cost.attach_cost_handler()
    logging.getLogger(cost.cost_topic()).info("ai_api_call_cost")

    lines = (tmp_path / "cost-events.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1


def test_topic_records_at_info_regardless_of_root_level(tmp_path: Path) -> None:
    # A deployment running the root logger at WARNING must not thereby drop
    # every cost event.
    logging.getLogger().setLevel(logging.WARNING)
    cost.attach_cost_handler()
    logging.getLogger(cost.cost_topic()).info("ai_api_call_cost")

    assert (tmp_path / "cost-events.jsonl").read_text(encoding="utf-8").strip()


def test_sink_directory_is_created(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    nested = tmp_path / "does" / "not" / "exist" / "cost.jsonl"
    monkeypatch.setenv(cost.COST_LOG_PATH_ENV, str(nested))
    cost.attach_cost_handler()
    logging.getLogger(cost.cost_topic()).info("ai_api_call_cost")

    assert nested.exists()


def test_a_failing_sink_does_not_raise_into_the_caller(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Losing an event is bad; taking down the request that produced it is
    # worse. The handler must swallow its own write failures.
    cost.attach_cost_handler()
    handler = logging.getLogger(cost.cost_topic()).handlers[0]
    monkeypatch.setattr(handler, "path", tmp_path)  # a directory, not a file
    logging.raiseExceptions = False
    try:
        logging.getLogger(cost.cost_topic()).info("ai_api_call_cost")
    finally:
        logging.raiseExceptions = True


class TestStandardOutputSink:
    """`HTTP_COST_LOG_PATH=-` writes each event to standard output (3.1.0).

    The image sets it: on Cloud Run each line lands in Cloud Logging with its
    fields, and no file grows in the container's in-memory filesystem.
    """

    def test_an_event_is_one_json_line_on_stdout(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setenv(cost.COST_LOG_PATH_ENV, cost.STDOUT_COST_SINK)
        cost.attach_cost_handler()
        logging.getLogger(cost.cost_topic()).info(
            "%s %s", "ai_api_call_cost", {"model": "m", "usd_cost": "0.0123"}
        )
        out: str = capfd.readouterr().out
        lines: list[str] = [line for line in out.splitlines() if line.startswith("{")]
        assert len(lines) == 1
        event = json.loads(lines[0])
        assert event["event"] == "ai_api_call_cost"
        assert event["usd_cost"] == "0.0123"
        assert not (tmp_path / "cost-events.jsonl").exists()

    def test_the_topic_still_propagates_for_opentelemetry(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        # OpenTelemetry's log exporter is a handler on the root logger.
        monkeypatch.setenv(cost.COST_LOG_PATH_ENV, cost.STDOUT_COST_SINK)
        cost.attach_cost_handler()
        with caplog.at_level(logging.INFO):
            logging.getLogger(cost.cost_topic()).info(
                "%s %s", "ai_api_call_cost", {"usd_cost": "0.0123"}
            )
        assert logging.getLogger(cost.cost_topic()).propagate is True
        assert "ai_api_call_cost" in caplog.text

    def test_an_event_is_one_write_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[bytes] = []

        class _Stdout:
            def fileno(self) -> int:
                return 1

            def flush(self) -> None:
                pass

        def _write(fd: int, data: memoryview) -> int:
            calls.append(bytes(data))
            return len(data)

        monkeypatch.setattr(cost.sys, "stdout", _Stdout())
        monkeypatch.setattr(cost.os, "write", _write)
        big: str = json.dumps({"calls": ["x" * 100] * 60}) + "\n"
        cost._write_stdout(big)
        assert calls == [big.encode("utf-8")]

    def test_startup_passes_with_stdout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(cost.COST_LOG_PATH_ENV, cost.STDOUT_COST_SINK)
        cost.attach_cost_handler()
        cost.verify_cost_capture()


class TestUnwritableSink:
    """A cost file the process cannot write stops startup (3.1.0).

    The handler was attached, so the listener check passed, while every
    event's amounts were lost to a permission error.
    """

    def test_startup_refuses_a_file_it_cannot_append_to(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        locked: Path = tmp_path / "locked"
        locked.mkdir()
        monkeypatch.setenv(cost.COST_LOG_PATH_ENV, str(locked / "cost-events.jsonl"))
        cost.attach_cost_handler()
        locked.chmod(0o555)
        try:
            if os.access(locked, os.W_OK):
                pytest.skip("running as a user that can write any directory")
            with pytest.raises(cost.CostEventNotCapturedError) as caught:
                cost.verify_cost_capture()
        finally:
            locked.chmod(0o755)
        message: str = str(caught.value)
        assert "cannot be written" in message
        assert cost.COST_LOG_PATH_ENV in message
        assert repr(cost.STDOUT_COST_SINK) in message
