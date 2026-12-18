# tests/test_artifacts_memory_warning.py

"""On Cloud Run, startup warns when generated files would live in memory (3.1.0).

Cloud Run holds the container's filesystem in memory, and only a bucket's
lifecycle rule deletes expired artifacts. The image sets an artifact
directory that works with no setup, so a deploy with no bucket mounted there
keeps every generated file in memory.
"""

import logging
from pathlib import Path

import pytest

from ai_api_unified_http import artifacts


def test_no_warning_off_cloud_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(artifacts.CLOUD_RUN_SERVICE_ENV, raising=False)
    monkeypatch.setenv(artifacts.ARTIFACT_DIR_ENV, str(tmp_path))
    assert artifacts.warn_on_artifacts_in_memory() is False


def test_a_plain_directory_on_cloud_run_warns(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv(artifacts.CLOUD_RUN_SERVICE_ENV, "ai-api-unified-http")
    monkeypatch.setenv(artifacts.ARTIFACT_DIR_ENV, str(tmp_path))
    with caplog.at_level(logging.WARNING, logger=artifacts.__name__):
        assert artifacts.warn_on_artifacts_in_memory() is True
    assert "never deleted" in caplog.text


def test_a_mounted_volume_on_cloud_run_does_not_warn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(artifacts.CLOUD_RUN_SERVICE_ENV, "ai-api-unified-http")
    monkeypatch.setenv(artifacts.ARTIFACT_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(artifacts.os.path, "ismount", lambda _: True)
    assert artifacts.warn_on_artifacts_in_memory() is False
