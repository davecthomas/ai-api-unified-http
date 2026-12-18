# tests/test_settings.py

"""
Every HTTP_* setting is checked at startup (settings.py).

A malformed number used to be replaced by its default and an unknown flag
value read as false, so a typo turned a limit off and the deploy passed.
"""

import os
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ai_api_unified_http.app import create_app
from ai_api_unified_http.settings import (
    SETTING_NAMES,
    InvalidSettingsError,
    unknown_setting_names,
    verify_settings,
)

SOURCE: Path = Path(__file__).resolve().parents[1] / "src" / "ai_api_unified_http"


def test_every_setting_the_source_reads_is_registered() -> None:
    # A setting missing here is never checked, and its name would be warned
    # about as unknown.
    named: set[str] = set()
    for path in SOURCE.glob("*.py"):
        if path.name == "settings.py":
            continue
        named |= set(re.findall(r'"(HTTP_[A-Z0-9_]+)"', path.read_text()))
    assert named == set(SETTING_NAMES)


def test_production_values_pass() -> None:
    # The values the Makefile's deploy target sets.
    assert (
        verify_settings(
            {
                "HTTP_RATE_LIMIT": "60",
                "HTTP_CLIENT_IP_FROM_XFF": "1",
                "HTTP_ARTIFACT_DIR": "/artifacts",
                "HTTP_CORS_ORIGINS": "https://app.example.com",
                "HTTP_API_KEYS": "webapp:abc",
            }
        )
        == []
    )


def test_well_formed_values_of_every_kind_pass() -> None:
    verify_settings(
        {
            "HTTP_MAX_REQUEST_BYTES": "0",
            "HTTP_SECRET_CACHE_SECONDS": "0.5",
            "HTTP_AUTH_DISABLED": "FALSE",
            "HTTP_SECRET_BACKEND": "GCP",
            "HTTP_MCP_SERVERS": '{"docs": {"url": "https://mcp.example.com"}}',
            "HTTP_RATE_LIMIT": "  ",
        }
    )


@pytest.mark.parametrize(
    ("name", "value", "reason"),
    [
        ("HTTP_RATE_LIMIT", "6O", "must be a whole number"),
        ("HTTP_RATE_LIMIT", "-1", "must not be negative"),
        ("HTTP_SECRET_CACHE_SECONDS", "soon", "must be a number"),
        ("HTTP_AUTH_DISABLED", "on", "must be one of 1, true, yes, 0, false, no"),
        ("HTTP_CLIENT_IP_FROM_XFF", "y", "must be one of"),
        ("HTTP_SECRET_BACKEND", "vault", "must be one of gcp, file"),
        ("HTTP_FILE_SEARCH_STORES", "[1]", "must be a JSON object"),
        ("HTTP_MCP_SERVERS", "{", "is not valid JSON"),
    ],
)
def test_a_value_of_the_wrong_kind_is_refused(
    name: str, value: str, reason: str
) -> None:
    with pytest.raises(InvalidSettingsError) as caught:
        verify_settings({name: value})
    assert name in str(caught.value)
    assert reason in str(caught.value)


def test_every_problem_is_named_at_once() -> None:
    with pytest.raises(InvalidSettingsError) as caught:
        verify_settings({"HTTP_RATE_LIMIT": "x", "HTTP_AUTH_DISABLED": "maybe"})
    assert "HTTP_RATE_LIMIT='x'" in str(caught.value)
    assert "HTTP_AUTH_DISABLED='maybe'" in str(caught.value)


def test_a_secret_value_is_never_echoed() -> None:
    with pytest.raises(InvalidSettingsError) as caught:
        verify_settings({"HTTP_MCP_SERVERS": '{"docs": "token-abc123"'})
    assert "token-abc123" not in str(caught.value)
    assert "HTTP_MCP_SERVERS is not valid JSON" in str(caught.value)


def test_an_unknown_name_is_warned_about_with_the_closest(
    caplog: pytest.LogCaptureFixture,
) -> None:
    warnings: list[str] = verify_settings({"HTTP_RATE_LIMT": "60"})
    assert warnings == [
        (
            "HTTP_RATE_LIMT is not a setting this service reads; did you mean "
            "HTTP_RATE_LIMIT?"
        )
    ]
    assert "HTTP_RATE_LIMT" in caplog.text


def test_the_proxy_setting_is_not_ours_to_warn_about() -> None:
    assert unknown_setting_names({"HTTP_PROXY": "http://proxy:3128"}) == []


def test_startup_refuses_a_bad_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_RATE_LIMIT", "sixty")
    with pytest.raises(InvalidSettingsError), TestClient(create_app()):
        pass


def test_startup_reads_the_env_file_before_checking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The env file's values are applied first, so a typo there is caught too.
    env_file: Path = tmp_path / "bad.env"
    env_file.write_text("HTTP_MAX_REQUEST_BYTES=lots\n")
    monkeypatch.setenv("HTTP_ENV_FILE", str(env_file))
    monkeypatch.delenv("HTTP_MAX_REQUEST_BYTES", raising=False)
    try:
        with pytest.raises(InvalidSettingsError), TestClient(create_app()):
            pass
    finally:
        # Startup wrote the file's value into os.environ itself. delenv here
        # would record it and put it back at teardown.
        os.environ.pop("HTTP_MAX_REQUEST_BYTES", None)
