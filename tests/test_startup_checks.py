# tests/test_startup_checks.py

"""
Startup refuses a router follow-up mode it cannot share, and a default model
that is retired or missing (router_guard.py, clients.verify_default_models).

conftest.py replaces `verify_default_models` in app.py with a no-op for the
rest of the suite; these tests call the real one.
"""

import asyncio
import json
import logging
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from ai_api_unified import AiProviderRequestError
from ai_api_unified.ai_provider_exceptions import AiProviderConfigurationValueError
from ai_api_unified.routing.router_config import load_router_config
from ai_api_unified.util.ai_model_checker import (
    AI_MODEL_CHECK_KEY,
    AiModelCheckStatus,
)
from fastapi.testclient import TestClient

from ai_api_unified_http import app as app_module
from ai_api_unified_http import clients, cost, router_guard
from ai_api_unified_http.app import create_app
from ai_api_unified_http.errors import ProviderNotConfiguredError
from ai_api_unified_http.profiles import InvalidProfileError
from ai_api_unified_http.router_guard import RouterConfigError, verify_router_config

RETIRED_MODEL: str = "gpt-5.1-codex-max"


@pytest.fixture(autouse=True)
def isolated_topic(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, request: pytest.FixtureRequest
) -> Iterator[None]:
    # Startup attaches the cost handler before these checks run, so each test
    # gets its own topic and log file, as in test_app_startup.py.
    topic: str = f"test.startup_checks.{request.node.name}"
    monkeypatch.setenv(cost.COST_TOPIC_ENV, topic)
    monkeypatch.setenv(cost.COST_LOG_PATH_ENV, str(tmp_path / "cost-events.jsonl"))
    yield
    logging.getLogger(topic).handlers.clear()


def _router(followup: str | None) -> str:
    router: dict[str, Any] = {
        "tiers": [
            {
                "name": "easy",
                "candidates": [{"engine": "claude", "model": "claude-haiku-5-5"}],
            }
        ]
    }
    if followup is not None:
        router["followup"] = followup
    return json.dumps(router)


class FakeSettings:
    """Stands in for the library's EnvSettings with fixed values."""

    values: ClassVar[dict[str, str]] = {}

    def get_setting(self, name: str, default: Any = None) -> Any:
        return self.values.get(name, default)


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    values: dict[str, str] = {}
    monkeypatch.setattr(FakeSettings, "values", values)
    monkeypatch.setattr(router_guard, "EnvSettings", FakeSettings)
    monkeypatch.setattr(clients, "EnvSettings", FakeSettings)
    return values


class TestRouterFollowup:
    def test_no_router_passes(self, settings: dict[str, str]) -> None:
        verify_router_config()

    @pytest.mark.parametrize("followup", [None, "reclassify"])
    def test_reclassify_passes(
        self, settings: dict[str, str], followup: str | None
    ) -> None:
        settings[router_guard.ROUTER_SETTING] = _router(followup)
        verify_router_config()

    def test_ratchet_is_refused_naming_the_fix(self, settings: dict[str, str]) -> None:
        settings[router_guard.ROUTER_SETTING] = _router("ratchet")
        with pytest.raises(RouterConfigError) as caught:
            verify_router_config()
        assert "ratchet" in str(caught.value)
        assert "Use 'reclassify'" in str(caught.value)

    def test_startup_refuses_ratchet(self, settings: dict[str, str]) -> None:
        settings[router_guard.ROUTER_SETTING] = _router("ratchet")
        with pytest.raises(RouterConfigError), TestClient(create_app()):
            pass

    def test_a_stored_profile_with_ratchet_is_refused_when_used(self) -> None:
        # A profile saved before the check existed is refused at use, before
        # a shared client is built for it.
        scope: Any = SimpleNamespace(
            config=SimpleNamespace(router=load_router_config(_router("ratchet")))
        )
        with pytest.raises(InvalidProfileError, match="ratchet"):
            clients._get_profile_routed_client(scope, fallback=True)


class Builds:
    """Records the default client builds and fails the ones told to."""

    def __init__(self) -> None:
        self.built: set[str] = set()
        self.errors: dict[str, BaseException] = {}
        self.delays: dict[str, float] = {}

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            clients,
            "get_completions_client",
            lambda engine, model=None, **_: self._build("completions"),
        )
        monkeypatch.setattr(
            clients, "get_images_client", lambda *_, **__: self._build("images")
        )
        monkeypatch.setattr(
            clients, "get_video_client", lambda *_, **__: self._build("videos")
        )

    def _build(self, capability: str) -> object:
        # The three builds run at once, so the recorder keeps a set.
        time.sleep(self.delays.get(capability, 0))
        if capability in self.errors:
            raise self.errors[capability]
        self.built.add(capability)
        return object()


@pytest.fixture
def builds(monkeypatch: pytest.MonkeyPatch, settings: dict[str, str]) -> Builds:
    recorder: Builds = Builds()
    recorder.install(monkeypatch)
    monkeypatch.setattr(clients.AIFactory, "last_model_check_report", list)
    return recorder


def _check(status: AiModelCheckStatus) -> Any:
    return SimpleNamespace(status=status)


def _verify() -> None:
    asyncio.run(clients.verify_default_models())


async def _verify_and_time(started: float) -> None:
    # Startup moves on at the time limit, before the slow build ends.
    await clients.verify_default_models()
    assert time.monotonic() - started < 0.25


class TestDefaultModels:
    def test_every_default_is_built(
        self, builds: Builds, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger=clients.__name__):
            _verify()
        assert builds.built == {"completions", "images", "videos"}
        assert "default videos client: built" in caplog.text

    def test_a_missing_key_logs_and_startup_goes_on(
        self, builds: Builds, caplog: pytest.LogCaptureFixture
    ) -> None:
        # A deployment that never makes images may hold no Google key.
        builds.errors["images"] = ProviderNotConfiguredError(
            "GOOGLE_GEMINI_API_KEY is not configured.",
            engine="google-gemini",
            missing_variable="GOOGLE_GEMINI_API_KEY",
        )
        _verify()
        assert builds.built == {"completions", "videos"}
        assert "default images client not built at startup" in caplog.text

    def test_the_librarys_missing_key_error_is_not_read_as_a_bad_model(
        self, builds: Builds
    ) -> None:
        # The library raises the same configuration error for a missing key
        # as for a retired model; only the catalog tells them apart.
        cause = AiProviderConfigurationValueError(
            "GOOGLE_GEMINI_API_KEY is not configured but API-key auth was selected."
        )
        error = ProviderNotConfiguredError(
            str(cause), engine="google-gemini", missing_variable=None
        )
        error.__cause__ = cause
        builds.errors["images"] = error
        _verify()
        assert builds.built == {"completions", "videos"}

    def test_a_retired_default_is_refused_before_it_is_built(
        self, builds: Builds, settings: dict[str, str]
    ) -> None:
        settings["IMAGE_MODEL_NAME"] = RETIRED_MODEL
        with pytest.raises(clients.DefaultModelError, match="is retired"):
            _verify()
        assert "images" not in builds.built

    def test_the_providers_404_for_the_default_is_refused(self, builds: Builds) -> None:
        builds.errors["videos"] = AiProviderRequestError(
            "model not found", status_code=404
        )
        with pytest.raises(clients.DefaultModelError, match="videos"):
            _verify()

    def test_a_default_the_model_check_finds_missing_is_refused(
        self, builds: Builds, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            clients.AIFactory,
            "last_model_check_report",
            lambda: [_check(AiModelCheckStatus.MISSING)],
        )
        builds.errors["completions"] = ValueError("model claude-nope is missing")
        with pytest.raises(clients.DefaultModelError, match="completions"):
            _verify()

    def test_a_missing_fallback_after_the_default_is_not_fatal(
        self, builds: Builds, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The library prunes a missing fallback; only the default, first in
        # the report, decides.
        monkeypatch.setattr(
            clients.AIFactory,
            "last_model_check_report",
            lambda: [
                _check(AiModelCheckStatus.AVAILABLE),
                _check(AiModelCheckStatus.MISSING),
            ],
        )
        builds.errors["completions"] = TimeoutError("probe timed out")
        _verify()
        assert builds.built == {"images", "videos"}

    def test_under_strict_a_missing_fallback_is_refused(
        self,
        builds: Builds,
        monkeypatch: pytest.MonkeyPatch,
        settings: dict[str, str],
    ) -> None:
        # "strict" fails the build on any missing model, so every `auto` call
        # would fail.
        settings[AI_MODEL_CHECK_KEY] = "strict"
        monkeypatch.setattr(
            clients.AIFactory,
            "last_model_check_report",
            lambda: [
                _check(AiModelCheckStatus.AVAILABLE),
                _check(AiModelCheckStatus.MISSING),
            ],
        )
        builds.errors["completions"] = ValueError("model_check.mode=strict: ...")
        with pytest.raises(clients.DefaultModelError, match="completions"):
            _verify()

    def test_under_strict_an_unreachable_fallback_only_warns(
        self,
        builds: Builds,
        monkeypatch: pytest.MonkeyPatch,
        settings: dict[str, str],
    ) -> None:
        # Unreachable is a missing key; keys only ever warn.
        settings[AI_MODEL_CHECK_KEY] = "strict"
        monkeypatch.setattr(
            clients.AIFactory,
            "last_model_check_report",
            lambda: [
                _check(AiModelCheckStatus.AVAILABLE),
                _check(AiModelCheckStatus.UNREACHABLE),
            ],
        )
        builds.errors["completions"] = ValueError("model_check.mode=strict: ...")
        _verify()
        assert builds.built == {"images", "videos"}

    def test_a_build_that_hangs_only_warns(
        self,
        builds: Builds,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setattr(clients, "DEFAULT_BUILD_SECONDS", 0.05)
        builds.delays["images"] = 0.3
        started: float = time.monotonic()
        with caplog.at_level(logging.WARNING, logger=clients.__name__):
            asyncio.run(_verify_and_time(started))
        assert "default images client not built at startup: no answer" in (caplog.text)
        assert {"completions", "videos"} <= builds.built

    def test_the_builds_run_at_once(self, builds: Builds) -> None:
        for capability in ("completions", "images", "videos"):
            builds.delays[capability] = 0.2
        started: float = time.monotonic()
        _verify()
        assert time.monotonic() - started < 0.5

    def test_startup_refuses_a_bad_default(
        self, builds: Builds, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            app_module, "verify_default_models", clients.verify_default_models
        )
        builds.errors["completions"] = AiProviderRequestError(
            "model not found", status_code=404
        )
        with pytest.raises(clients.DefaultModelError), TestClient(create_app()):
            pass
