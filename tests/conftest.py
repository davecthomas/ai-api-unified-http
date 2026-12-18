# tests/conftest.py

"""
Shared test configuration.

Two service-wide startup gates exist — cost capture and authentication — and
both refuse to run unconfigured. Rather than repeat that setup in every module,
it lives here, so a new test file gets a service that starts and a client that
can reach the v1 surface.

Every fixture is function-scoped: the env vars are monkeypatched, and a
module-scoped client would outlive the patches that made it valid.
"""

import logging
from pathlib import Path

import pytest
from ai_api_unified import AiCandidateCooldowns, reset_response_cache, set_cache_store
from ai_api_unified.ai_models_config import clear_models_config_cache
from fastapi.testclient import TestClient

from ai_api_unified_http import app as app_module
from ai_api_unified_http import (
    auth,
    config,
    cost,
    openai_compat,
    rate_limit,
    run_grants,
)
from ai_api_unified_http.app import create_app

TEST_API_KEY: str = "test-suite-key"

REPO_ROOT: Path = Path(__file__).resolve().parent.parent


async def _no_default_models() -> None:
    """Stand-in for the startup build of the default clients."""


@pytest.fixture(autouse=True)
def service_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Satisfy both startup gates, isolated per test.

    The cost topic is keyed on the test name because logging holds loggers in a
    process-wide registry, so a shared name would leak handlers between tests.
    """
    # Two separate things read .env, and both have to be kept away from the
    # developer's copy. The service's own loader honours HTTP_ENV_FILE, so it
    # is pointed at a path that does not exist. The library's EnvSettings reads
    # `.env` from the working directory directly, honouring nothing, so the
    # working directory moves to tmp_path. Without both, a test asserting an
    # unconfigured engine passes or fails depending on the developer's file —
    # which happened, and cost a wrong conclusion about a library upgrade.
    monkeypatch.setenv(config.ENV_FILE_ENV, str(tmp_path / "absent.env"))
    monkeypatch.chdir(tmp_path)

    monkeypatch.setenv(auth.API_KEYS_ENV, f"tests:{TEST_API_KEY}")
    monkeypatch.delenv(auth.AUTH_DISABLED_ENV, raising=False)
    # A developer's Redis would turn run grants on in every test. Tests that
    # want them put a fakeredis store on the app themselves.
    monkeypatch.delenv(run_grants.REDIS_URL_ENV, raising=False)
    # Likewise a developer's signing key would turn user tokens on.
    monkeypatch.delenv("HTTP_USER_TOKEN_SECRETS", raising=False)

    # Set explicitly rather than letting startup fill it in. apply_default_
    # models_config writes to os.environ, which outlives the test that
    # triggered it, so leaving it unset made results depend on test order.
    # The shipped file is the one under test: its middleware section is what
    # makes cost capture pass, and a test wanting different selections names
    # its own file or inline JSON.
    monkeypatch.setenv(
        cost.MODELS_CONFIG_ENV, str(REPO_ROOT / "config" / "models.json")
    )
    # A developer's own middleware YAML or environment overlay would shadow
    # the file, and the library honours both.
    monkeypatch.delenv(cost.MIDDLEWARE_CONFIG_PATH_ENV, raising=False)
    monkeypatch.delenv("AI_MODELS_ENV", raising=False)
    clear_models_config_cache()

    # Library 3.7.0 benches a fallback candidate process-wide after it fails
    # with a trigger reason, so a failure one test staged would reroute the
    # next test's request to the fallback with the primary never asked.
    AiCandidateCooldowns.reset()
    # The rate limiter's counter is process-wide, so every test's requests
    # share one per-minute budget; a fast suite exhausts it and later tests
    # get 429s that depend on test order.
    rate_limit.reset_counter()
    # Library 3.23.0: the response cache resolves its settings once per
    # process and keeps entries in a process-wide store.
    set_cache_store(None)
    reset_response_cache()
    # GET /openai/v1/models builds a client per listed engine to read its
    # models, which with a developer's exported keys could reach a provider.
    # No engine is listed unless a test names its own, and the list cached by
    # an earlier test is dropped.
    monkeypatch.setattr(openai_compat, "LISTED_MODEL_ENGINES", ())
    openai_compat.reset_model_list_cache()
    # Startup builds the default clients, and a build probes the provider when
    # a developer's keys are exported. Its own tests call it directly.
    monkeypatch.setattr(app_module, "verify_default_models", _no_default_models)

    topic: str = f"test.{request.node.name}"
    monkeypatch.setenv(cost.COST_TOPIC_ENV, topic)
    monkeypatch.setenv(cost.COST_LOG_PATH_ENV, str(tmp_path / "cost-events.jsonl"))
    yield
    logging.getLogger(topic).handlers.clear()


@pytest.fixture
def client() -> TestClient:
    """An authenticated client for the v1 surface.

    The key is attached to every request, so tests that care about a specific
    endpoint do not restate authentication. Tests exercising auth itself build
    their own client and pass headers deliberately.
    """
    return TestClient(create_app(), headers={"Authorization": f"Bearer {TEST_API_KEY}"})


@pytest.fixture
def anonymous_client() -> TestClient:
    """A client that presents no credentials."""
    return TestClient(create_app())


@pytest.fixture
def model_unreachable(monkeypatch: pytest.MonkeyPatch) -> type[Exception]:
    """Library 4.8.0's AiModelUnreachableError, or a stand-in on an older one.

    The stand-in has the real class's base and fields, and is installed where
    the service looks the class up.
    """
    import ai_api_unified
    from ai_api_unified.ai_provider_exceptions import AiProviderConfigurationError

    real: type[Exception] | None = getattr(
        ai_api_unified, "AiModelUnreachableError", None
    )
    if real is not None:
        return real

    class AiModelUnreachableError(AiProviderConfigurationError):
        def __init__(
            self, message: str, *, engine: str, model: str, detail: str
        ) -> None:
            super().__init__(message)
            self.engine: str = engine
            self.model: str = model
            self.detail: str = detail

    monkeypatch.setattr(
        ai_api_unified,
        "AiModelUnreachableError",
        AiModelUnreachableError,
        raising=False,
    )
    return AiModelUnreachableError
