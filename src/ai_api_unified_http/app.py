# src/ai_api_unified_http/app.py

"""
FastAPI application factory.

Run locally with:
    make serve
    # or: poetry run uvicorn ai_api_unified_http.app:create_app --factory --reload
"""

import logging
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from ai_api_unified.__version__ import __version__ as library_version
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .__version__ import __version__ as service_version
from .artifacts import warn_on_artifacts_in_memory
from .auth import ApiKeyAuthMiddleware, verify_auth_configured
from .builtin_tools import log_builtin_tools_config
from .caller_context import CallerContextMiddleware
from .clients import verify_default_models
from .config import load_env_file, log_env_file_result
from .cors import cors_origins
from .cost import (
    _resolved_observability_settings,
    apply_default_models_config,
    attach_cost_handler,
    cost_topic,
    verify_cost_capture,
)
from .cost_rollup import CostRollupStore, CostRollupWriter, cost_rollup_store
from .errors import (
    EXCEPTION_HANDLERS,
    ErrorEnvelopeMiddleware,
    handle_request_validation,
)
from .fallback import verify_fallback_config
from .logging_setup import configure_logging
from .openai_compat import (
    OpenAIErrorShapeMiddleware,
    OpenAIRequestError,
    handle_openai_request_error,
)
from .openai_compat import router as openai_router
from .openai_responses import router as openai_responses_router
from .otel_setup import (
    OtelExport,
    configure_opentelemetry,
    shutdown_opentelemetry,
    warn_on_unstructured_library_logs,
)
from .rate_limit import RateLimitMiddleware, rate_limit, window_seconds
from .request_limits import (
    RequestSizeLimitMiddleware,
    max_media_request_bytes,
    max_request_bytes,
)
from .request_record import REQUEST_ID_HEADER, RequestIdMiddleware
from .router_guard import verify_router_config
from .routes_admin import router as admin_router
from .routes_classify import router as classify_router
from .routes_costs import router as costs_router
from .routes_profiles import router as profiles_router
from .routes_route import router as route_router
from .routes_run_grants import router as run_grants_router
from .routes_speech_to_speech import router as speech_to_speech_router
from .routes_user_tokens import router as user_tokens_router
from .routes_v1 import router as v1_router
from .run_grants import (
    REDIS_URL_ENV,
    RunGrantStore,
    RunGrantStoreUnavailableError,
    run_grant_store,
)
from .schemas import HealthResponse, ReadinessResponse
from .secret_store import SECRET_BACKEND_ENV, secret_resolver
from .settings import verify_settings
from .user_tokens import USER_TOKEN_SECRETS_ENV, verify_user_token_config

API_VERSION: str = "v1"


async def _readiness(request: Request) -> JSONResponse:
    """Answer 200 when this instance can serve, else 503.

    Use it as a startup probe. It is not a liveness probe: a Redis outage
    reaches every instance alike, and restarting them does not fix it.
    No provider is called, since a probe that spends money and rate limit on
    every check would cost more than the outage it detects.
    """
    checks: dict[str, str] = {
        "startup": "ok" if getattr(request.app.state, "started", False) else "failed"
    }
    store: RunGrantStore | None = run_grant_store(request.app)
    if store is None:
        checks["redis"] = "not_configured"
    else:
        try:
            await store.ping()
            checks["redis"] = "ok"
        except RunGrantStoreUnavailableError:
            checks["redis"] = "failed"
    ready: bool = "failed" not in checks.values()
    body = ReadinessResponse(status="ready" if ready else "not_ready", checks=checks)
    return JSONResponse(status_code=200 if ready else 503, content=body.model_dump())


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Verify the service can account for and gate its own spend before serving.

    Both checks guard the same thing from opposite sides: cost capture records
    what was spent, and authentication governs who can spend it. A deployment
    missing either one is one this service refuses to run.

    Startup order matters for the first: the handler is attached, then
    verified. That verification also catches a deployment that retuned the
    library's `emit_cost_topic` without telling the service, where capture
    would attach to a topic nothing publishes to.
    """
    # The env file first: everything below reads configuration, and the
    # library resolves its settings from os.environ, which nothing else
    # populates from the file.
    env_applied: int = load_env_file()

    # Logging next, so every decision below is visible in the log rather than
    # discarded by an unconfigured root logger. OpenTelemetry export, when an
    # OTLP endpoint is set, adds its log handler before the first line.
    level: int = configure_logging()
    otel_export: OtelExport = configure_opentelemetry(level)
    logging.getLogger(__name__).info(
        "starting ai-api-unified-http %s (library %s, log level %s)",
        service_version,
        library_version,
        logging.getLevelName(level),
    )
    log_env_file_result(env_applied)

    # Every HTTP_* setting, the env file's included, before anything reads
    # one: a malformed number or flag used to be replaced by its default in
    # silence, so a typo turned a limit off.
    verify_settings()

    # The configuration file has to be resolved first: its middleware section
    # decides both whether the library emits cost events and which topic it
    # publishes them on.
    apply_default_models_config()
    warn_on_unstructured_library_logs(otel_export, _resolved_observability_settings())
    attach_cost_handler()
    verify_cost_capture()
    verify_auth_configured()

    # Refuses a chain naming an engine or a reason that does not exist.
    verify_fallback_config()

    # Refuses a router whose follow-up mode keeps state on the shared client.
    verify_router_config()

    # Builds the default completions, image and video clients, so a missing
    # or retired default model stops the deploy instead of failing the first
    # request. On worker threads: the builds can probe the provider.
    await verify_default_models()

    # Refuses a misspelled built-in tool kind, which would leave it off.
    log_builtin_tools_config()

    # Refuses a user token signing key too short to sign with.
    if verify_user_token_config():
        logging.getLogger(__name__).info("user tokens: on")
        logging.getLogger(__name__).info("batches: on")
    else:
        logging.getLogger(__name__).info(
            "user tokens: off (set %s to enable)", USER_TOKEN_SECRETS_ENV
        )
        # Batch ids are stamped with the same secret (batch_ids.py), so the
        # batch routes answer 503 until it is set.
        logging.getLogger(__name__).info(
            "batches: off (set %s to enable)", USER_TOKEN_SECRETS_ENV
        )

    warn_on_artifacts_in_memory()

    limit: int = rate_limit()
    if limit:
        logging.getLogger(__name__).info(
            "rate limit: %s requests per %ss per key, %s",
            limit,
            window_seconds(),
            (
                "shared through Redis"
                if os.environ.get(REDIS_URL_ENV, "").strip()
                else "per worker"
            ),
        )
    else:
        logging.getLogger(__name__).warning(
            "rate limiting is DISABLED; a caller can spend without bound"
        )

    body_limit: int = max_request_bytes()
    if body_limit:
        logging.getLogger(__name__).info(
            "max request body: %s bytes, %s on routes that take media",
            body_limit,
            max_media_request_bytes(),
        )
    else:
        logging.getLogger(__name__).warning(
            "request size limiting is DISABLED; one call can carry any payload"
        )

    # A Redis that is down at startup does not stop the service: only run
    # grants need it, and those answer 503 until it is reachable.
    store: RunGrantStore | None = run_grant_store(app)
    if store is None:
        logging.getLogger(__name__).info(
            "run grants: off (set %s to enable)", REDIS_URL_ENV
        )
    else:
        try:
            await store.ping()
            logging.getLogger(__name__).info("run grants: on, Redis reachable")
        except RunGrantStoreUnavailableError as error:
            logging.getLogger(__name__).error(
                "run grants: on, but Redis is unreachable (%s); grant requests "
                "answer 503 until it is",
                error,
            )

    # Model profiles read each caller's provider keys from a secret backend.
    # A backend that is named but incompletely configured stops the service
    # here: started anyway, it would refuse every profile call at request
    # time. With none named, profiles that name a key cannot be used and
    # nothing else changes.
    if secret_resolver(app) is None:
        logging.getLogger(__name__).info(
            "model profile keys: off (set %s to enable)", SECRET_BACKEND_ENV
        )
    else:
        logging.getLogger(__name__).info(
            "model profile keys: on, read from the %s secret backend",
            os.environ.get(SECRET_BACKEND_ENV, "").strip().lower(),
        )

    # Cost rollups share Redis with run grants. Without it, the summary route
    # answers 503 and requests are unaffected.
    rollup_store: CostRollupStore | None = cost_rollup_store(app)
    writer: CostRollupWriter | None = None
    topic_logger: logging.Logger = logging.getLogger(cost_topic())
    if rollup_store is None:
        logging.getLogger(__name__).info(
            "cost rollups: off (set %s to enable)", REDIS_URL_ENV
        )
    else:
        writer = CostRollupWriter(rollup_store)
        writer.start(topic_logger)
        logging.getLogger(__name__).info("cost rollups: on")
    # Read by /readyz: every check above has passed.
    app.state.started = True
    yield
    app.state.started = False
    if writer is not None:
        await writer.stop(topic_logger)
    shutdown_opentelemetry()


def _document_validation_error_code(app: FastAPI) -> None:
    """Add the `error` field to the 422 body FastAPI documents.

    FastAPI documents every 422 as its own HTTPValidationError, a `detail`
    list. handle_request_validation adds `error` to that body, so the schema
    gains it too, and the generated clients type it.
    """
    generate: Callable[[], dict[str, Any]] = app.openapi

    def openapi() -> dict[str, Any]:
        if app.openapi_schema is not None:
            return app.openapi_schema
        schema: dict[str, Any] = generate()
        validation: dict[str, Any] | None = (
            schema.get("components", {}).get("schemas", {}).get("HTTPValidationError")
        )
        if validation is not None:
            validation.setdefault("properties", {})["error"] = {
                "type": "string",
                "title": "Error",
                "description": "Machine-readable error code: invalid_request.",
            }
            required: list[str] = validation.setdefault("required", [])
            if "error" not in required:
                required.append("error")
        return schema

    app.openapi = openapi  # type: ignore[method-assign]


def create_app() -> FastAPI:
    """Build the FastAPI app with the v1 router and health endpoint."""
    app = FastAPI(
        title="ai-api-unified-http",
        version=service_version,
        description=(
            "HTTP interface to the ai-api-unified Python library. "
            "Breaking API changes bump the URI version (/v1 -> /v2); the "
            "service itself follows semantic versioning independently."
        ),
        lifespan=lifespan,
    )
    for exception_type, handler in EXCEPTION_HANDLERS:
        app.add_exception_handler(exception_type, handler)
    # Its body keeps FastAPI's list under `detail`, so it is not an
    # ErrorResponse and stays out of EXCEPTION_HANDLERS, which error_for reads.
    app.add_exception_handler(RequestValidationError, handle_request_validation)
    _document_validation_error_code(app)
    app.add_exception_handler(OpenAIRequestError, handle_openai_request_error)
    # Starlette runs the last-added middleware outermost, so CORS is added
    # after auth in order to wrap it. A 401 raised by auth has to carry CORS
    # headers, or a browser caller sees an opaque network error instead of the
    # 401 body telling it the key was missing.
    # Nesting, outermost first: CORS, error envelope, size guard, auth,
    # rate limit, caller context, routes.
    # add_middleware prepends, so these are registered inside-out. The envelope
    # sits inside CORS so its responses still carry CORS headers, and outside
    # auth so a bug there is enveloped too. The limiter sits inside auth
    # because it counts against the key's label, which auth resolves.
    # Caller context is innermost of the five, so the identifiers it sets are
    # in place for the route and reset once the response is done. It needs the
    # API key label that auth resolves, so it cannot run before auth.
    # The size guard sits outside auth, since refusing an oversized body should
    # not require reading a key, and outside the limiter, so a body the service
    # will not read never consumes anyone's request budget.
    app.add_middleware(CallerContextMiddleware)
    app.add_middleware(RateLimitMiddleware)
    app.add_middleware(ApiKeyAuthMiddleware)
    app.add_middleware(RequestSizeLimitMiddleware)
    app.add_middleware(ErrorEnvelopeMiddleware)
    # Outside every layer that can answer with an error, inside CORS, so a
    # 401 or an enveloped 500 on /openai/v1 still reaches an OpenAI SDK in
    # OpenAI's error shape.
    app.add_middleware(OpenAIErrorShapeMiddleware)
    # Outside everything that can answer, so every response carries the
    # request's id, and inside CORS, which is what lets a page read it.
    app.add_middleware(RequestIdMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins(),
        # Every method a route serves. PUT and DELETE are the model profile,
        # run grant revocation and admin cache routes; a page is no more
        # trusted with them than curl is, since each still needs its key.
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        # Any request header: a browser holding a user token sends the
        # service's own headers (X-Session-Id and the rest), and OpenAI's
        # JavaScript SDK adds x-stainless-* headers that change by release.
        # Headers are not a boundary here: origins are limited above, every
        # request still needs a key or token, and a user token ignores or
        # refuses the headers that would change attribution or profile.
        # Credentials (cookies) stay off.
        allow_headers=["*"],
        # Without this a page cannot read what its own call cost or how much
        # of its rate limit is left.
        expose_headers=[
            REQUEST_ID_HEADER,
            "X-AI-Cost-USD",
            "X-RateLimit-Limit",
            "X-RateLimit-Remaining",
            "Retry-After",
        ],
    )
    app.include_router(v1_router)
    app.include_router(speech_to_speech_router)
    app.include_router(route_router)
    app.include_router(classify_router)
    app.include_router(openai_router)
    app.include_router(openai_responses_router)
    app.include_router(run_grants_router)
    app.include_router(user_tokens_router)
    app.include_router(profiles_router)
    app.include_router(admin_router)
    app.include_router(costs_router)

    def _health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            service_version=service_version,
            api_version=API_VERSION,
            library_version=library_version,
        )

    # Served at two paths for one reason: Google Cloud Run's frontend answers
    # /healthz itself and never forwards it to the container, so a deployment
    # there needs a path it does not reserve. Both return the same body.
    app.get("/healthz", response_model=HealthResponse, summary="Liveness and versions")(
        _health
    )
    app.get("/health", response_model=HealthResponse, summary="Liveness and versions")(
        _health
    )
    app.get(
        "/readyz",
        response_model=ReadinessResponse,
        responses={503: {"model": ReadinessResponse}},
        summary="Readiness: startup finished and Redis reachable",
    )(_readiness)

    return app
