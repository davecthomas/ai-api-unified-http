# src/ai_api_unified_http/routes_route.py

"""
POST /v1/route: pick a tier for a request without answering it.

A caller that runs the tier's candidates itself (the meta-harness runs each
as a coding run) sends its router document and the request text, and gets
back the tier, how it was chosen, and the tier's candidates as configured.
Nothing is answered and no candidate is built.

The classifier runs on the keys of the profile the call names, its fallbacks
too, so a user's key never leaves the service and the user's account pays.
With no profile it runs on the service's own keys.
"""

import logging
from typing import Any, Final

from ai_api_unified import AIFactory, AiRouteClassifier, AIRouterConfig
from fastapi import APIRouter, HTTPException, Request
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .profiles import ProfileScope
from .request_record import collected_records, record_fields
from .request_tags import apply_request_tags
from .routes_v1 import _profile_scope
from .schemas import ErrorResponse, RouteRequest, RouteResponse

ROUTE_PATH: Final[str] = "/v1/route"

router: APIRouter = APIRouter(prefix="/v1", tags=["routing"])

logger: Final[logging.Logger] = logging.getLogger(__name__)


def _router_config(document: dict[str, Any]) -> AIRouterConfig:
    """The validated router document, or a 400 naming what is wrong.

    The classifier and its fallbacks are built on this service's keys or a
    profile's, so the document may not point them at another host: a
    caller's base_url would receive those keys.
    """
    try:
        config: AIRouterConfig = AIRouterConfig.model_validate(document)
    except (ValidationError, ValueError) as error:
        raise HTTPException(
            status_code=400, detail=f"The router document is invalid: {error}"
        ) from error
    classifier: Any = config.classifier
    if classifier is not None and (
        classifier.base_url
        or any(fallback.base_url for fallback in classifier.fallbacks)
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "The router document may not set base_url on the classifier "
                "or its fallbacks: they run on this service's keys or the "
                "profile's. Configure a custom endpoint in a model profile."
            ),
        )
    return config


# The provider_options keys that name a provider sandbox: Claude's and
# code_execution's `container`, OpenAI's `container_id`, and a hosted shell's
# `environment`.
_SANDBOX_OPTIONS: Final[frozenset[str]] = frozenset(
    {"container", "container_id", "environment"}
)


def _names_sandbox(value: Any) -> bool:
    """Whether a provider_options value names a sandbox at any depth.

    Library 4.15.0 reads only `route`, `route_floor` and `route_ceiling` here
    and sends nothing else to the classifier's provider. The check is for a
    later library that reads more: a sandbox named at any depth would then
    reach the provider under the shared key.
    """
    if isinstance(value, dict):
        return any(
            key in _SANDBOX_OPTIONS or _names_sandbox(inner)
            for key, inner in value.items()
        )
    if isinstance(value, list):
        return any(_names_sandbox(inner) for inner in value)
    return False


def _build(config: AIRouterConfig, scope: ProfileScope | None) -> AiRouteClassifier:
    """The classify-only router, on the profile's keys when there is one."""
    if scope is None:
        return AIFactory.get_route_classifier(router=config)
    return AIFactory.get_route_classifier(
        router=config,
        config=scope.config,
        api_keys=scope.api_keys,
        credential_id=scope.credential_id,
    )


@router.post(
    "/route",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        424: {"model": ErrorResponse},
    },
    summary="Pick a tier for a request without answering it",
)
async def route(http_request: Request, request: RouteRequest) -> RouteResponse:
    """Classify a request against a router document and return the tier.

    The candidates come back as the document names them and are never built,
    so they may name engines this service does not have. A classifier that
    cannot be built or reached is not an error: the request goes to
    default_tier, and `method` says so.
    """
    apply_request_tags(request.tags, request.purpose)
    if _names_sandbox(request.provider_options):
        # The library would open that provider sandbox for the call, and the
        # provider key is shared: another caller's id would reach its files.
        raise HTTPException(
            status_code=400,
            detail=(
                "provider_options cannot name a provider sandbox (container, "
                "container_id or environment)."
            ),
        )
    config: AIRouterConfig = _router_config(request.router)
    scope: ProfileScope | None = await _profile_scope(http_request, None)
    try:
        # The configured-model check can call the provider while building.
        classifier: AiRouteClassifier = await run_in_threadpool(_build, config, scope)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    try:
        with collected_records() as collected:
            decision: Any = await classifier.aclassify_route(
                request.prompt, provider_options=request.provider_options
            )
    except ValueError as error:
        # A route, floor, or ceiling naming no tier.
        raise HTTPException(status_code=400, detail=str(error)) from error
    return RouteResponse(
        tier=decision.tier,
        method=decision.method,
        confidence=decision.confidence,
        classifier=decision.classifier,
        candidates=[
            (
                f"{candidate.engine}:{candidate.model}"
                if candidate.model
                else candidate.engine
            )
            for candidate in decision.candidates
        ],
        thinking=(
            str(getattr(decision.thinking, "value", decision.thinking))
            if decision.thinking is not None
            else None
        ),
        usd_cost=str(decision.classifier_usd),
        # The router's own configuration, not the classifier client's.
        **{**record_fields(collected), "config_id": decision.config_id},
    )
