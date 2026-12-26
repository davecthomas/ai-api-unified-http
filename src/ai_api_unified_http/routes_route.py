# src/ai_api_unified_http/routes_route.py

"""
Where a request would go, without answering it.

POST /v1/route/preview says which model an answering route would use for a
request, and the most it should cost, on the deployment's own router or the
profile's.

POST /v1/route picks a tier from a router document the caller sends.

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
from ai_api_unified.ai_base import AIRoutePreview
from fastapi import APIRouter, HTTPException, Request
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .call_options import CallOptionError, routing_options
from .conversation_token import InvalidConversationTokenError
from .profiles import ProfileScope
from .request_record import collected_records, record_fields
from .request_tags import apply_request_tags
from .routes_v1 import (
    _caller_of,
    _client_for,
    _expand_conversation_tokens,
    _optional,
    _profile_scope,
    may_fall_back,
    require_text_within_limit,
)
from .sandbox_ids import SandboxIdError, verified_sandbox_ids
from .schemas import (
    ErrorResponse,
    RoutePreviewRequest,
    RoutePreviewResponse,
    RouteRequest,
    RouteResponse,
)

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


def _history(http_request: Request, request: Any) -> list[dict[str, Any]] | None:
    """The request's messages as an answering route would read them.

    Raises:
        HTTPException: 400 when there is neither a prompt nor a message, or
            a conversation token cannot be read; 413 when the text is over
            the limit.
    """
    if request.prompt is None and not request.messages:
        raise HTTPException(status_code=400, detail="Provide prompt or messages.")
    require_text_within_limit(request)
    if not request.messages:
        return None
    try:
        return verified_sandbox_ids(
            _expand_conversation_tokens(request.messages), _caller_of(http_request)
        )
    except (InvalidConversationTokenError, SandboxIdError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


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
    messages: list[dict[str, Any]] | None = _history(http_request, request)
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
                request.prompt,
                provider_options=request.provider_options,
                **_optional(messages=messages),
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


@router.post(
    "/route/preview",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
    },
    summary="Say where a request would go and what it could cost",
)
async def route_preview(
    http_request: Request, request: RoutePreviewRequest
) -> RoutePreviewResponse:
    """Preview a completion, structured call or turn without sending it.

    The tier is picked as the call itself would pick it, by the same client,
    so the classifier's call is real and billed. No answering model is
    called, except to count tokens when the request asks for that.
    """
    apply_request_tags(request.tags, request.purpose)
    messages: list[dict[str, Any]] | None = _history(http_request, request)
    scope: ProfileScope | None = await _profile_scope(
        http_request, request.engine, model=request.model
    )
    client: Any = _client_for(
        scope,
        request.engine,
        request.model,
        may_fall_back(http_request, request.fallback),
    )
    try:
        options: dict[str, Any] = routing_options(client, request, streamed=False)
    except CallOptionError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    with collected_records() as collected:
        preview: AIRoutePreview = await client.apreview_route(
            request.prompt,
            messages=messages,
            system_prompt=request.system_prompt,
            max_response_tokens=request.max_response_tokens,
            provider_options=options or None,
            bool_count_tokens=request.count_tokens,
        )
    applied: Any = preview.thinking.applied if preview.thinking is not None else None
    return RoutePreviewResponse(
        tier=preview.tier,
        method=preview.method,
        confidence=preview.confidence,
        engine=preview.engine,
        model=preview.model,
        thinking=applied.value if applied is not None else None,
        input_tokens=preview.input_tokens,
        input_token_source=preview.input_token_source,
        max_output_tokens=preview.max_output_tokens,
        usd_input=_usd(preview.usd_input),
        usd_max=_usd(preview.usd_max),
        pricing_source=preview.pricing_source,
        pricing_effective_date=(
            preview.pricing_effective_date.isoformat()
            if preview.pricing_effective_date is not None
            else None
        ),
        usd_cost=str(preview.classifier_usd),
        **{**record_fields(collected), "config_id": preview.config_id},
    )


def _usd(amount: Any) -> str | None:
    """An amount as a decimal string, or None when it is not known."""
    return str(amount) if amount is not None else None
