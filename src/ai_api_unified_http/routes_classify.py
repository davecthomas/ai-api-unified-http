# src/ai_api_unified_http/routes_classify.py

"""
The classify routes: a narrow question about one text.

A classifier picks one of the caller's options (`/v1/classify/choice`), says
how likely a condition is to hold (`/v1/classify/predicate`), or places the
text on an ordered scale (`/v1/classify/score`). It is cheaper and steadier
than asking a chat model the same thing: the answer is one of the options
given, with a probability where the engine reports one.

The library does the work. Its classifier validates the question, runs the
text through the PII middleware, cuts it to what the engine reads, answers
an identical question from the response cache, and meters the call. This
module chooses the client, runs the call off the event loop when the engine
has no async call, and returns the result with the request's record.
"""

from collections.abc import Awaitable, Callable
from typing import Any, Final

from ai_api_unified import AIBaseClassifier
from ai_api_unified.ai_base import (
    AIClassificationChoice,
    AIClassificationLevel,
    AIClassificationResult,
    AIClassifierCapabilitiesBase,
)
from fastapi import APIRouter, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool

from .clients import get_classifier_client
from .errors import has_own_handler
from .profiles import ProfileScope
from .request_record import collected_records, media_outcome_fields
from .request_tags import apply_request_tags
from .routes_v1 import (
    _cache_fields,
    _model_pricing,
    _profile_scope,
    _usage,
    apply_cache_mode,
)
from .schemas import (
    ClassificationResponse,
    ClassifierCapabilitiesResponse,
    ClassifyChoiceRequest,
    ClassifyPredicateRequest,
    ClassifyRequest,
    ClassifyScoreRequest,
    ErrorResponse,
)
from .user_tokens import UserToken

CAPABILITY: Final[str] = "classification"

router: APIRouter = APIRouter(prefix="/v1/classify", tags=["classification"])

_RESPONSES: Final[dict[int | str, dict[str, Any]]] = {
    400: {"model": ErrorResponse},
    401: {"model": ErrorResponse},
    403: {"model": ErrorResponse},
    424: {"model": ErrorResponse},
    502: {"model": ErrorResponse},
    503: {"model": ErrorResponse},
}


async def _client(
    http_request: Request, engine: str | None, model: str | None
) -> AIBaseClassifier:
    """The classifier a call runs on: the request's engine, else the default.

    A user token limited to a model list is checked against the engine and
    model it names, as on the completions and embeddings routes. With no
    engine named there is nothing to check the list against, and the
    deployment's default could be a model the list leaves out, so such a
    token names its engine.

    Raises:
        HTTPException: 403 when a user token's model list does not allow
            the call.
    """
    token: UserToken | None = getattr(http_request.state, "user_token", None)
    if token is not None and token.models is not None and not engine:
        raise HTTPException(
            status_code=403,
            detail=(
                "This user token is limited to a list of models, so the "
                f"request must name its engine; the token allows "
                f"{', '.join(token.models)}."
            ),
        )
    scope: ProfileScope | None = await _profile_scope(
        http_request, engine, None if engine else CAPABILITY, model=model
    )
    # The configured-model check can call the provider while building.
    return await run_in_threadpool(get_classifier_client, engine, model, scope=scope)


async def _classify(
    client: AIBaseClassifier,
    sync_call: Callable[[], AIClassificationResult],
    async_call: Callable[[], Awaitable[AIClassificationResult]],
) -> ClassificationResponse:
    """Run one question and return its answer with the request's record.

    An engine without an async call runs its sync one on a worker thread,
    which carries the request's context, so the call's record has the
    request's id either way.

    Raises:
        HTTPException: 400 when the library refuses the question: too few
            or repeated options, more options than the engine takes, or
            text that is blank.
    """
    try:
        with collected_records() as collected:
            result: AIClassificationResult = (
                await async_call()
                if client.capabilities.supports_async
                else await run_in_threadpool(sync_call)
            )
    except ValueError as error:
        if has_own_handler(error):
            # A denied model is a 403 model_denied, and the like.
            raise
        raise HTTPException(status_code=400, detail=str(error)) from error
    return ClassificationResponse(
        question_type=result.question_type,
        choice=result.choice,
        probability=result.probability,
        score=result.score,
        confidence=result.confidence,
        probabilities=result.probabilities,
        refused=result.refused,
        raw_text=result.raw_text,
        usage=_usage(result.usage),
        token_source=result.token_source,
        engine=result.provider_engine,
        model=result.model_name,
        latency_ms=result.latency_ms,
        **{**media_outcome_fields(collected), **_cache_fields(result)},
    )


def _prepare(request: ClassifyRequest) -> None:
    """Put the request's tags, purpose and cache option on what the call does."""
    apply_request_tags(request.tags, request.purpose)
    apply_cache_mode(request.cache)


@router.post(
    "/choice",
    responses=_RESPONSES,
    summary="Pick one of the given options for a text",
)
async def classify_choice(
    http_request: Request, request: ClassifyChoiceRequest
) -> ClassificationResponse:
    """Pick one of the caller's options for the text.

    Returns:
        ClassificationResponse: `choice` is the picked option's `value`, or
            null with `refused` true.
    """
    _prepare(request)
    client: AIBaseClassifier = await _client(
        http_request, request.engine, request.model
    )
    choices: list[AIClassificationChoice] = [
        AIClassificationChoice(value=choice.value, description=choice.description)
        for choice in request.choices
    ]
    arguments: dict[str, Any] = {
        "instructions": request.instructions,
        "request_timeout_seconds": request.request_timeout_seconds,
    }
    return await _classify(
        client,
        lambda: client.classify_choice(request.text, choices, **arguments),
        lambda: client.aclassify_choice(request.text, choices, **arguments),
    )


@router.post(
    "/predicate",
    responses=_RESPONSES,
    summary="Say how likely a condition is to hold for a text",
)
async def classify_predicate(
    http_request: Request, request: ClassifyPredicateRequest
) -> ClassificationResponse:
    """Report the probability that a condition holds for the text.

    Returns:
        ClassificationResponse: `probability` is set, or `refused` is true.
    """
    _prepare(request)
    client: AIBaseClassifier = await _client(
        http_request, request.engine, request.model
    )
    arguments: dict[str, Any] = {
        "instructions": request.instructions,
        "request_timeout_seconds": request.request_timeout_seconds,
    }
    return await _classify(
        client,
        lambda: client.classify_predicate(request.text, **arguments),
        lambda: client.aclassify_predicate(request.text, **arguments),
    )


@router.post(
    "/score",
    responses=_RESPONSES,
    summary="Place a text on an ordered scale",
)
async def classify_score(
    http_request: Request, request: ClassifyScoreRequest
) -> ClassificationResponse:
    """Place the text on the caller's scale.

    Returns:
        ClassificationResponse: `score` is the position from 0 to 1 and
            `choice` the level's label, or `refused` is true.
    """
    _prepare(request)
    client: AIBaseClassifier = await _client(
        http_request, request.engine, request.model
    )
    levels: list[AIClassificationLevel] = [
        AIClassificationLevel(label=level.label, description=level.description)
        for level in request.levels
    ]
    arguments: dict[str, Any] = {
        "instructions": request.instructions,
        "request_timeout_seconds": request.request_timeout_seconds,
    }
    return await _classify(
        client,
        lambda: client.classify_score(request.text, levels, **arguments),
        lambda: client.aclassify_score(request.text, levels, **arguments),
    )


@router.get(
    "/capabilities",
    responses=_RESPONSES,
    summary="What a classification engine and model can answer",
)
async def classifier_capabilities(
    http_request: Request,
    engine: str | None = Query(
        default=None,
        max_length=64,
        description="The engine to describe; omit for the deployment's classifier.",
    ),
    model: str | None = Query(
        default=None,
        max_length=200,
        description="A model to describe; omit for the engine's default.",
    ),
) -> ClassifierCapabilitiesResponse:
    """Report which questions an engine answers and how much text it reads.

    No provider is asked a question, so nothing is spent.
    """
    client: AIBaseClassifier = await _client(http_request, engine, model)
    capabilities: AIClassifierCapabilitiesBase = client.capabilities
    return ClassifierCapabilitiesResponse(
        engine=getattr(client, "PROVIDER_ENGINE_TOKEN", None) or engine,
        model=client.model_name,
        supports_choice=capabilities.supports_choice,
        supports_predicate=capabilities.supports_predicate,
        supports_score=capabilities.supports_score,
        supports_images=capabilities.supports_images,
        max_choices=capabilities.max_choices,
        max_input_chars=capabilities.max_input_chars,
        pricing=_model_pricing(capabilities.pricing),
    )
