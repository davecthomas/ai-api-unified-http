# src/ai_api_unified_http/clients.py

"""
Process-wide provider client pool.

`AIFactory.get_*` builds a new client on every call, and each construction
re-reads `.env`, re-parses the middleware YAML, and — for Gemini — makes a
`models.get` network round trip. Calling the factory per request would put a
config parse and a network hop in front of every completion, so the service
builds each client once per `(engine, model)` and reuses it for the life of
the process. See docs/technical-design.md, "Client pool", for the safety
argument: engine instances hold no per-conversation state, the provider SDK
clients are thread-safe, and the library's mutable instance attributes are
idempotent lazy caches.

Construction happens outside the lock. Two requests racing on the same cold
key can therefore both build a client, and the loser's copy is discarded.
That trade is deliberate: holding the lock across construction would serialize
every cold start behind one Gemini network call, and a duplicate build is
harmless because clients carry no state worth preserving.
"""

import asyncio
import logging
import os
import re
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Final

import ai_api_unified
from ai_api_unified import (
    AIBaseClassifier,
    AIBaseCompletions,
    AIBaseEmbeddings,
    AIFactory,
    AIFallbackCandidate,
    AiModelDeniedError,
    AiProviderConfigurationValueError,
)
from ai_api_unified.ai_models_config import (
    AIModelCheckSelection,
    AIModelsConfig,
    load_models_config,
)
from ai_api_unified.ai_provider_exceptions import (
    AiProviderConfigurationError,
    AiProviderError,
    AiProviderRequestError,
)
from ai_api_unified.ai_provider_registry import (
    AI_PROVIDER_CAPABILITY_VOICE,
    get_ai_provider_spec,
)
from ai_api_unified.completions.ai_fallback_completions import (
    parse_fallback_candidates,
)
from ai_api_unified.pricing.pricing_registry import (
    PROVIDER_ANTHROPIC,
    PROVIDER_BEDROCK,
    PROVIDER_GOOGLE,
    PROVIDER_OPENAI,
    ModelLifecycleStatus,
    get_model_info,
)
from ai_api_unified.util.ai_model_checker import (
    AI_MODEL_CHECK_KEY,
    MODEL_CHECK_MODE_STRICT,
    AiModelCheckStatus,
    resolve_model_check_mode,
)
from ai_api_unified.util.env_settings import EnvSettings

from .errors import ModelRetiredError, ProviderNotConfiguredError, missing_variable_from
from .fallback import AUTO_ENGINE, configured_fallbacks
from .router_guard import ROUTER_SETTING, shared_ratchet_problem


def is_auto(engine: str | None) -> bool:
    """Whether a request's engine asks the router to pick the model."""
    return (engine or "").strip().lower() == AUTO_ENGINE


if TYPE_CHECKING:
    from .profiles import ProfileScope

# Key is (engine, model); model is None when the caller accepts the engine
# default, which is a distinct pool entry from any named model.
logger: logging.Logger = logging.getLogger(__name__)

PoolKey = tuple[str, str | None]

# Completions add a third part: whether the client carries the configured
# fallback chain. A request that turns fallback off gets the plain engine,
# which is a different object from the chain wrapper around it.
CompletionsPoolKey = tuple[str, str | None, bool]

_completions_pool: Final[dict[CompletionsPoolKey, AIBaseCompletions]] = {}
_embeddings_pool: Final[dict[PoolKey, AIBaseEmbeddings]] = {}
# Image and video clients share a pool: both are keyed by model rather than
# by an engine token, and neither has a typed base exported for annotation.
_media_pool: Final[dict[PoolKey, Any]] = {}
_pool_lock: Final[threading.Lock] = threading.Lock()

# Clients built for a model profile (profiles.py), each holding one caller's
# provider keys. Kept apart from the pools above, which are never evicted:
# this one grows with the number of callers, so it is bounded, and the least
# recently used client is dropped when it is full. The key holds the
# profile's content hash and the non-secret credential id, never a key.
ProfilePoolKey = tuple[str, str, str, str, str | None, bool]
PROFILE_POOL_MAX_ENV: Final[str] = "HTTP_PROFILE_POOL_MAX"
DEFAULT_PROFILE_POOL_MAX: Final[int] = 256
_profile_pool: Final[OrderedDict[ProfilePoolKey, Any]] = OrderedDict()


def profile_pool_max() -> int:
    """How many profile clients are kept; at least one."""
    raw: str = os.environ.get(PROFILE_POOL_MAX_ENV, "").strip()
    try:
        return max(1, int(raw)) if raw else DEFAULT_PROFILE_POOL_MAX
    except ValueError:
        return DEFAULT_PROFILE_POOL_MAX


def get_completions_client(
    engine: str,
    model: str | None = None,
    *,
    fallback: bool = False,
    scope: "ProfileScope | None" = None,
) -> AIBaseCompletions:
    """Return the pooled completions client for this engine and model.

    Args:
        engine: Completions engine token, e.g. "openai", "claude", "google-gemini".
        model: Model name, or None to accept the engine's configured default.
        scope: The model profile the call runs under, or None for the
            service's own keys and configuration. With a scope the client is
            built with that profile's keys and chain, and never with a key
            from the environment.
        fallback: Whether the client should retry a failed request on the
            configured chain (`completions.fallbacks` in models.json). False
            returns the plain engine, which is what batches, token counts,
            and pricing need. True with no chain configured also returns the
            plain engine.

    Returns:
        AIBaseCompletions: The pooled client, built on first use for this key.
            With a chain it is an `AiFallbackCompletions` wrapping the engine.

    Raises:
        AiProviderError: Propagated from the library when the engine is unknown
            or its credentials are missing. Surfacing at first use per key,
            rather than per request, is a documented consequence of pooling.
            Since library 3.6.0 the first build per key also probes the
            provider once to confirm the model is reachable (`model_check`
            in models.json), memoized for the life of the process.
    """
    if scope is not None:
        if is_auto(engine):
            return _get_profile_routed_client(scope, fallback)
        return _get_profile_completions_client(scope, engine, model, fallback)

    key: CompletionsPoolKey = (engine, model, fallback)
    cached: AIBaseCompletions | None = _completions_pool.get(key)
    if cached is not None:
        return cached

    built: AIBaseCompletions
    if is_auto(engine):
        # No engine or model: the factory builds the configured router, or
        # the configured default model when there is no router.
        built = _build(
            AIFactory.get_ai_completions_client,
            AUTO_ENGINE,
            # None reads the configured chain, which is the router's default
            # route; [] keeps it plain.
            fallbacks=None if fallback else [],
        )
    else:
        built = _build(
            AIFactory.get_ai_completions_client,
            engine,
            model_name=model,
            completions_engine=engine,
            # Always explicit: None would let the factory read the setting
            # itself and wrap even the clients that must stay plain.
            fallbacks=fallback_chain_for(engine, model) if fallback else [],
            **_without_router(),
        )
    with _pool_lock:
        # setdefault keeps whichever client won the race; both are equivalent.
        client: AIBaseCompletions = _completions_pool.setdefault(key, built)
    return client


def _get_profile_completions_client(
    scope: "ProfileScope", engine: str, model: str | None, fallback: bool
) -> AIBaseCompletions:
    """Return the client that serves one profile's calls on an engine and model.

    Raises:
        ProfileCredentialError: The profile names no key for the engine's
            provider, or the client could not be built with the key it names
            (the provider rejected it, or does not serve the model to it).
    """
    return _get_profile_client(
        scope,
        "completions",
        engine,
        model,
        lambda: AIFactory.get_ai_completions_client(
            model_name=scope.model_for(engine, model),
            completions_engine=engine,
            # Always explicit, as for the service's own clients.
            fallbacks=scope.fallback_chain(engine, model) if fallback else [],
            config=scope.factory_config,
            api_keys=scope.api_keys,
            credential_id=scope.credential_id,
        ),
        fallback=fallback,
        # The request always names a completions engine here; auto is routed.
        engine_named=True,
    )


def _get_profile_routed_client(
    scope: "ProfileScope", fallback: bool
) -> AIBaseCompletions:
    """Return the client that routes one profile's calls by difficulty.

    Built from the profile's whole document, router included, so its tiers,
    classifier, and default route all run on the profile's keys. A profile
    with no router gets its configured default model.

    Raises:
        InvalidProfileError: The profile's router uses the "ratchet"
            follow-up, which a pooled client would share across the
            caller's conversations. Saving one is refused; this catches a
            profile saved before that check.
    """
    problem: str | None = shared_ratchet_problem(scope.config.router)
    if problem is not None:
        from .profiles import InvalidProfileError

        raise InvalidProfileError(f"router: {problem}")
    return _get_profile_client(
        scope,
        "completions",
        None,
        None,
        lambda: AIFactory.get_ai_completions_client(
            fallbacks=None if fallback else [],
            config=scope.config,
            api_keys=scope.api_keys,
            credential_id=scope.credential_id,
        ),
        fallback=fallback,
    )


class DefaultModelError(RuntimeError):
    """Raised at startup when a configured default model cannot be used."""


# How long startup waits for one default client. A build can call the
# provider (a Gemini model lookup, `model_check` probes of up to
# `model_check.timeout_seconds` each), and a provider that hangs must not
# keep the service from coming up.
DEFAULT_BUILD_SECONDS: Final[float] = 30.0


def _causes(error: BaseException) -> list[BaseException]:
    """The error and every error it was raised from, outermost first."""
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _bad_default_model(error: BaseException, *, model_checked: bool) -> bool:
    """Whether a failed build shows the default model does not exist.

    The provider's 404 for the model, or the library's model check finding
    it missing, are settled answers. A missing key, a timeout or an outage
    are not: a deployment that never uses a capability may hold no key for
    it, and an outage passes. The library raises the same configuration
    error for a missing key as for a retired model, so retirement is checked
    before the build, from the catalog (`_check_default`).

    Under the library's default `model_check.mode`, "prune", a missing
    fallback, tier or classifier model is dropped with a warning and the
    build goes on, so only a missing default fails it. Under "strict" any
    missing model fails the build, and so every `auto` call.

    Args:
        error: Why the build failed.
        model_checked: Whether the build ran the library's model check, as a
            completions build does. Its report lists the default model first.
    """
    for cause in _causes(error):
        if isinstance(cause, AiProviderRequestError) and cause.status_code == 404:
            return True
    if not model_checked:
        return False
    report: list[Any] = AIFactory.last_model_check_report()
    if not report:
        return False
    if report[0].status is AiModelCheckStatus.MISSING:
        return True
    return _strict_model_check() and any(
        result.status is AiModelCheckStatus.MISSING for result in report
    )


def _strict_model_check() -> bool:
    """Whether models.json sets `model_check.mode` to "strict"."""
    try:
        mode: str = resolve_model_check_mode(
            EnvSettings().get_setting(AI_MODEL_CHECK_KEY, "")
        )
    except ValueError:
        return False
    return mode == MODEL_CHECK_MODE_STRICT


def _check_default(
    capability: str,
    model_setting: str,
    build: Callable[[], Any],
    *,
    model_checked: bool = False,
) -> None:
    """Check one default model, refusing a wrong one and logging the rest.

    Args:
        capability: "completions", "images" or "videos", for messages.
        model_setting: The library setting naming the default model, filled
            from models.json (`completions.model` and the like).
        build: Builds the pooled default client.
        model_checked: Whether the build runs the library's model check.

    Raises:
        DefaultModelError: The configured default model is retired, or the
            provider does not have it.
    """
    model: str = str(EnvSettings().get_setting(model_setting, "") or "").strip()
    if model and _is_retired(model):
        raise DefaultModelError(
            f"The default {capability} model {model} is retired. Name its "
            "successor in models.json (or the setting that overrides it) and "
            "deploy again."
        )
    try:
        build()
    except Exception as error:
        if _bad_default_model(error, model_checked=model_checked):
            raise DefaultModelError(
                f"The default {capability} model cannot be used: {error} Fix it "
                "in models.json (or the setting that overrides it) and deploy "
                "again."
            ) from error
        logger.warning(
            "default %s client not built at startup (%s: %s); requests that "
            "use it fail until this is fixed",
            capability,
            type(error).__name__,
            error,
        )
        return
    logger.info("default %s client: built", capability)


async def _check_default_in_time(
    capability: str,
    model_setting: str,
    build: Callable[[], Any],
    *,
    model_checked: bool = False,
) -> None:
    """Run `_check_default` on a worker thread, for DEFAULT_BUILD_SECONDS.

    A build that takes longer logs a warning and startup goes on. Its
    thread cannot be stopped, so it runs to the end in the background, and
    a client it finishes lands in the pool as usual.

    Raises:
        DefaultModelError: The configured default model is retired or
            missing.
    """
    try:
        await asyncio.wait_for(
            asyncio.to_thread(
                _check_default,
                capability,
                model_setting,
                build,
                model_checked=model_checked,
            ),
            timeout=DEFAULT_BUILD_SECONDS,
        )
    except TimeoutError:
        logger.warning(
            "default %s client not built at startup: no answer in %s seconds; "
            "it is built on the first request that uses it",
            capability,
            DEFAULT_BUILD_SECONDS,
        )


async def verify_default_models() -> None:
    """Build the default completions, image and video clients at startup.

    Without this a retired or missing default model surfaced on the first
    request that used it, after the deploy had passed. The builds are the
    pooled clients requests use, so they are also warmed. They run at once
    on worker threads, each for at most DEFAULT_BUILD_SECONDS, since a build
    can call the provider (`model_check` in models.json). Only a completions
    build writes the library's model check report, so the three cannot mix
    up each other's results.

    Completions is the `auto` client with its fallback chain: the default
    model, its fallbacks, and a router's tiers and classifier when one is
    configured.

    Raises:
        DefaultModelError: A default model is retired or missing.
    """
    await asyncio.gather(
        _check_default_in_time(
            "completions",
            "COMPLETIONS_MODEL_NAME",
            lambda: get_completions_client(AUTO_ENGINE, fallback=True),
            model_checked=True,
        ),
        _check_default_in_time(
            "images", "IMAGE_MODEL_NAME", lambda: get_images_client()
        ),
        _check_default_in_time(
            "videos", "VIDEO_MODEL_NAME", lambda: get_video_client()
        ),
    )


def _without_router() -> dict[str, Any]:
    """Factory arguments that keep a pinned engine off the configured router.

    The factory builds a router whenever the configuration has one, even
    when the call names an engine and model, and the router would then
    classify the request and may answer on another model. A request that
    names its model must run on it, so when the service's models.json has
    a router, the client is built from that document without it. With no
    router configured nothing is passed, and the factory reads the process
    settings as before.
    """
    settings: EnvSettings = EnvSettings()
    if not settings.get_setting(ROUTER_SETTING, ""):
        return {}
    document: Any = settings.get_models_config()
    if document is None:
        # A router set only in the environment, with no models.json to
        # rebuild the settings from. Left as configured.
        return {}
    return {"config": document.model_copy(update={"router": None})}


def _get_profile_client(
    scope: "ProfileScope",
    capability: str,
    engine: str | None,
    model: str | None,
    build: Callable[[], Any],
    *,
    fallback: bool = False,
    engine_named: bool = False,
    model_named: bool = False,
) -> Any:
    """Return one profile's pooled client for a capability, engine, and model.

    Args:
        scope: The model profile the call runs under.
        capability: "completions", "embeddings", "classification", "images",
            "videos",
            "voice", "speech_to_speech", or "speech_to_speech_description";
            part of the pool key.
        engine: The engine, when known before the build. None leaves the
            choice to the factory, which reads the profile's document and
            refuses an engine the profile holds no key for.
        model: The model, or None for the default.
        build: Builds the client with the profile's document and keys.
        fallback: Whether a completions client carries its chain.
        engine_named: Whether the request named the engine, so that an engine
            with no model it can use is the caller's mistake.
        model_named: Whether the request named the model, so that a model
            the engine does not list is the caller's mistake.

    Raises:
        ProfileCredentialError: The profile names no key for the engine's
            provider, or the client could not be built with the key it names
            (the provider rejected it, or does not serve the model to it).
    """
    # Imported here: profiles imports the run grant store, which this module's
    # importers load first.
    from .profiles import ProfileCredentialError

    if engine:
        scope.require_engine(engine)
    key: ProfilePoolKey = (
        scope.issuer,
        scope.content_hash,
        scope.credential_id,
        f"{capability}:{engine or ''}",
        model,
        fallback,
    )
    with _pool_lock:
        cached: Any = _profile_pool.get(key)
        if cached is not None:
            _profile_pool.move_to_end(key)
            return cached

    try:
        built: Any = build()
    except (RuntimeError, ValueError) as error:
        # Library 4.12.0: an engine the caller named, with no model it can
        # use, is the caller's 400, as without a profile.
        if engine_named and isinstance(error, _model_required_types()):
            raise
        # Library 4.13.0: a model the caller named that the engine does not
        # list. The library raises the plain configuration error for the
        # caller's mistake and the ValueError subclass for the document's.
        if (
            model_named
            and isinstance(error, AiProviderConfigurationError)
            and not isinstance(error, AiProviderConfigurationValueError)
        ):
            raise
        # A retired or denied model, or a model the key cannot reach. The
        # library's message names the model and the reason and holds no key.
        # Any other RuntimeError keeps its own handling.
        if (
            isinstance(error, RuntimeError)
            and not isinstance(error, (AiProviderConfigurationError, ValueError))
            and not _is_model_not_found(error)
            and not _is_build_404(error)
        ):
            raise
        raise ProfileCredentialError(
            "profile_client_unavailable",
            f"A {capability} client for {engine or 'the default engine'}:"
            f"{model or '<default>'} could not be built under model profile "
            f"{scope.profile_id!r}: {error}",
            profile_id=scope.profile_id,
            credential_ref=scope.credential_ref_for(engine),
            engine=engine,
        ) from error
    with _pool_lock:
        client: Any = _profile_pool.setdefault(key, built)
        _profile_pool.move_to_end(key)
        while len(_profile_pool) > profile_pool_max():
            _profile_pool.popitem(last=False)
    return client


def fallback_chain_for(engine: str, model: str | None) -> list[AIFallbackCandidate]:
    """Return the configured fallback chain for a requested engine and model.

    Callers choose the engine per request, so the one deployment-wide chain is
    applied behind whatever they chose. A candidate naming exactly the
    requested model is dropped: retrying an overloaded model on itself spends
    a second call on the same failure.

    Args:
        engine: The requested engine token.
        model: The requested model, or None for the engine default.

    Returns:
        list[AIFallbackCandidate]: Candidates in configured order; empty when
            no chain is configured in models.json or the environment.
    """
    candidates: list[AIFallbackCandidate] = parse_fallback_candidates(
        configured_fallbacks()
    )
    # The parser lowercases engine tokens, and so does the factory.
    requested: str = engine.strip().lower()
    return [
        candidate
        for candidate in candidates
        if not (candidate.engine == requested and model and candidate.model == model)
    ]


def get_embeddings_client(
    engine: str, model: str | None = None, *, scope: "ProfileScope | None" = None
) -> AIBaseEmbeddings:
    """Return the pooled embeddings client for this engine and model.

    Args:
        engine: Embeddings engine token, e.g. "openai", "google-gemini", "voyage".
        model: Model name, or None to accept the engine's configured default.
        scope: The model profile the call runs under, or None for the
            service's own keys. With a scope the client is built with that
            profile's keys and never with a key from the environment.

    Returns:
        AIBaseEmbeddings: The pooled client, built on first use for this key.

    Raises:
        AiProviderError: Propagated from the library when the engine is unknown
            or its credentials are missing.
        ProfileCredentialError: Under a profile, as for completions.
    """
    if scope is not None:
        return _get_profile_client(
            scope,
            "embeddings",
            engine,
            model,
            lambda: AIFactory.get_ai_embedding_client(
                embedding_engine=engine,
                model_name=model,
                config=scope.factory_config,
                api_keys=scope.api_keys,
                credential_id=scope.credential_id,
            ),
            engine_named=True,
        )
    key: PoolKey = (engine, model)
    cached: AIBaseEmbeddings | None = _embeddings_pool.get(key)
    if cached is not None:
        return cached

    built: AIBaseEmbeddings = _build(
        AIFactory.get_ai_embedding_client,
        engine,
        embedding_engine=engine,
        model_name=model,
    )
    with _pool_lock:
        client: AIBaseEmbeddings = _embeddings_pool.setdefault(key, built)
    return client


def get_classifier_client(
    engine: str | None = None,
    model: str | None = None,
    *,
    scope: "ProfileScope | None" = None,
) -> AIBaseClassifier:
    """Return the pooled classification client for this engine and model.

    Args:
        engine: Classification engine token, or None for the deployment's:
            the `classifier` section of its models document, else
            `openai-decisions` when it holds an OpenAI key.
        model: Model name, or None for the engine's default.
        scope: The model profile the call runs under, or None for the
            service's own keys. Under a profile the engine left out is the
            profile's `classifier.engine`.

    Returns:
        AIBaseClassifier: The pooled client, built on first use.

    Raises:
        ProviderNotConfiguredError: No engine is configured and no OpenAI
            key is set, or the engine's key is missing.
        ProfileCredentialError: Under a profile, as for completions.
    """
    if scope is not None:
        return _get_profile_client(
            scope,
            "classification",
            scope.engine_for("classification", engine),
            model,
            lambda: AIFactory.get_ai_classifier_client(
                classifier_engine=engine,
                model_name=model,
                config=scope.factory_config,
                api_keys=scope.api_keys,
                credential_id=scope.credential_id,
            ),
            engine_named=engine is not None,
            model_named=model is not None,
        )
    key: PoolKey = (f"classifier:{engine or 'default'}", model)
    cached: Any = _media_pool.get(key)
    if cached is not None:
        return cached

    built: AIBaseClassifier = _build(
        AIFactory.get_ai_classifier_client,
        engine or "classifier",
        classifier_engine=engine,
        model_name=model,
    )
    with _pool_lock:
        return _media_pool.setdefault(key, built)


def get_images_client(
    model: str | None = None, *, scope: "ProfileScope | None" = None
) -> Any:
    """Return the pooled images client for this model.

    Keyed on the model alone, because the factory selects the provider from the
    model rather than taking an engine token the way completions does.

    Args:
        model: Image model name, or None for the configured default.
        scope: The model profile the call runs under, or None. Under a
            profile, the engine is the profile's `images.engine`.

    Returns:
        Any: The pooled client, built on first use.
    """
    if scope is not None:
        return _get_profile_client(
            scope,
            "images",
            scope.engine_for("images", None),
            model,
            lambda: AIFactory.get_ai_images_client(
                image_model=model,
                config=scope.factory_config,
                api_keys=scope.api_keys,
                credential_id=scope.credential_id,
            ),
        )
    key: PoolKey = ("images", model)
    cached: Any = _media_pool.get(key)
    if cached is not None:
        return cached

    built: Any = _build(AIFactory.get_ai_images_client, "images", image_model=model)
    with _pool_lock:
        return _media_pool.setdefault(key, built)


def get_video_client(
    engine: str | None = None,
    model: str | None = None,
    *,
    scope: "ProfileScope | None" = None,
) -> Any:
    """Return the pooled video client for this engine and model.

    Args:
        engine: Video engine token, or None for the configured default.
        model: Video model name, or None for the configured default.
        scope: The model profile the call runs under, or None. The job runs
            to the end on the client built here, so the key is never stored
            with the job.

    Returns:
        Any: The pooled client, built on first use.
    """
    if scope is not None:
        return _get_profile_client(
            scope,
            "videos",
            scope.engine_for("videos", engine),
            model,
            lambda: AIFactory.get_ai_video_client(
                model_name=model,
                video_engine=engine,
                config=scope.factory_config,
                api_keys=scope.api_keys,
                credential_id=scope.credential_id,
            ),
            engine_named=engine is not None,
        )
    key: PoolKey = (f"video:{engine or 'default'}", model)
    cached: Any = _media_pool.get(key)
    if cached is not None:
        return cached

    built: Any = _build(
        AIFactory.get_ai_video_client,
        engine or "video",
        model_name=model,
        video_engine=engine,
    )
    with _pool_lock:
        return _media_pool.setdefault(key, built)


def get_voice_client(
    model: str | None = None,
    *,
    engine: str | None = None,
    scope: "ProfileScope | None" = None,
) -> Any:
    """Return the pooled voice client for an engine and a model.

    With no engine named, it is `voice.engine` from models.json (or the
    deprecated `AI_VOICE_ENGINE`); changing it needs a restart. `voice.model`
    applies to that engine only. A client speaks with the
    one model it was built for, so there is one client per model, never one
    whose model is switched under a request that shares it.

    Args:
        model: The speech model, one of the engine's models, or None for
            `voice.model` or the engine's default.
        engine: The voice engine, or None for the profile's, else the
            configured one.
        scope: The model profile the call runs under, or None. There is one
            client per profile version, set of keys, engine and model.

    Returns:
        Any: The pooled client, built on first use.

    Raises:
        AiProviderConfigurationError: There is no engine by that name, or it
            has no model by that name or retired it. The handlers answer it
            400.
        AiProviderCapabilityUnsupportedError: The engine decides its own
            model (azure), so a model cannot be named.
        ProviderNotConfiguredError: When no voice engine is configured, the
            configured one cannot be loaded, or `voice.model` names a model
            the engine does not have. A denied model is the cause, as
            `model_denial` finds it.
        ProfileCredentialError: Under a profile, as for completions.
    """
    if engine is not None:
        # Refused here as the caller's mistake. Left to the factory, an
        # unknown name reads as a deployment with no voice engine.
        engine = engine.strip().lower()
        get_ai_provider_spec(AI_PROVIDER_CAPABILITY_VOICE, engine)
    if scope is not None:
        chosen: str | None = scope.engine_for("voice", engine)
        return _get_profile_client(
            scope,
            "voice",
            chosen,
            model,
            lambda: AIFactory.get_ai_voice_client(
                voice_engine=chosen,
                model_name=model,
                config=scope.factory_config,
                api_keys=scope.api_keys,
                credential_id=scope.credential_id,
            ),
            engine_named=engine is not None,
            model_named=model is not None,
        )
    key: PoolKey = (f"voice:{engine}" if engine else "voice", model)
    cached: Any = _media_pool.get(key)
    if cached is not None:
        return cached

    # Through AIFactory rather than AIVoiceFactory: it applies the
    # deployment's allow/deny lists and model check to the voice model.
    built: Any = _build(
        AIFactory.get_ai_voice_client,
        engine or "voice",
        model_name=model,
        **({"voice_engine": engine} if engine else {}),
    )
    with _pool_lock:
        return _media_pool.setdefault(key, built)


def model_denial(error: BaseException) -> AiModelDeniedError | None:
    """The allow/deny refusal behind a failure, if one is.

    The client pool wraps the factory's errors, so the denial is found on
    the chain of causes rather than as the exception itself.
    """
    seen: BaseException | None = error
    for _ in range(5):
        if seen is None:
            return None
        if isinstance(seen, AiModelDeniedError):
            return seen
        seen = seen.__cause__ or seen.__context__
    return None


def get_speech_to_speech_client(
    model: str | None = None,
    *,
    engine: str | None = None,
    scope: "ProfileScope | None" = None,
) -> Any:
    """Return the pooled speech-to-speech client for this engine and model.

    A client holds no per-conversation state: each session it opens builds
    its own provider stream, so one client serves every concurrent session
    on its model.

    Args:
        model: Model name, or None for the configured default
            (`speech_to_speech.model` in models.json).
        engine: Engine token, or None for the profile's, else the
            configured `speech_to_speech.engine`.
        scope: The model profile the call runs under, or None. Under a
            profile, the client is built with that profile's keys.

    Returns:
        Any: The pooled `AIBaseSpeechToSpeech`, built on first use.

    Raises:
        ProviderNotConfiguredError, ProfileCredentialError: The client could
            not be built. When the configuration's allow/deny policy refuses
            the model, the library's `AiModelDeniedError` is the cause.
        AiProviderDependencyUnavailableError: The deployment lacks the
            library's `bedrock_speech` extra.
    """
    engine = _speech_engine(engine)
    if scope is not None:
        profile_engine: str | None = scope.engine_for("speech_to_speech", engine)
        return _get_profile_client(
            scope,
            "speech_to_speech",
            profile_engine,
            model,
            lambda: AIFactory.get_ai_speech_to_speech_client(
                model_name=model,
                speech_to_speech_engine=profile_engine,
                config=scope.factory_config,
                api_keys=scope.api_keys,
                credential_id=scope.credential_id,
            ),
            engine_named=engine is not None,
        )
    key: PoolKey = (_speech_pool_name("speech_to_speech", engine), model)
    cached: Any = _media_pool.get(key)
    if cached is not None:
        return cached

    built: Any = _build(
        AIFactory.get_ai_speech_to_speech_client,
        engine or "speech_to_speech",
        model_name=model,
        speech_to_speech_engine=engine,
    )
    with _pool_lock:
        return _media_pool.setdefault(key, built)


def _speech_engine(engine: str | None) -> str | None:
    """A requested speech engine token, normalized, or None for the default."""
    cleaned: str = (engine or "").strip().lower()
    return cleaned or None


def _speech_pool_name(capability: str, engine: str | None) -> str:
    """The pool-key name of a speech client: one entry per engine and model."""
    return f"{capability}:{engine}" if engine else capability


def deployment_models_config() -> AIModelsConfig | None:
    """The deployment's models.json, or None when it is unset or unreadable."""
    source: str = os.environ.get("AI_MODELS_CONFIG", "")
    if not source.strip():
        return None
    try:
        return load_models_config(source, os.environ.get("AI_MODELS_ENV") or None)
    except Exception as error:  # noqa: BLE001 - callers fall back without it
        logger.warning("models config unreadable: %s", type(error).__name__)
        return None


def _unchecked(config: AIModelsConfig) -> AIModelsConfig:
    """The same document with the library's configured-model check off."""
    return config.model_copy(update={"model_check": AIModelCheckSelection(mode="off")})


def describe_speech_to_speech_client(
    model: str | None = None,
    *,
    engine: str | None = None,
    scope: "ProfileScope | None" = None,
) -> Any:
    """Return a speech-to-speech client for reading what a model supports.

    A model's voices, sample rates and limits are the library's own catalog,
    so describing one needs no provider credentials. The session client
    (`get_speech_to_speech_client`) runs the library's model check, which
    needs them: without AWS credentials it fails, and so would describing
    Nova Sonic. This client is built from the same document, so the same
    engine and allow/deny policy apply, with only that check off. It opens
    no sessions.

    Args:
        model: Model name, or None for the configured default.
        engine: Engine token, or None for the profile's or configured one.
        scope: The model profile the call runs under, or None.

    Returns:
        Any: An `AIBaseSpeechToSpeech`, pooled per engine, model and profile.

    Raises:
        As `get_speech_to_speech_client`, except for unreachable credentials.
    """
    engine = _speech_engine(engine)
    if scope is not None:
        profile_engine: str | None = scope.engine_for("speech_to_speech", engine)
        return _get_profile_client(
            scope,
            "speech_to_speech_description",
            profile_engine,
            model,
            lambda: AIFactory.get_ai_speech_to_speech_client(
                model_name=model,
                speech_to_speech_engine=profile_engine,
                config=_unchecked(scope.factory_config),
                api_keys=scope.api_keys,
                credential_id=scope.credential_id,
            ),
            engine_named=engine is not None,
        )
    config: AIModelsConfig | None = deployment_models_config()
    if config is None:
        # Without a document there is nothing to switch the check off in.
        return get_speech_to_speech_client(model, engine=engine)
    key: PoolKey = (_speech_pool_name("speech_to_speech_description", engine), model)
    cached: Any = _media_pool.get(key)
    if cached is not None:
        return cached
    built: Any = _build(
        AIFactory.get_ai_speech_to_speech_client,
        engine or "speech_to_speech",
        model_name=model,
        speech_to_speech_engine=engine,
        config=_unchecked(config),
    )
    with _pool_lock:
        return _media_pool.setdefault(key, built)


def _build(factory: Any, engine: str, **kwargs: Any) -> Any:
    """Construct a client, translating a missing-credential failure.

    Provider SDKs report an absent key as a plain `ValueError`, which is
    outside the library's exception hierarchy and so would escape every
    handler and surface as a bare 500. Translating it here keeps the
    classification at the point where the engine is known.

    Args:
        factory: The AIFactory constructor to call.
        engine: Engine token, for the error message.
        **kwargs: Constructor arguments.

    Returns:
        Any: The constructed client.

    Raises:
        ProviderNotConfiguredError: When the environment lacks a credential
            the provider requires.
        AiProviderRequestError: When the provider answered 404 for the model
            while the client was built.
    """
    try:
        return factory(**kwargs)
    except AiProviderRequestError as error:
        # Library 4.10.1: a Google engine's lookup of its model while it is
        # built found none (status 404). A model the request named is the
        # caller's to fix, and the handlers answer it 400. With none named it
        # is the deployment's own default, so the deployment's 503.
        if error.status_code == 404 and not _requested_model(kwargs):
            raise ProviderNotConfiguredError(
                str(error), engine=engine, missing_variable=None
            ) from error
        raise
    except _model_required_types() as error:
        # Library 4.12.0: the engine has no default model and none was named.
        # A caller that named the engine names the model too: the handlers
        # answer it 400. An engine the deployment picked is the deployment's
        # to configure, so the deployment's 503.
        if _requested_engine(kwargs):
            raise
        raise ProviderNotConfiguredError(
            str(error), engine=engine, missing_variable=None
        ) from error
    except AiProviderConfigurationValueError as error:
        # Library 3.26.0: a configuration value the provider rejected while
        # the client was built (a retired model, a base URL that would send
        # keys over plaintext). The message already names the field and the
        # fix, so no variable is lifted from it: the first upper-case word
        # there is often the deprecated environment key, and "set it" would
        # be the wrong advice for a value that is set and wrong. A retired
        # model the caller named is the caller's to change (a 400).
        requested: str | None = _requested_model(kwargs)
        if requested and _is_retired(requested):
            raise ModelRetiredError(str(error), engine=engine) from error
        raise ProviderNotConfiguredError(
            str(error), engine=engine, missing_variable=None
        ) from error
    except (ValueError, KeyError) as error:
        raise ProviderNotConfiguredError(
            str(error), engine=engine, missing_variable=missing_variable_from(error)
        ) from error
    except RuntimeError as error:
        # The azure and elevenlabs voice engines raise this for a missing key.
        if _MISSING_KEY.match(str(error)):
            raise ProviderNotConfiguredError(
                str(error), engine=engine, missing_variable=missing_variable_from(error)
            ) from error
        if not _is_model_not_found(error):
            raise
        raise AiProviderRequestError(
            str(error), status_code=404, provider_engine=engine
        ) from error


def _is_build_404(error: BaseException) -> bool:
    """Whether a client build failed on the provider's 404 for its model.

    Library 4.10.1 raises it as an AiProviderRequestError with status 404,
    which `_is_model_not_found` leaves alone as one of the library's own.
    """
    return isinstance(error, AiProviderRequestError) and error.status_code == 404


# The factory arguments through which a request names its engine.
_MISSING_KEY: Final[re.Pattern[str]] = re.compile(r"[A-Z][A-Z0-9_]+ is not set\b")

_ENGINE_ARGUMENTS: Final[tuple[str, ...]] = (
    "completions_engine",
    "embedding_engine",
    "classifier_engine",
    "video_engine",
    "speech_to_speech_engine",
    "voice_engine",
)


def _model_required_types() -> tuple[type[BaseException], ...]:
    """Library 4.12.0's error for an engine built with no model it can use.

    Looked up per call, so a library without it catches nothing here.
    """
    found: Any = getattr(ai_api_unified, "AiModelRequiredError", None)
    return (found,) if isinstance(found, type) else ()


def _requested_engine(kwargs: dict[str, Any]) -> bool:
    """Whether a client build was asked for an engine by name."""
    return any(kwargs.get(name) for name in _ENGINE_ARGUMENTS)


_LIFECYCLE_PROVIDERS: Final[tuple[str, ...]] = (
    PROVIDER_ANTHROPIC,
    PROVIDER_OPENAI,
    PROVIDER_GOOGLE,
    PROVIDER_BEDROCK,
)


def _is_retired(model: str) -> bool:
    """Whether the library's catalog lists a model as retired at a provider."""
    return any(
        (info := get_model_info(provider, model)) is not None
        and info.status is ModelLifecycleStatus.RETIRED
        for provider in _LIFECYCLE_PROVIDERS
    )


def _requested_model(kwargs: dict[str, Any]) -> str | None:
    """The model a client build was asked for by name, or None for a default."""
    return kwargs.get("model_name") or kwargs.get("image_model")


def _is_model_not_found(error: RuntimeError) -> bool:
    """Whether a client failed to build because the provider 404ed its model.

    The Gemini engine looks its model up while it is built and raises a bare
    `RuntimeError` from the SDK's error when the lookup fails. The model check
    normally refuses a missing model first, but not when it is off or could
    not get an answer. Until library 3.34.0 the engine looked up a known model
    in place of an unlisted one, so a caller's typo never failed here. The
    library's own errors are already classified and are left alone.
    """
    return (
        not isinstance(error, AiProviderError)
        and getattr(error.__cause__, "code", None) == 404
    )


def pool_sizes() -> dict[str, int]:
    """Return current pool occupancy, for tests and operational checks.

    Returns:
        dict[str, int]: Entry counts keyed by "completions" and "embeddings".
    """
    return {
        "completions": len(_completions_pool),
        "embeddings": len(_embeddings_pool),
        "media": len(_media_pool),
    }


def profile_pool_size() -> int:
    """How many model-profile clients are held, for tests and operational checks."""
    return len(_profile_pool)


def reset_pools() -> None:
    """Drop every pooled client.

    Exists for test isolation. Nothing in the request path calls this: a
    running service reuses its clients for the life of the process.
    """
    with _pool_lock:
        _completions_pool.clear()
        _embeddings_pool.clear()
        _media_pool.clear()
        _profile_pool.clear()
