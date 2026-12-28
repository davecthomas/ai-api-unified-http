# src/ai_api_unified_http/profiles.py

"""
Model profiles: one caller's models document and where their keys are kept.

By default the service calls every provider with its own keys, from its
environment. An application whose users each bring their own provider keys
registers a model profile per user instead. A profile is a models document in
the library's `models.json` format that names, per provider, a
`credential_ref`: where that user's key is kept in the secret store
(secret_store.py). The document never holds a key.

    {
      "providers": {"anthropic": {"credential_ref": "user-42-anthropic"}},
      "completions": {"fallbacks": ["claude:claude-haiku-5-5"]},
      "deny": ["claude:claude-opus-*"]
    }

A call made under a profile is served with that user's keys and no other:

- Every model the call can reach, the primary and each fallback, is built
  with the profile's key for its provider. A provider the profile names no
  `credential_ref` for cannot be used, and a fallback on one is dropped.
- A key that is missing or unreadable fails the call. The service's own
  environment key is never used in its place.
- The profile supplies the fallback chain, the allow and deny lists and the
  thinking level. The service's own chain is not applied.

A profile does not change the engine and model of a call: they are still the
request's, or the run grant's pin. A profile's `router` section applies only
to a request that asks for routing with the `auto` engine; a call that names
a model runs on it.

Profiles live in Redis, in the run grant store's key prefix, namespaced by
the issuer (the API key's label), so one application never sees another's:

- `<prefix>profile:<issuer>:<profile_id>`: the current content hash
- `<prefix>profile-doc:<issuer>:<profile_id>:<hash>`: that version's document

A run grant records the hash it was issued with, and its turns load that
version. Replacing or deleting a profile leaves the old version in Redis for
`SUPERSEDED_TTL_SECONDS`, longer than any grant lives, so a live run is
never changed under it.
"""

import hashlib
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Final

from ai_api_unified.ai_credentials import (
    PROVIDER_AWS,
    AIAwsCredentials,
    credential_provider_for_engine,
)
from ai_api_unified.ai_models_config import AIModelsConfig, parse_models_document
from ai_api_unified.completions.ai_fallback_completions import (
    AIFallbackCandidate,
    parse_fallback_candidates,
)
from pydantic import ValidationError
from redis.asyncio import Redis

from .router_guard import shared_ratchet_problem
from .run_grants import MAX_TTL_SECONDS, RunGrantStore, _store_call, run_grant_store
from .secret_store import (
    ResolvedSecret,
    SecretResolver,
    require_secret_resolver,
    validate_credential_ref,
    validate_issuer,
)

PROFILE_HEADER: Final[str] = "X-Model-Profile"
PROFILE_ID_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
_PROFILE_ID: Final[re.Pattern[str]] = re.compile(PROFILE_ID_PATTERN)

# A profile document is configuration, not a payload.
MAX_PROFILE_BYTES: Final[int] = 64 * 1024

# How long a replaced or deleted version stays readable: longer than the
# longest grant, so a run issued just before the change can finish.
SUPERSEDED_TTL_SECONDS: Final[int] = MAX_TTL_SECONDS + 60 * 60

# The paths a profile can be named on with the header. Every other path would
# run on the service's own keys, so the header is refused there.
# Batches stay out: a batch job outlives the request that holds the key.
PROFILE_PATHS: Final[frozenset[str]] = frozenset(
    {
        "/v1/completions",
        "/v1/structured",
        "/v1/conversations/turn",
        "/v1/embeddings",
        "/v1/embeddings/capabilities",
        "/v1/embeddings/multimodal",
        "/v1/classify/choice",
        "/v1/classify/predicate",
        "/v1/classify/score",
        "/v1/classify/capabilities",
        "/v1/tokens/count",
        "/v1/images",
        "/v1/videos",
        "/v1/speech",
        "/v1/speech/stream",
        "/v1/speech/dialogue",
        "/v1/speech/dialogue/stream",
        "/v1/voices",
        "/v1/transcriptions",
        "/v1/transcriptions/engines",
        "/v1/speech-to-speech",
        "/v1/speech-to-speech/capabilities",
        "/v1/route",
        "/v1/route/preview",
        "/openai/v1/chat/completions",
        "/openai/v1/responses",
        "/openai/v1/embeddings",
    }
)

# The models document section that names each capability's engine.
_CAPABILITY_SECTIONS: Final[dict[str, str]] = {
    "embeddings": "embeddings",
    "classification": "classifier",
    "images": "images",
    "videos": "videos",
    "voice": "voice",
    "speech_to_speech": "speech_to_speech",
}

_PARSED_CACHE_MAX: Final[int] = 512

logger: Final[logging.Logger] = logging.getLogger(__name__)


class ProfileNotFoundError(LookupError):
    """No profile with this id for this issuer. Maps to 404."""

    def __init__(self, profile_id: str) -> None:
        super().__init__(f"No model profile {profile_id!r}.")
        self.profile_id: str = profile_id


class ProfileVersionGoneError(RuntimeError):
    """The version a run grant was issued with is no longer stored. Maps to 409."""

    def __init__(self, profile_id: str) -> None:
        super().__init__(
            f"The version of model profile {profile_id!r} this run grant was "
            "issued with is no longer stored. Issue a new grant."
        )
        self.profile_id: str = profile_id


class InvalidProfileError(ValueError):
    """A document the service will not store. Maps to 400."""


class ProfileCredentialError(RuntimeError):
    """A call under a profile failed on that profile's key. Maps to 424.

    Raised for a key the provider rejected, an account out of quota, a
    provider the profile names no key for, and a client that could not be
    built with the key. The message names the reference, never a key.
    """

    def __init__(
        self,
        code: str,
        detail: str,
        *,
        profile_id: str,
        credential_ref: str | None,
        engine: str | None = None,
        provider_status: int | None = None,
    ) -> None:
        super().__init__(detail)
        self.code: str = code
        self.profile_id: str = profile_id
        self.credential_ref: str | None = credential_ref
        self.engine: str | None = engine
        self.provider_status: int | None = provider_status


# The label a profile records as its issuer when authentication is off, as
# run grants record it.
_NO_AUTH_ISSUER: Final[str] = "unauthenticated"


def issuer_of(request: Any) -> str:
    """The API key label a request's profiles belong to."""
    return validate_issuer(
        getattr(request.state, "api_key_label", None) or _NO_AUTH_ISSUER
    )


def validate_profile_id(profile_id: str) -> str:
    """Return the id, or refuse one that cannot be a profile's name."""
    if not _PROFILE_ID.match(profile_id):
        raise InvalidProfileError(
            "profile_id must be 1 to 128 letters, digits, '.', '_' and '-', "
            "starting with a letter or digit."
        )
    return profile_id


def _validation_detail(error: ValueError) -> str:
    """Why a document failed, built without the values it held.

    A validation error's own text quotes the input. Someone who pastes a key
    into a field the schema refuses must not get it back in an error body or
    find it in a log line, so only the field path and the rule are kept.
    """
    cause: BaseException | None = error.__cause__
    if isinstance(cause, ValidationError):
        problems: list[str] = [
            f"{'.'.join(str(part) for part in item['loc']) or '<root>'}: {item['msg']}"
            for item in cause.errors(include_input=False, include_url=False)
        ]
        return "; ".join(problems[:10])
    return "the document is not a valid models document"


@dataclass(frozen=True)
class ProfileDocument:
    """A validated profile document in its stored form."""

    config: AIModelsConfig
    canonical_json: str
    content_hash: str

    @property
    def credential_refs(self) -> dict[str, str]:
        return self.config.providers.credential_refs()


def canonical_profile(document: dict[str, Any]) -> ProfileDocument:
    """Validate a document and put it in the form that is hashed and stored.

    Raises:
        InvalidProfileError: The document is not a models document, is too
            large, names a `credential_ref` that cannot name a secret, or has
            a router whose follow-up mode a pooled client cannot keep apart
            per conversation (router_guard.py).
    """
    try:
        config: AIModelsConfig = parse_models_document(document)
    except ValueError as error:
        raise InvalidProfileError(
            f"The profile is not a valid models document: {_validation_detail(error)}"
        ) from None
    ratchet: str | None = shared_ratchet_problem(config.router)
    if ratchet is not None:
        raise InvalidProfileError(f"router: {ratchet}")
    for provider, credential_ref in config.providers.credential_refs().items():
        try:
            validate_credential_ref(credential_ref)
        except ValueError as error:
            raise InvalidProfileError(f"providers.{provider}: {error}") from None
    canonical: str = json.dumps(
        config.model_dump(mode="json", by_alias=True, exclude_none=True),
        sort_keys=True,
        separators=(",", ":"),
    )
    if len(canonical.encode("utf-8")) > MAX_PROFILE_BYTES:
        raise InvalidProfileError(
            f"The profile is larger than {MAX_PROFILE_BYTES} bytes."
        )
    return ProfileDocument(
        config=config,
        canonical_json=canonical,
        content_hash=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    )


@dataclass(frozen=True)
class StoredProfile:
    """A profile as Redis holds it."""

    profile_id: str
    content_hash: str
    updated_at: int
    canonical_json: str

    def updated_at_iso(self) -> str:
        return datetime.fromtimestamp(self.updated_at, UTC).isoformat()


def _text(value: str | bytes) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else value


class ProfileStore:
    """Profiles and their versions, in the run grant store's Redis."""

    def __init__(self, redis: Redis, prefix: str) -> None:
        self._redis: Redis = redis
        self._prefix: str = prefix

    def _pointer(self, issuer: str, profile_id: str) -> str:
        return f"{self._prefix}profile:{issuer}:{profile_id}"

    def _version(self, issuer: str, profile_id: str, content_hash: str) -> str:
        return f"{self._prefix}profile-doc:{issuer}:{profile_id}:{content_hash}"

    @_store_call
    async def current_hash(self, issuer: str, profile_id: str) -> str | None:
        raw: str | bytes | None = await self._redis.get(
            self._pointer(issuer, profile_id)
        )
        if raw is None:
            return None
        return str(json.loads(_text(raw))["content_hash"])

    @_store_call
    async def put(
        self, issuer: str, profile_id: str, document: ProfileDocument
    ) -> tuple[StoredProfile, bool, bool]:
        """Store the document as the profile's current version.

        Returns:
            tuple[StoredProfile, bool, bool]: The stored profile, whether the
                profile is new, and whether its content changed. Storing the
                same document again changes nothing and keeps `updated_at`.
        """
        pointer: str = self._pointer(issuer, profile_id)
        raw: str | bytes | None = await self._redis.get(pointer)
        previous: dict[str, Any] | None = json.loads(_text(raw)) if raw else None
        if previous is not None and previous["content_hash"] == document.content_hash:
            # The version may have been left to expire by a delete that this
            # put follows; writing it again makes it permanent.
            await self._redis.set(
                self._version(issuer, profile_id, document.content_hash),
                document.canonical_json,
            )
            return (
                StoredProfile(
                    profile_id=profile_id,
                    content_hash=document.content_hash,
                    updated_at=int(previous["updated_at"]),
                    canonical_json=document.canonical_json,
                ),
                False,
                False,
            )
        updated_at: int = int(time.time())
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.set(
                self._version(issuer, profile_id, document.content_hash),
                document.canonical_json,
            )
            pipe.set(
                pointer,
                json.dumps(
                    {"content_hash": document.content_hash, "updated_at": updated_at}
                ),
            )
            if previous is not None:
                # Live grants issued with the old version still read it.
                pipe.expire(
                    self._version(issuer, profile_id, previous["content_hash"]),
                    SUPERSEDED_TTL_SECONDS,
                )
            await pipe.execute()
        return (
            StoredProfile(
                profile_id=profile_id,
                content_hash=document.content_hash,
                updated_at=updated_at,
                canonical_json=document.canonical_json,
            ),
            previous is None,
            True,
        )

    @_store_call
    async def get(self, issuer: str, profile_id: str) -> StoredProfile | None:
        """The profile's current version, or None."""
        raw: str | bytes | None = await self._redis.get(
            self._pointer(issuer, profile_id)
        )
        if raw is None:
            return None
        pointer: dict[str, Any] = json.loads(_text(raw))
        document: str | bytes | None = await self._redis.get(
            self._version(issuer, profile_id, pointer["content_hash"])
        )
        if document is None:
            return None
        return StoredProfile(
            profile_id=profile_id,
            content_hash=str(pointer["content_hash"]),
            updated_at=int(pointer["updated_at"]),
            canonical_json=_text(document),
        )

    @_store_call
    async def get_version(
        self, issuer: str, profile_id: str, content_hash: str
    ) -> str | None:
        """One version's document, current or superseded, or None once gone."""
        document: str | bytes | None = await self._redis.get(
            self._version(issuer, profile_id, content_hash)
        )
        return None if document is None else _text(document)

    @_store_call
    async def delete(self, issuer: str, profile_id: str) -> bool:
        """Remove the profile. Its last version stays for live grants, then expires."""
        pointer: str = self._pointer(issuer, profile_id)
        raw: str | bytes | None = await self._redis.get(pointer)
        if raw is None:
            return False
        content_hash: str = str(json.loads(_text(raw))["content_hash"])
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.delete(pointer)
            pipe.expire(
                self._version(issuer, profile_id, content_hash),
                SUPERSEDED_TTL_SECONDS,
            )
            await pipe.execute()
        return True


def profile_store(app: Any) -> ProfileStore | None:
    """The app's profile store, or None when Redis is not configured."""
    grants: RunGrantStore | None = run_grant_store(app)
    if grants is None:
        return None
    return ProfileStore(grants.redis, grants.prefix)


# Parsed documents by content hash. The hash is of the canonical text, so an
# entry can never be stale, and the document holds no key.
_parsed: Final[OrderedDict[str, AIModelsConfig]] = OrderedDict()
_parsed_lock: Final[threading.Lock] = threading.Lock()


def _parsed_config(content_hash: str, canonical_json: str) -> AIModelsConfig:
    with _parsed_lock:
        cached: AIModelsConfig | None = _parsed.get(content_hash)
        if cached is not None:
            _parsed.move_to_end(content_hash)
            return cached
    config: AIModelsConfig = parse_models_document(canonical_json)
    with _parsed_lock:
        _parsed[content_hash] = config
        while len(_parsed) > _PARSED_CACHE_MAX:
            _parsed.popitem(last=False)
    return config


@dataclass(frozen=True)
class ProfileScope:
    """Everything a call under a profile is served with.

    Lives for one request. `api_keys` is the only place the keys are held
    outside the secret resolver's cache and the clients built from them, and
    it is left out of the repr.
    """

    issuer: str
    profile_id: str
    content_hash: str
    config: AIModelsConfig
    credential_refs: dict[str, str]
    credential_id: str
    # A key string per provider; AIAwsCredentials for `aws`.
    api_keys: dict[str, Any] = field(repr=False)

    def credential_ref_for(self, engine: str | None) -> str | None:
        """The reference of the key an engine would use, or None."""
        provider: str | None = credential_provider_for_engine(engine or "")
        return self.credential_refs.get(provider) if provider else None

    def engine_for(self, capability: str, requested: str | None) -> str | None:
        """The engine a capability's call runs on: the request's, else the profile's.

        None when neither names one; the library's default for the
        capability then applies, and the factory refuses it if the profile
        holds no key for it.
        """
        if requested:
            return requested
        section: Any = getattr(self.config, _CAPABILITY_SECTIONS[capability], None)
        engine: str | None = getattr(section, "engine", None)
        return engine.strip().lower() if engine else None

    def require_engine(self, engine: str) -> None:
        """Refuse an engine the profile names no key for.

        Raises:
            ProfileCredentialError: The engine takes no per-caller key, or the
                profile has no `credential_ref` for its provider.
        """
        provider: str | None = credential_provider_for_engine(engine)
        if provider is None:
            raise ProfileCredentialError(
                "profile_engine_unsupported",
                f"Engine {engine!r} cannot be used under a model profile: it "
                "does not authenticate with a per-caller API key.",
                profile_id=self.profile_id,
                credential_ref=None,
                engine=engine,
            )
        if provider not in self.credential_refs:
            raise ProfileCredentialError(
                "profile_missing_credential",
                f"Model profile {self.profile_id!r} names no credential_ref for "
                f"provider {provider!r}, which engine {engine!r} needs. Add "
                f"providers.{provider}.credential_ref to the profile.",
                profile_id=self.profile_id,
                credential_ref=None,
                engine=engine,
            )

    def model_for(self, engine: str, model: str | None) -> str:
        """The model a call runs on: the request's, else the profile's for its engine."""
        if model:
            return model
        completions: Any = self.config.completions
        if (completions.engine or "").strip().lower() == engine.strip().lower():
            return completions.model or ""
        return ""

    def fallback_chain(
        self, engine: str, model: str | None
    ) -> list[AIFallbackCandidate]:
        """The profile's chain behind a requested engine and model.

        A candidate naming exactly the requested model is dropped, as the
        service's own chain drops it: retrying a failing model on itself
        spends a second call on the same failure.
        """
        raw: Any = self.config.completions.fallbacks
        text: str = ",".join(raw) if isinstance(raw, list) else str(raw or "")
        requested: str = engine.strip().lower()
        return [
            candidate
            for candidate in parse_fallback_candidates(text)
            if not (
                candidate.engine == requested and model and candidate.model == model
            )
        ]

    @property
    def factory_config(self) -> AIModelsConfig:
        """The document a call that names its model is built from.

        The router is removed: the factory builds a router whenever the
        document has one, and a named model must run on that model. A call on
        the `auto` engine is built from `config`, router included.
        """
        if self.config.router is None:
            return self.config
        return self.config.model_copy(update={"router": None})


def _credential_id(
    issuer: str, refs: dict[str, str], secrets: dict[str, ResolvedSecret]
) -> str:
    """A non-secret name for one set of keys.

    Built from the references and the versions of the secrets behind them,
    never from a key. A rotated key has a new version, so it has a new id,
    and nothing cached for the old key is used with the new one.
    """
    parts: list[str] = [
        f"{provider}={refs[provider]}@{secrets[provider].version}"
        for provider in sorted(refs)
    ]
    digest: str = hashlib.sha256("|".join([issuer, *parts]).encode("utf-8")).hexdigest()
    return f"profile-{digest[:40]}"


async def resolve_profile(
    app: Any, issuer: str, profile_id: str, content_hash: str | None = None
) -> ProfileScope:
    """Load a profile and read its keys.

    Args:
        app: The FastAPI app, which holds the stores.
        issuer: The API key label the profile belongs to.
        profile_id: The profile.
        content_hash: The version to load, as a run grant recorded it, or
            None for the current version.

    Raises:
        ProfileNotFoundError: No such profile for this issuer.
        ProfileVersionGoneError: The recorded version is no longer stored.
        CredentialUnavailableError: One of its keys is missing or unreadable.
            The call fails; the service's own key is never used instead.
        SecretStoreNotConfiguredError, SecretStoreUnavailableError,
        RunGrantStoreUnavailableError: A store is not there to ask.
    """
    validate_issuer(issuer)
    validate_profile_id(profile_id)
    store: ProfileStore | None = profile_store(app)
    if store is None:
        raise ProfileNotFoundError(profile_id)
    canonical_json: str | None
    if content_hash is None:
        stored: StoredProfile | None = await store.get(issuer, profile_id)
        if stored is None:
            raise ProfileNotFoundError(profile_id)
        content_hash, canonical_json = stored.content_hash, stored.canonical_json
    else:
        canonical_json = await store.get_version(issuer, profile_id, content_hash)
        if canonical_json is None:
            raise ProfileVersionGoneError(profile_id)
    config: AIModelsConfig = _parsed_config(content_hash, canonical_json)
    refs: dict[str, str] = config.providers.credential_refs()
    resolver: SecretResolver | None = require_secret_resolver(app) if refs else None
    secrets: dict[str, ResolvedSecret] = {}
    for provider, credential_ref in refs.items():
        assert resolver is not None
        secrets[provider] = await resolver.resolve(issuer, credential_ref)
    return ProfileScope(
        issuer=issuer,
        profile_id=profile_id,
        content_hash=content_hash,
        config=config,
        credential_refs=refs,
        credential_id=_credential_id(issuer, refs, secrets),
        api_keys={
            provider: provider_key(
                provider,
                secret,
                profile_id=profile_id,
                credential_ref=refs[provider],
            )
            for provider, secret in secrets.items()
        },
    )


# The fields an `aws` secret holds, as JSON.
_AWS_SECRET_FIELDS: Final[frozenset[str]] = frozenset(
    {"access_key_id", "secret_access_key", "session_token", "region"}
)


def provider_key(
    provider: str, secret: ResolvedSecret, *, profile_id: str, credential_ref: str
) -> Any:
    """The value the library takes for one provider's secret.

    A key string for every provider but `aws`, whose secret is JSON:
    `{"access_key_id", "secret_access_key", "session_token", "region"}`, the
    last two optional. It becomes `AIAwsCredentials`.

    Raises:
        ProfileCredentialError: `profile_credential_invalid` for an `aws`
            secret that is not that JSON. The detail names the reference and
            never quotes the secret.
    """
    if provider != PROVIDER_AWS:
        return secret.key
    try:
        document: Any = json.loads(secret.key)
        if not isinstance(document, dict) or not set(document) <= _AWS_SECRET_FIELDS:
            raise ValueError
        credentials: AIAwsCredentials = AIAwsCredentials.from_value(document)
        if not credentials.access_key_id or not credentials.secret_access_key:
            raise ValueError
    except (ValueError, TypeError, ValidationError):
        raise ProfileCredentialError(
            "profile_credential_invalid",
            f"The aws secret {credential_ref!r} of model profile {profile_id!r} "
            "is not JSON with access_key_id and secret_access_key, and "
            "optionally session_token and region.",
            profile_id=profile_id,
            credential_ref=credential_ref,
        ) from None
    return credentials
