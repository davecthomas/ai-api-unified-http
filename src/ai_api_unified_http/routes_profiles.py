# src/ai_api_unified_http/routes_profiles.py

"""
Register, read and delete model profiles (see profiles.py).

These take an API key, and only an API key: the authenticator lets a grant
key open nothing but the conversation endpoint. An API key sees and changes
only the profiles registered under its own label; another key's profile
answers 404, as a missing one does.
"""

import json
from typing import Annotated, Any, Final

from fastapi import APIRouter, Body, HTTPException, Request

from .profiles import (
    ProfileDocument,
    ProfileStore,
    StoredProfile,
    canonical_profile,
    issuer_of,
    profile_store,
    provider_key,
    validate_profile_id,
)
from .schemas import ErrorResponse, ModelProfileDeleteResponse, ModelProfileResponse
from .secret_store import SecretResolver, require_secret_resolver

MODEL_PROFILES_PREFIX: Final[str] = "/v1/model-profiles"

router: APIRouter = APIRouter(prefix=MODEL_PROFILES_PREFIX, tags=["model-profiles"])

_ProfileBody = Annotated[
    dict[str, Any],
    Body(
        description=(
            "A models document in the library's models.json format. Name each "
            "provider key with providers.<name>.credential_ref; never put a "
            "key in it."
        )
    ),
]

_RESPONSES: Final[dict[int | str, dict[str, Any]]] = {
    400: {"model": ErrorResponse},
    401: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
    424: {"model": ErrorResponse},
    503: {"model": ErrorResponse},
}


def _store(request: Request) -> ProfileStore:
    store: ProfileStore | None = profile_store(request.app)
    if store is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model profiles are not enabled on this deployment. Set "
                "HTTP_REDIS_URL to a Redis the service can reach."
            ),
        )
    return store


def _response(
    stored: StoredProfile,
    *,
    created: bool = False,
    changed: bool = False,
    with_document: bool = False,
) -> ModelProfileResponse:
    document: dict[str, Any] = json.loads(stored.canonical_json)
    refs: dict[str, str] = {
        provider: settings["credential_ref"]
        for provider, settings in (document.get("providers") or {}).items()
        if isinstance(settings, dict) and settings.get("credential_ref")
    }
    return ModelProfileResponse(
        profile_id=stored.profile_id,
        content_hash=stored.content_hash,
        created=created,
        changed=changed,
        updated_at=stored.updated_at_iso(),
        credential_refs=refs,
        document=document if with_document else None,
    )


@router.put(
    "/{profile_id}",
    responses=_RESPONSES,
    summary="Register or replace a model profile",
)
async def put_model_profile(
    request: Request,
    profile_id: str,
    document: _ProfileBody,
) -> ModelProfileResponse:
    """Validate the document, check every key it names can be read, and store it.

    Idempotent: the same document again returns the same hash and changes
    nothing, so a caller can send its copy before every use. A document that
    names a `credential_ref` the secret store cannot read is refused here,
    with 424, rather than failing later in the middle of a run.
    """
    validate_profile_id(profile_id)
    issuer: str = issuer_of(request)
    store: ProfileStore = _store(request)
    profile: ProfileDocument = canonical_profile(document)
    if profile.credential_refs:
        resolver: SecretResolver = require_secret_resolver(request.app)
        for provider, credential_ref in profile.credential_refs.items():
            # Read past the cache: registering is when a caller expects a key
            # it just stored or rotated to be seen. An aws secret must also
            # parse as credentials.
            provider_key(
                provider,
                await resolver.resolve(issuer, credential_ref, fresh=True),
                profile_id=profile_id,
                credential_ref=credential_ref,
            )
    stored, created, changed = await store.put(issuer, profile_id, profile)
    return _response(stored, created=created, changed=changed)


@router.get(
    "/{profile_id}", responses=_RESPONSES, summary="A model profile and its document"
)
async def get_model_profile(request: Request, profile_id: str) -> ModelProfileResponse:
    validate_profile_id(profile_id)
    stored: StoredProfile | None = await _store(request).get(
        issuer_of(request), profile_id
    )
    if stored is None:
        raise HTTPException(status_code=404, detail=f"No model profile {profile_id!r}.")
    return _response(stored, with_document=True)


@router.delete("/{profile_id}", responses=_RESPONSES, summary="Delete a model profile")
async def delete_model_profile(
    request: Request, profile_id: str
) -> ModelProfileDeleteResponse:
    """Remove the profile. Deleting one that is gone answers 200 with deleted false.

    Run grants already issued with it keep working until they expire or are
    revoked: they hold the version they were issued with. Revoke a run's
    grant to stop the run.
    """
    validate_profile_id(profile_id)
    deleted: bool = await _store(request).delete(issuer_of(request), profile_id)
    return ModelProfileDeleteResponse(profile_id=profile_id, deleted=deleted)
