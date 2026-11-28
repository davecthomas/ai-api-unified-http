# src/ai_api_unified_http/secret_store.py

"""
Where a model profile's provider keys are read from.

A model profile (profiles.py) names each provider key by a `credential_ref`
and never holds the key. This module turns `(issuer, credential_ref)` into the
key, from one of two places:

- Google Secret Manager (`HTTP_SECRET_BACKEND=gcp`), for a deployment.
- A directory of files (`HTTP_SECRET_BACKEND=file`), for development and tests.

With `HTTP_SECRET_BACKEND` unset there is no backend, and a profile that
names a `credential_ref` cannot be registered or used. Nothing else in the
service changes: provider keys come from the environment, as they always
have.

The issuer is part of the secret's name. An API key's label is the issuer, so
one application can never name another's secret, whatever reference it sends:

- Secret Manager: the secret `<HTTP_SECRET_PREFIX><issuer>--<credential_ref>`
  in project `HTTP_SECRET_GCP_PROJECT`, version `latest`.
- Directory: the file `<HTTP_SECRET_DIR>/<issuer>/<credential_ref>`.

A reference is letters, digits, `.`, `_` and `-`, starts and ends with a
letter or digit, and holds no `--`, which keeps the joined Secret Manager
name unambiguous. Secret Manager ids do not allow `.`, so a reference used
with that backend must not contain one.

A key is held in this process's memory for `HTTP_SECRET_CACHE_SECONDS` and is
never written to a log, an error, a cache key or Redis. What identifies a key
elsewhere is its version: the Secret Manager version name, or the file's
modification time. A rotated key therefore has a new version, and every
client built with the old one stops being used once the cache entry ends.
"""

import asyncio
import base64
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Protocol

SECRET_BACKEND_ENV: Final[str] = "HTTP_SECRET_BACKEND"
SECRET_GCP_PROJECT_ENV: Final[str] = "HTTP_SECRET_GCP_PROJECT"
SECRET_PREFIX_ENV: Final[str] = "HTTP_SECRET_PREFIX"
SECRET_DIR_ENV: Final[str] = "HTTP_SECRET_DIR"
SECRET_CACHE_SECONDS_ENV: Final[str] = "HTTP_SECRET_CACHE_SECONDS"

BACKEND_GCP: Final[str] = "gcp"
BACKEND_FILE: Final[str] = "file"
DEFAULT_SECRET_PREFIX: Final[str] = "aiapi-"
DEFAULT_CACHE_SECONDS: Final[float] = 300.0

# The IAM role the service's account needs on the secrets it reads.
GCP_REQUIRED_ROLE: Final[str] = "roles/secretmanager.secretAccessor"
_GCP_SCOPE: Final[str] = "https://www.googleapis.com/auth/cloud-platform"
_GCP_ACCESS_URL: Final[str] = (
    "https://secretmanager.googleapis.com/v1/projects/{project}/secrets/"
    "{secret}/versions/latest:access"
)
_GCP_TIMEOUT_SECONDS: Final[float] = 5.0
_NAME_SEPARATOR: Final[str] = "--"

CREDENTIAL_REF_PATTERN: Final[str] = (
    r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,126}[A-Za-z0-9])?$"
)
_CREDENTIAL_REF: Final[re.Pattern[str]] = re.compile(CREDENTIAL_REF_PATTERN)
# An issuer is an API key's label. One that could not be part of a secret's
# name safely cannot use profiles at all.
_ISSUER: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_GCP_SECRET_ID: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_-]{1,255}$")

logger: Final[logging.Logger] = logging.getLogger(__name__)


class SecretStoreNotConfiguredError(RuntimeError):
    """No secret backend is configured, or its settings are incomplete. 503."""


class SecretStoreUnavailableError(RuntimeError):
    """The secret backend could not be reached or answered with an error. 503."""


class CredentialUnavailableError(RuntimeError):
    """A named key is missing, empty or unreadable. The caller's to fix: 424.

    The message names the reference and never a key.
    """

    def __init__(self, credential_ref: str, reason: str) -> None:
        super().__init__(
            f"The provider key named by credential_ref {credential_ref!r} "
            f"could not be read: {reason}."
        )
        self.credential_ref: str = credential_ref
        self.reason: str = reason


class InvalidCredentialRefError(ValueError):
    """A reference or issuer that cannot name a secret. 400."""


@dataclass(frozen=True)
class ResolvedSecret:
    """A key and the version that identifies it without revealing it."""

    key: str = field(repr=False)
    version: str


class SecretBackend(Protocol):
    """Reads one secret. Blocking; the resolver calls it off the event loop."""

    def read(self, issuer: str, credential_ref: str) -> ResolvedSecret:
        """Return the key, or raise one of this module's errors."""
        ...


def validate_credential_ref(credential_ref: str) -> str:
    """Return the reference, or refuse one that cannot name a secret."""
    if not _CREDENTIAL_REF.match(credential_ref) or _NAME_SEPARATOR in credential_ref:
        raise InvalidCredentialRefError(
            f"credential_ref {credential_ref[:64]!r} is not valid: use letters, "
            "digits, '.', '_' and '-', start and end with a letter or digit, "
            "and do not use '--'."
        )
    return credential_ref


def validate_issuer(issuer: str) -> str:
    """Return the issuer, or refuse a label that cannot be part of a secret name."""
    if not _ISSUER.match(issuer):
        raise InvalidCredentialRefError(
            "This API key's label cannot be used with model profiles: a label "
            "must be letters, digits, '.', '_' and '-'."
        )
    return issuer


class FileSecretBackend:
    """Keys as files: `<directory>/<issuer>/<credential_ref>`."""

    def __init__(self, directory: Path) -> None:
        self._directory: Path = directory

    def read(self, issuer: str, credential_ref: str) -> ResolvedSecret:
        path: Path = self._directory / issuer / credential_ref
        try:
            text: str = path.read_text(encoding="utf-8").strip()
            version: str = f"mtime-{path.stat().st_mtime_ns}"
        except FileNotFoundError as error:
            raise CredentialUnavailableError(
                credential_ref, "no such secret"
            ) from error
        except OSError as error:
            raise CredentialUnavailableError(
                credential_ref,
                f"the secret file is unreadable ({type(error).__name__})",
            ) from error
        if not text:
            raise CredentialUnavailableError(credential_ref, "the secret is empty")
        return ResolvedSecret(key=text, version=version)


class GcpSecretBackend:
    """Keys in Google Secret Manager, read with the service's own account.

    Uses Application Default Credentials (the VM's or the Cloud Run service's
    account) and the REST API, so no client library beyond google-auth is
    needed. The account needs `roles/secretmanager.secretAccessor` on the
    secrets, and a Compute Engine VM needs the `cloud-platform` access scope.
    """

    def __init__(self, project: str, prefix: str = DEFAULT_SECRET_PREFIX) -> None:
        self._project: str = project
        self._prefix: str = prefix
        self._session: Any = None
        self._lock: threading.Lock = threading.Lock()

    def secret_id(self, issuer: str, credential_ref: str) -> str:
        """The Secret Manager secret id for an issuer's reference."""
        secret_id: str = f"{self._prefix}{issuer}{_NAME_SEPARATOR}{credential_ref}"
        if not _GCP_SECRET_ID.match(secret_id):
            raise InvalidCredentialRefError(
                f"credential_ref {credential_ref[:64]!r} cannot name a Secret "
                "Manager secret: with this backend the API key's label and the "
                "reference may hold only letters, digits, '_' and '-'."
            )
        return secret_id

    def _authorized_session(self) -> Any:
        with self._lock:
            if self._session is None:
                import google.auth
                from google.auth.transport.requests import AuthorizedSession

                credentials, _ = google.auth.default(scopes=[_GCP_SCOPE])
                self._session = AuthorizedSession(credentials)
            return self._session

    def read(self, issuer: str, credential_ref: str) -> ResolvedSecret:
        secret_id: str = self.secret_id(issuer, credential_ref)
        url: str = _GCP_ACCESS_URL.format(project=self._project, secret=secret_id)
        try:
            response: Any = self._authorized_session().get(
                url, timeout=_GCP_TIMEOUT_SECONDS
            )
        except Exception as error:  # auth and transport failures both land here
            logger.error(
                "secret store unreachable reading %s: %s",
                secret_id,
                type(error).__name__,
            )
            raise SecretStoreUnavailableError(
                f"Secret Manager could not be reached ({type(error).__name__})."
            ) from error
        status: int = int(response.status_code)
        if status == 404:
            raise CredentialUnavailableError(credential_ref, "no such secret")
        if status == 403:
            raise CredentialUnavailableError(
                credential_ref,
                f"the service's account may not read it (needs {GCP_REQUIRED_ROLE})",
            )
        if status == 400:
            # A disabled or destroyed latest version answers FAILED_PRECONDITION.
            raise CredentialUnavailableError(
                credential_ref, "its latest version is disabled or destroyed"
            )
        if status != 200:
            logger.error("secret store answered %s reading %s", status, secret_id)
            raise SecretStoreUnavailableError(f"Secret Manager answered {status}.")
        try:
            body: dict[str, Any] = response.json()
            key: str = base64.b64decode(body["payload"]["data"]).decode("utf-8").strip()
            version: str = str(body["name"]).rsplit("/", 1)[-1]
        except Exception as error:  # a body that is not the API's
            raise SecretStoreUnavailableError(
                "Secret Manager returned a response the service could not read."
            ) from error
        if not key:
            raise CredentialUnavailableError(credential_ref, "the secret is empty")
        return ResolvedSecret(key=key, version=f"v{version}")


def cache_seconds() -> float:
    """How long a read key is kept in memory; 0 reads the backend every time."""
    raw: str = os.environ.get(SECRET_CACHE_SECONDS_ENV, "").strip()
    if not raw:
        return DEFAULT_CACHE_SECONDS
    try:
        return max(0.0, float(raw))
    except ValueError as error:
        raise SecretStoreNotConfiguredError(
            f"{SECRET_CACHE_SECONDS_ENV} must be a number of seconds."
        ) from error


class SecretResolver:
    """Maps `(issuer, credential_ref)` to a key, with a short in-memory cache."""

    def __init__(
        self, backend: SecretBackend, ttl_seconds: float | None = None
    ) -> None:
        self._backend: SecretBackend = backend
        self._ttl_seconds: float = (
            cache_seconds() if ttl_seconds is None else ttl_seconds
        )
        self._cache: dict[tuple[str, str], tuple[float, ResolvedSecret]] = {}
        self._lock: threading.Lock = threading.Lock()

    def _cached(self, key: tuple[str, str]) -> ResolvedSecret | None:
        with self._lock:
            entry: tuple[float, ResolvedSecret] | None = self._cache.get(key)
            if entry is None:
                return None
            if entry[0] <= time.monotonic():
                del self._cache[key]
                return None
            return entry[1]

    def forget(self, issuer: str, credential_ref: str) -> None:
        """Drop one cached key, so the next read goes to the backend."""
        with self._lock:
            self._cache.pop((issuer, credential_ref), None)

    async def resolve(
        self, issuer: str, credential_ref: str, *, fresh: bool = False
    ) -> ResolvedSecret:
        """Return the key for an issuer's reference.

        Args:
            issuer: The API key label the reference belongs to.
            credential_ref: The reference, as the profile names it.
            fresh: True to skip the cache, as registering a profile does.

        Raises:
            InvalidCredentialRefError: The reference or the issuer cannot name
                a secret.
            CredentialUnavailableError: The secret is missing, empty or
                unreadable.
            SecretStoreUnavailableError: The backend could not be reached.
        """
        validate_issuer(issuer)
        validate_credential_ref(credential_ref)
        cache_key: tuple[str, str] = (issuer, credential_ref)
        if not fresh:
            cached: ResolvedSecret | None = self._cached(cache_key)
            if cached is not None:
                return cached
        secret: ResolvedSecret = await asyncio.to_thread(
            self._backend.read, issuer, credential_ref
        )
        if self._ttl_seconds > 0:
            with self._lock:
                self._cache[cache_key] = (
                    time.monotonic() + self._ttl_seconds,
                    secret,
                )
        return secret


def backend_from_env() -> SecretBackend | None:
    """The configured backend, or None when `HTTP_SECRET_BACKEND` is unset.

    Raises:
        SecretStoreNotConfiguredError: The backend is named but a setting it
            needs is missing, or the name is unknown.
    """
    name: str = os.environ.get(SECRET_BACKEND_ENV, "").strip().lower()
    if not name:
        return None
    if name == BACKEND_GCP:
        project: str = os.environ.get(SECRET_GCP_PROJECT_ENV, "").strip()
        if not project:
            raise SecretStoreNotConfiguredError(
                f"{SECRET_BACKEND_ENV}=gcp needs {SECRET_GCP_PROJECT_ENV}."
            )
        return GcpSecretBackend(
            project, os.environ.get(SECRET_PREFIX_ENV, DEFAULT_SECRET_PREFIX)
        )
    if name == BACKEND_FILE:
        directory: str = os.environ.get(SECRET_DIR_ENV, "").strip()
        if not directory:
            raise SecretStoreNotConfiguredError(
                f"{SECRET_BACKEND_ENV}=file needs {SECRET_DIR_ENV}."
            )
        return FileSecretBackend(Path(directory))
    raise SecretStoreNotConfiguredError(
        f"{SECRET_BACKEND_ENV} must be '{BACKEND_GCP}' or '{BACKEND_FILE}'."
    )


_UNSET: Final[object] = object()


def secret_resolver(app: Any) -> SecretResolver | None:
    """The app's resolver, built from the environment on first use.

    Kept on `app.state`, as the run grant store is, so a test can put one
    there before the first request.
    """
    resolver: Any = getattr(app.state, "secret_resolver", _UNSET)
    if resolver is _UNSET:
        backend: SecretBackend | None = backend_from_env()
        resolver = SecretResolver(backend) if backend is not None else None
        app.state.secret_resolver = resolver
    return resolver


def require_secret_resolver(app: Any) -> SecretResolver:
    """The app's resolver, or the error that says none is configured."""
    resolver: SecretResolver | None = secret_resolver(app)
    if resolver is None:
        raise SecretStoreNotConfiguredError(
            "This deployment has no secret backend, so a model profile's keys "
            f"cannot be read. Set {SECRET_BACKEND_ENV}."
        )
    return resolver
