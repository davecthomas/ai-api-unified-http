# src/ai_api_unified_http/settings.py

"""
Every HTTP_* setting this service reads, checked once at startup.

Each module reads its own settings from the environment where it uses them.
Those readers replace a malformed number with its default, some with a log
line and some without, and read any unrecognized flag value as false. So a
typo turned a limit off or left a flag unset, and nothing stopped the
deploy: `HTTP_RATE_LIMIT=6O` ran with the default limit, and
`HTTP_AUTH_DISABLED=on` left authentication on.

`verify_settings` runs before anything else reads them, the env file's
values included, and stops the service on a value of the wrong kind:

- a number that is not one, or is negative
- a flag other than 1, true, yes, 0, false or no (any case)
- a choice outside its list
- a JSON setting that is not a JSON object

It warns about an HTTP_* name it does not know, naming the closest one, since
a misspelled name is simply never read. A text setting (a path, a URL, a key
list) is not checked here: the module that reads it checks what it needs.

SETTINGS must list every HTTP_* name the service reads;
tests/test_settings.py fails when a name in the source is missing here.
Values are never echoed in a message for a setting that can hold a secret.
"""

import difflib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal

SettingKind = Literal["integer", "number", "flag", "choice", "json_object", "text"]

# The flag values the readers understand. Any other value used to read as
# false.
FLAG_VALUES: Final[frozenset[str]] = frozenset({"1", "true", "yes", "0", "false", "no"})

# HTTP_* names other software sets in the same environment: the proxy
# setting HTTP clients honor.
FOREIGN_NAMES: Final[frozenset[str]] = frozenset({"HTTP_PROXY"})


@dataclass(frozen=True)
class Setting:
    """One HTTP_* setting.

    Attributes:
        name: The environment variable.
        kind: What its value must be.
        choices: For a choice, the accepted values (compared in lower case).
        secret: Whether its value may be secret and is never echoed.
    """

    name: str
    kind: SettingKind
    choices: tuple[str, ...] = ()
    secret: bool = False


SETTINGS: Final[tuple[Setting, ...]] = (
    Setting("HTTP_ADMIN_KEYS", "text", secret=True),
    Setting("HTTP_API_KEYS", "text", secret=True),
    Setting("HTTP_ARTIFACT_DIR", "text"),
    Setting("HTTP_ARTIFACT_TTL_SECONDS", "integer"),
    Setting("HTTP_AUTH_DISABLED", "flag"),
    Setting("HTTP_CLIENT_IP_FROM_XFF", "flag"),
    Setting("HTTP_CORS_ORIGINS", "text"),
    Setting("HTTP_COST_LOG_PATH", "text"),
    Setting("HTTP_COST_ROLLUP_RETENTION_DAYS", "integer"),
    Setting("HTTP_COST_TOPIC", "text"),
    Setting("HTTP_ENV_FILE", "text"),
    Setting("HTTP_FILE_SEARCH_STORES", "json_object", secret=True),
    Setting("HTTP_MAX_MEDIA_REQUEST_BYTES", "integer"),
    Setting("HTTP_MAX_REQUEST_BYTES", "integer"),
    Setting("HTTP_MCP_SERVERS", "json_object", secret=True),
    Setting("HTTP_PROFILE_POOL_MAX", "integer"),
    Setting("HTTP_RATE_LIMIT", "integer"),
    Setting("HTTP_RATE_LIMIT_WINDOW_SECONDS", "integer"),
    Setting("HTTP_REDIS_PREFIX", "text"),
    Setting("HTTP_REDIS_URL", "text", secret=True),
    Setting("HTTP_SECRET_BACKEND", "choice", choices=("gcp", "file")),
    Setting("HTTP_SECRET_CACHE_SECONDS", "number"),
    Setting("HTTP_SECRET_DIR", "text"),
    Setting("HTTP_SECRET_GCP_PROJECT", "text"),
    Setting("HTTP_SECRET_PREFIX", "text"),
    Setting("HTTP_SPEECH_TO_SPEECH_MAX_SECONDS", "integer"),
    Setting("HTTP_SPEECH_TO_SPEECH_MAX_SESSIONS", "integer"),
    Setting("HTTP_USER_TOKEN_SECRETS", "text", secret=True),
)

SETTING_NAMES: Final[frozenset[str]] = frozenset(setting.name for setting in SETTINGS)


class InvalidSettingsError(ValueError):
    """Raised at startup when an HTTP_* setting holds a value of the wrong kind."""


def _problem(setting: Setting, value: str) -> str | None:
    """What is wrong with a set value, or None when it is the right kind."""
    if setting.kind == "integer":
        try:
            parsed: int = int(value)
        except ValueError:
            return "must be a whole number"
        return "must not be negative" if parsed < 0 else None
    if setting.kind == "number":
        try:
            number: float = float(value)
        except ValueError:
            return "must be a number"
        return "must not be negative" if number < 0 else None
    if setting.kind == "flag":
        if value.lower() in FLAG_VALUES:
            return None
        return "must be one of 1, true, yes, 0, false, no"
    if setting.kind == "choice":
        if value.lower() in setting.choices:
            return None
        return f"must be one of {', '.join(setting.choices)}"
    if setting.kind == "json_object":
        try:
            parsed_json: object = json.loads(value)
        except json.JSONDecodeError as error:
            return f"is not valid JSON ({error.msg})"
        return None if isinstance(parsed_json, dict) else "must be a JSON object"
    return None


def unknown_setting_names(environ: Mapping[str, str]) -> list[str]:
    """HTTP_* names set in the environment that this service never reads.

    Args:
        environ: The environment to look at.

    Returns:
        list[str]: The names, sorted.
    """
    return sorted(
        name
        for name in environ
        if name.startswith("HTTP_")
        and name not in SETTING_NAMES
        and name not in FOREIGN_NAMES
    )


def verify_settings(environ: Mapping[str, str] | None = None) -> list[str]:
    """Check every HTTP_* setting, refusing a value of the wrong kind.

    Args:
        environ: The environment to check; the process environment when None.

    Returns:
        list[str]: One warning per unknown HTTP_* name, also logged.

    Raises:
        InvalidSettingsError: A setting holds a value of the wrong kind. The
            message names every such setting.
    """
    import logging

    env: Mapping[str, str] = os.environ if environ is None else environ
    problems: list[str] = []
    for setting in SETTINGS:
        value: str = env.get(setting.name, "").strip()
        if not value:
            continue
        problem: str | None = _problem(setting, value)
        if problem is None:
            continue
        shown: str = "" if setting.secret else f"={value!r}"
        problems.append(f"{setting.name}{shown} {problem}")
    warnings: list[str] = []
    for name in unknown_setting_names(env):
        close: list[str] = difflib.get_close_matches(name, SETTING_NAMES, n=1)
        hint: str = f"; did you mean {close[0]}?" if close else ""
        warnings.append(f"{name} is not a setting this service reads{hint}")
    logger: logging.Logger = logging.getLogger(__name__)
    for warning in warnings:
        logger.warning("%s", warning)
    if problems:
        raise InvalidSettingsError(
            "Invalid settings, so the service will not start: "
            + "; ".join(problems)
            + "."
        )
    return warnings
