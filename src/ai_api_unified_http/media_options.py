# src/ai_api_unified_http/media_options.py

"""
An image or video request as the engine's own properties object.

The library has a properties class every engine takes, and one per engine
with the settings only it has. This builds the engine's own, so its settings
can be used, and a value it refuses is a 400 on the request rather than a
video job that fails after it was accepted.

Two settings are not offered. `output_gcs_uri` names a bucket the provider
writes to, and Veo's `source_video` is read from one: Google's engine takes
no bytes for it, only a `gs://` address. Both are reached with this service's
cloud identity, so a caller could use any bucket that identity can. The
settings only Nova and Sora have are not offered either: AWS and OpenAI have
retired every one of those models.
"""

import inspect
import sys
from typing import Any

from ai_api_unified import AIBaseImageProperties, AIBaseVideoProperties
from pydantic import BaseModel, ValidationError


class MediaOptionError(ValueError):
    """Raised for a setting the engine does not take. The caller can fix it."""


def image_properties(
    client: Any, common: dict[str, Any], own: dict[str, Any]
) -> AIBaseImageProperties:
    """An image request's properties.

    Args:
        client: The image client that will run it.
        common: The settings every engine takes, None included: the engines
            read an unset size as "you choose".
        own: Settings only some engines have; None is not set.

    Raises:
        MediaOptionError: The engine lacks a setting or refuses a value.
    """
    given: dict[str, Any] = _given(own)
    if not given:
        # The engine makes its own from this, with its own defaults.
        return AIBaseImageProperties(**common)
    return _build(client, AIBaseImageProperties, common, given)


def video_properties(client: Any, settings: dict[str, Any]) -> AIBaseVideoProperties:
    """A video request's properties, from the settings it gave.

    A setting left out is not passed, so the deployment's own default
    applies. Passed as None it would count as chosen.

    Raises:
        MediaOptionError: The engine lacks a setting or refuses a value.
    """
    return _build(client, AIBaseVideoProperties, {}, _given(settings))


def _given(settings: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in settings.items() if value is not None}


def _properties_class(client: Any, base: type[BaseModel]) -> type[BaseModel]:
    """The properties class of the client's own engine, else `base`.

    An engine defines it in the module that defines the engine, so a new
    engine's is found with no change here.
    """
    for engine_class in type(client).__mro__:
        module: Any = sys.modules.get(engine_class.__module__)
        for value in list(vars(module).values()) if module is not None else ():
            if (
                inspect.isclass(value)
                and issubclass(value, base)
                and value is not base
                and value.__module__ == engine_class.__module__
            ):
                return value
    return base


def _build(
    client: Any,
    base: type[BaseModel],
    common: dict[str, Any],
    given: dict[str, Any],
) -> Any:
    chosen: type[BaseModel] = _properties_class(client, base)
    unknown: list[str] = [name for name in given if name not in chosen.model_fields]
    if unknown:
        raise MediaOptionError(
            f"This engine does not take {', '.join(unknown)}. Leave it out, or "
            "use an engine that does."
        )
    try:
        return chosen(**common, **given)
    except ValidationError as error:
        # The messages alone: the error's own text quotes the input, which
        # can be an image.
        raise MediaOptionError(
            " ".join(
                str(item["msg"]).removeprefix("Value error, ")
                for item in error.errors(include_input=False, include_url=False)
            )
        ) from error
