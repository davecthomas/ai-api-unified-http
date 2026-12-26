# src/ai_api_unified_http/call_options.py

"""
The library's per-call options that a request may set.

The library takes them in one dict, `provider_options`: a few keys it reads
itself, and anything else, which it merges into the provider's request as
it is. The two are checked differently here.

**Routing.** `route`, `route_floor` and `route_ceiling` name a tier of the
router that `engine: "auto"` asks, and `pin` names one of its models. Only a
router removes these keys, so on any other client they would be sent to the
provider; they are refused there.

A pin must name a model the router is configured with. The library accepts
any model, builds a client for one it has not seen, and keeps it on the
router for good. This service shares one router between callers, so made-up
names would each add a client that is never dropped. A call that wants
another model names it with `engine` and `model`, which starts there and
falls back along the deployment's chain, as a pin does.

**Provider settings.** Everything else is an allow-list. Merged as it is, a
request could replace its own `messages`, `system` or `model` after the
personal-data filter and the model deny list had read the originals, name
another caller's stored response or sandbox (every caller shares the
provider keys), have the provider keep the conversation (`store`), or pick a
service tier that costs more than this service prices.
"""

from typing import Any, Final

from ai_api_unified import AiRouterCompletions
from ai_api_unified.completions.ai_fallback_completions import AIFallbackCandidate

DEFAULT_ROUTE: Final[str] = "default"

# Sampling and shape settings, by the names the providers give them. Each is
# a number, a flag, a string or a list of strings.
PROVIDER_SETTINGS: Final[frozenset[str]] = frozenset(
    {
        "frequency_penalty",
        "parallel_tool_calls",
        "presence_penalty",
        "seed",
        "stop",
        "stop_sequences",
        "top_k",
        "top_p",
        "truncation",
        "verbosity",
    }
)
# Settings that have a field of their own, for the message that refuses them.
_OWN_FIELDS: Final[dict[str, str]] = {
    "cache": "cache",
    "fallback": "fallback",
    "include_thinking": "include_thinking",
    "max_completion_tokens": "max_response_tokens",
    "max_output_tokens": "max_response_tokens",
    "max_tokens": "max_response_tokens",
    "model": "pin",
    "purpose": "purpose",
    "reasoning": "thinking",
    "reasoning_effort": "thinking",
    "retry_policy": "retry_policy",
    "route": "route",
    "route_ceiling": "route_ceiling",
    "route_floor": "route_floor",
    "temperature": "temperature",
    "thinking": "thinking",
    "thinking_config": "thinking",
    "thinking_level": "thinking",
    "tools": "tools",
}


class CallOptionError(ValueError):
    """Raised for an option the call cannot take. The caller can fix it."""


def checked_provider_settings(options: dict[str, Any] | None) -> dict[str, Any]:
    """The request's `provider_options`, once every one of them is allowed.

    Raises:
        CallOptionError: A name is not on the list, or its value is an
            object, which could carry more than the setting it is under.
    """
    for name, value in (options or {}).items():
        if name in _OWN_FIELDS:
            raise CallOptionError(
                f"provider_options cannot set {name!r}; use the request's "
                f"{_OWN_FIELDS[name]!r} field."
            )
        if name not in PROVIDER_SETTINGS:
            raise CallOptionError(
                f"provider_options cannot set {name!r}. It takes: "
                f"{', '.join(sorted(PROVIDER_SETTINGS))}."
            )
        listed: list[Any] = value if isinstance(value, list) else [value]
        allowed: tuple[type, ...] = (
            (str,) if isinstance(value, list) else (str, int, float, bool)
        )
        if not all(isinstance(item, allowed) for item in listed):
            raise CallOptionError(
                f"provider_options {name!r} takes a number, a flag, a string "
                "or a list of strings."
            )
    return dict(options or {})


def routing_options(client: Any, request: Any, *, streamed: bool) -> dict[str, Any]:
    """The library options for a request's `route`, floor, ceiling and `pin`.

    Args:
        client: The client that will answer, already chosen.
        request: The request; a field its model does not have is not set.
        streamed: Whether the answer is streamed as it is written. The
            library takes no pin on one.

    Returns:
        dict[str, Any]: The keys to add to the call's provider_options;
            empty when the request sets none of the four.

    Raises:
        CallOptionError: The client has no router, or a tier or model is not
            one of the router's.
    """
    asked: dict[str, str] = {
        name: value.strip()
        for name in ("route", "route_floor", "route_ceiling", "pin")
        if (value := getattr(request, name, None)) is not None
    }
    if not asked:
        return {}
    if not isinstance(client, AiRouterCompletions):
        raise CallOptionError(
            f"{', '.join(asked)}: only a request the router answers takes "
            "this. Send engine 'auto', on a deployment or a model profile "
            "with a router; to choose the model yourself, send engine and "
            "model."
        )
    pin: str | None = asked.pop("pin", None)
    options: dict[str, Any] = {
        name: _tier(client, name, value) for name, value in asked.items()
    }
    _check_bounds(client, options)
    if pin is not None:
        if options:
            raise CallOptionError(
                f"pin skips the router, so it cannot be sent with "
                f"{', '.join(options)}."
            )
        if streamed:
            raise CallOptionError(
                "pin cannot be used on a streamed answer; send engine and "
                "model instead, or leave out stream."
            )
        options["model"] = _pinned(client, pin)
    return options


def _tier(client: AiRouterCompletions, field: str, value: str) -> str:
    """A tier the router has, as it spells it."""
    name: str = value.lower()
    names: list[str] = [tier.name for tier in client.config.tiers]
    # A tier the model lists removed still resolves, to the one above it.
    known: list[str] = [*names, *client.config.pruned_tiers]
    if field == "route":
        known.append(DEFAULT_ROUTE)
    if name not in known:
        raise CallOptionError(
            f"{field} {value!r} is not a tier of this router. Its tiers, in "
            f"order: {', '.join(names)}"
            + (f"; or {DEFAULT_ROUTE!r}." if field == "route" else ".")
        )
    return name


def _check_bounds(client: AiRouterCompletions, options: dict[str, Any]) -> None:
    """Refuse a floor above the ceiling, which the library raises on."""
    config: Any = client.config
    positions: list[int | None] = [
        (
            config.tier_index(config.resolve_tier_name(options[name]) or "")
            if name in options
            else None
        )
        for name in ("route_floor", "route_ceiling")
    ]
    floor, ceiling = positions
    if floor is not None and ceiling is not None and floor > ceiling:
        raise CallOptionError(
            f"route_floor {options['route_floor']!r} is above route_ceiling "
            f"{options['route_ceiling']!r}."
        )


def _pinned(client: AiRouterCompletions, pin: str) -> str:
    """The configured model a pin names, as `engine:model`."""
    candidates: list[AIFallbackCandidate] = [
        *getattr(client.default_client, "candidates", []),
        *(candidate for tier in client.config.tiers for candidate in tier.candidates),
    ]
    for candidate in candidates:
        if candidate.model and pin in (
            candidate.model,
            f"{candidate.engine}:{candidate.model}",
        ):
            return f"{candidate.engine}:{candidate.model}"
    named: list[str] = sorted(
        {f"{one.engine}:{one.model}" for one in candidates if one.model}
    )
    raise CallOptionError(
        f"pin {pin!r} is not one of this router's models. They are: "
        f"{', '.join(named)}. For another model, send engine and model."
    )
