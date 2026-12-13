# src/ai_api_unified_http/builtin_tools.py

"""
Built-in tools: tools the provider runs for the model, such as web search.

A caller's own tool is a schema the caller runs. A built-in tool is one the
provider already has: the request names it, the provider runs it during the
call, and the model reads what it found before answering. Library 4.15.0
offers web search and web fetch on conversation and prompt calls, and lists
each model's in `capabilities.builtin_tools`.

This service passes a request's `builtin_tools` to the library after two
checks of its own:

- The deployment offers the kind. `HTTP_BUILTIN_TOOLS` lists the kinds a
  deployment offers, and unset offers none. They are off until a deployment
  turns them on: each search is billed on top of tokens, and what a tool
  reads from the web reaches the model without passing the input
  guardrails, so a page can carry instructions aimed at the model.
- The call is not a run grant's. A grant key belongs to a sandboxed run, and
  web fetch reads any URL the conversation names, which would make this
  service the sandbox's way out to the open web.

Whether the model has the kind is the library's check: a model without it
raises `AiProviderCapabilityUnsupportedError`, which errors.py maps to 400.
"""

import logging
import os
from decimal import Decimal
from typing import Any, Final

from ai_api_unified import AIBuiltinTool, AIBuiltinToolKind
from fastapi import HTTPException
from pydantic import ValidationError

from .schemas import BuiltinTool, WebSource

# Comma-separated kinds the deployment offers, e.g. "web_search,web_fetch".
BUILTIN_TOOLS_ENV: Final[str] = "HTTP_BUILTIN_TOOLS"

logger: Final[logging.Logger] = logging.getLogger(__name__)


def enabled_builtin_tools() -> frozenset[AIBuiltinToolKind]:
    """The built-in tool kinds this deployment offers; empty when unset.

    There is no "all": a kind the library adds later, such as code
    execution, stays off until a deployment names it.

    Raises:
        ValueError: The setting names a kind the library does not have.
            Startup calls this, so a misspelled kind stops the service
            instead of leaving the tool silently off.
    """
    raw: str = os.environ.get(BUILTIN_TOOLS_ENV, "")
    kinds: set[AIBuiltinToolKind] = set()
    for name in (part.strip().lower() for part in raw.split(",")):
        if not name:
            continue
        try:
            kinds.add(AIBuiltinToolKind(name))
        except ValueError:
            known: str = ", ".join(kind.value for kind in AIBuiltinToolKind)
            raise ValueError(
                f"{BUILTIN_TOOLS_ENV} names {name!r}, which is not a built-in "
                f"tool. Known: {known}."
            ) from None
    return frozenset(kinds)


def log_builtin_tools_config() -> None:
    """Check the setting and say at startup what the deployment offers.

    Raises:
        ValueError: The setting names an unknown kind.
    """
    kinds: frozenset[AIBuiltinToolKind] = enabled_builtin_tools()
    if kinds:
        logger.warning(
            "built-in tools: on (%s); the provider runs them, each search is "
            "billed, and what they read skips the input guardrails",
            ", ".join(sorted(kind.value for kind in kinds)),
        )
    else:
        logger.info("built-in tools: off (set %s to offer them)", BUILTIN_TOOLS_ENV)


def offered_kinds(capabilities: Any) -> list[str]:
    """The built-in tools a model has and the deployment offers, by name.

    In the model's own order. Empty when the deployment offers none, so a
    client that shows a tool selector only for a non-empty list needs no
    other signal.
    """
    enabled: frozenset[AIBuiltinToolKind] = enabled_builtin_tools()
    model_kinds: Any = getattr(capabilities, "builtin_tools", None)
    if not isinstance(model_kinds, (tuple, list)):
        return []
    return [kind.value for kind in model_kinds if kind in enabled]


def offered_options(capabilities: Any) -> list[str]:
    """What the model's built-in tools accept beyond the kind, by name.

    Empty when the model offers no built-in tool on this deployment, where
    an option has nothing to apply to.
    """
    if not offered_kinds(capabilities):
        return []
    options: Any = getattr(capabilities, "builtin_tool_options", None)
    if not isinstance(options, (tuple, list)):
        return []
    return [option.value for option in options]


def requested_builtin_tools(
    entries: list[str | BuiltinTool] | None, grant: Any = None
) -> tuple[AIBuiltinTool, ...] | None:
    """A request's built-in tools as the library's, once this service allows them.

    Args:
        entries: The request's `builtin_tools`: kind names or tool objects.
        grant: The run grant the call is made under, or None.

    Returns:
        tuple[AIBuiltinTool, ...] | None: The tools, or None when the request
            offers none.

    Raises:
        HTTPException: 403 on a run grant's call; 400 for a kind the
            deployment does not offer, a kind listed twice, or an option the
            library refuses (a domain with a scheme, both domain lists).
    """
    if not entries:
        return None
    if grant is not None:
        raise HTTPException(
            status_code=403,
            detail=(
                "A run grant's turns cannot use built-in tools: web fetch "
                "would reach any URL the run names, from outside its sandbox."
            ),
        )
    enabled: frozenset[AIBuiltinToolKind] = enabled_builtin_tools()
    tools: list[AIBuiltinTool] = []
    seen: set[AIBuiltinToolKind] = set()
    for entry in entries:
        tool: AIBuiltinTool = _library_tool(entry)
        if tool.kind not in enabled:
            offered: str = ", ".join(sorted(kind.value for kind in enabled)) or "none"
            raise HTTPException(
                status_code=400,
                detail=(
                    f"This deployment does not offer the built-in tool "
                    f"{tool.kind.value!r}. It offers: {offered}."
                ),
            )
        if tool.kind in seen:
            raise HTTPException(
                status_code=400,
                detail=f"builtin_tools lists {tool.kind.value!r} twice.",
            )
        seen.add(tool.kind)
        tools.append(tool)
    return tuple(tools)


def _library_tool(entry: str | BuiltinTool) -> AIBuiltinTool:
    """One request entry as the library's tool; its validators are the rules.

    Raises:
        HTTPException: 400 with the library's reason.
    """
    try:
        if isinstance(entry, str):
            return AIBuiltinTool(kind=AIBuiltinToolKind(entry))
        return AIBuiltinTool(**entry.model_dump(exclude_none=True))
    except ValidationError as error:
        reason: str = "; ".join(
            str(detail.get("msg", "")).removeprefix("Value error, ")
            for detail in error.errors()
        )
        raise HTTPException(
            status_code=400, detail=f"builtin_tools: {reason}"
        ) from error


def builtin_tool_fields(result: Any) -> dict[str, Any]:
    """The response fields that say what a call's built-in tools did.

    Args:
        result: The library's turn or prompt result. A test double without
            the fields reads as a call that used none.

    Returns:
        dict[str, Any]: `builtin_tool_uses`, `sources`, and
            `builtin_tool_usd`, the fee of the answering call's uses.
    """
    uses: Any = getattr(result, "builtin_tool_uses", None)
    sources: Any = getattr(result, "sources", None)
    return {
        "builtin_tool_uses": dict(uses) if isinstance(uses, dict) else {},
        "sources": [
            WebSource(url=source.url, title=source.title)
            for source in (sources if isinstance(sources, list) else [])
        ],
        "builtin_tool_usd": _answer_fee(result),
    }


def _answer_fee(result: Any) -> str | None:
    """The built-in tool fee of the calls that produced the answer.

    Read from the request's cost report. A paused Claude turn is resumed as
    further calls on the same model, and the report marks only the last one
    served, while the turn's uses and tokens add up all of them. So the fee
    is summed over the served call and the unbroken run of successful calls
    on its model just before it. An earlier failed attempt, another model's
    attempt, or the router's classifier ends the run.

    Returns:
        str | None: The fee, or None when no tool ran or a call that ran one
            has no price on record.
    """
    report: Any = getattr(result, "cost", None)
    calls: Any = getattr(report, "calls", None)
    if not isinstance(calls, list):
        return None
    index: int | None = next(
        (
            n
            for n in range(len(calls) - 1, -1, -1)
            if getattr(calls[n], "served", False)
        ),
        None,
    )
    if index is None:
        return None
    served: Any = calls[index]
    fees: list[Any] = []
    for item in reversed(calls[: index + 1]):
        if item is not served and (
            item.outcome != served.outcome
            or item.role != served.role
            or item.provider_engine != served.provider_engine
            or item.model != served.model
        ):
            break
        if item.builtin_tool_uses:
            fees.append(item.builtin_tool_usd)
    if not fees or any(fee is None for fee in fees):
        return None
    return str(sum(fees, Decimal(0)))


def with_builtin_fee(usd_cost: str | None, fields: dict[str, Any]) -> str | None:
    """A call's token cost with its built-in tool fee added.

    `usd_cost` is priced here from token usage, and a search is billed on
    top of tokens, so the fee is added. When a tool ran and its fee has no
    price on record (Amazon Nova's), the call's cost is unknown, and it
    reads null like any other unpriced call.
    """
    if not fields["builtin_tool_uses"] or usd_cost is None:
        return usd_cost
    fee: str | None = fields["builtin_tool_usd"]
    if fee is None:
        return None
    return str(Decimal(usd_cost) + Decimal(fee))
