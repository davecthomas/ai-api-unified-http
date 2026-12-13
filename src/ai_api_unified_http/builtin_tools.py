# src/ai_api_unified_http/builtin_tools.py

"""
Built-in tools: tools the provider has for the model, such as web search.

A caller's own tool is a schema the caller runs. A built-in tool is one the
provider already has. Most run at the provider during the call (web search,
code execution, image generation) and the turn reports what they did. A few
are run by the caller (shell, text_editor, apply_patch, memory): the turn
returns them as tool calls marked with `builtin_tool`, and the caller answers
them like any other tool call. This service never runs one itself.

Which tools a deployment allows is the library's `completions.builtin_tools`
policy in models.json. The stock file denies them all (`"deny": ["*"]`), so
they stay off until a deployment opens them: uses are billed on top of
tokens, and what a tool reads from the web reaches the model without passing
the input guardrails. The library drops a denied kind from a model's
`capabilities.builtin_tool_specs` and refuses it on a call with
`AiBuiltinToolDeniedError`, which errors.py maps to 403.

This module adds the checks that are the service's own:

- A run grant's turn takes none. A grant key belongs to a sandboxed run, and
  web fetch reads any URL the conversation names, which would make this
  service the sandbox's way out to the open web.
- A model profile's document replaces the deployment's, policy included, so
  the deployment's policy is checked here too: a caller's document can
  narrow it, never widen it.
- An MCP server or a file store is named by the deployment, never by the
  caller (`HTTP_MCP_SERVERS`, `HTTP_FILE_SEARCH_STORES`). A caller picks one
  by name and the service fills in its address, credentials or ids. Taking
  them from a caller would let one tenant read another's store under the
  shared provider key, or point the provider at any server.
- An option must be one the model's spec lists. The library sends an
  unlisted option to the provider unchanged; the service does not, since an
  unlisted field (an MCP tool's `headers`, say) can name a resource the
  checks above would not see. Options that name a provider sandbox
  (code_execution's `container`, shell's `environment`) are refused too:
  the provider key is shared, so another caller's sandbox id would reach its
  files. sandbox_ids.py guards the one a Claude turn carries in history.
- A call is checked against the one model that serves it. A model
  profile's call that offers built-in tools, and any call whose tools set
  `options`, `server` or `store`, runs on its first model with no fallback
  (pins_first_model), and is refused with no named engine (`auto`) to check.
- The advisor consults the model its `model` option names, so a user token's
  model list applies to that model too.
- A completion has no turn for the caller to answer a tool call on, so it
  refuses a tool the caller would have to run.
"""

import base64
import json
import logging
import os
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Final

from ai_api_unified import (
    AIBuiltinTool,
    AiBuiltinToolDeniedError,
    AIBuiltinToolPolicy,
    AIBuiltinToolSpec,
    AiFallbackCompletions,
)
from ai_api_unified.builtin_tools import (
    FROZENSET_POLICY_ENGINES,
    normalize_builtin_tools,
)
from fastapi import HTTPException
from pydantic import ValidationError

from .errors import has_own_handler
from .sandbox_ids import sandbox_ids_kept
from .schemas import (
    BUILTIN_TOOL_RESOURCE_PATTERN,
    BuiltinTool,
    BuiltinToolCall,
    BuiltinToolFile,
    BuiltinToolOptionSpec,
    BuiltinToolSpec,
    WebSource,
)

# JSON object: MCP server name -> {"url", "authorization_env", "allowed_tools"}.
MCP_SERVERS_ENV: Final[str] = "HTTP_MCP_SERVERS"
# JSON object: file store name -> {engine: [provider store ids]}.
FILE_SEARCH_STORES_ENV: Final[str] = "HTTP_FILE_SEARCH_STORES"

KIND_MCP: Final[str] = "mcp"
KIND_ADVISOR: Final[str] = "advisor"
KIND_FILE_SEARCH: Final[str] = "file_search"
RUNS_ON_CALLER: Final[str] = "caller"
# Kinds that run on the caller by default on every engine that has them
# (library 4.15.0). Only options move one to the provider (OpenAI's shell
# with an `environment`), and options keep a call on its first model.
_CALLER_RUN_KINDS: Final[frozenset[str]] = frozenset(
    {"shell", "text_editor", "memory", "apply_patch"}
)
ENGINE_GEMINI: Final[str] = "google-gemini"

# Options that name a resource. The service fills them from its settings and
# never takes them from a caller, and /v1/models does not list them.
_RESOURCE_OPTIONS: Final[dict[str, frozenset[str]]] = {
    KIND_MCP: frozenset({"server_label", "server_url", "authorization"}),
    KIND_FILE_SEARCH: frozenset({"vector_store_ids", "file_search_store_names"}),
}
# Options that name a provider sandbox. Every caller shares the provider key,
# so a caller naming another's sandbox would reach its files. Not taken, and
# not listed: without one the provider opens a fresh sandbox.
_SANDBOX_OPTIONS: Final[dict[str, frozenset[str]]] = {
    "code_execution": frozenset({"container"}),
    "shell": frozenset({"environment"}),
}
# Kinds whose sandbox id the provider needs in history to replay a turn. The
# service lets that id out only sealed for its caller (sandbox_ids.py), so on
# a deployment with no signing key these are refused.
_SEALED_SANDBOX_KINDS: Final[dict[str, frozenset[str]]] = {
    "openai-responses": frozenset({"code_execution"}),
}
_ANY_SEALED_KIND: Final[frozenset[str]] = frozenset().union(
    *_SEALED_SANDBOX_KINDS.values()
)
# Never an option: the provider's tool type is the library's to set.
_NEVER_OPTIONS: Final[frozenset[str]] = frozenset({"type"})
# Options that are fields of a request entry rather than keys of `options`.
_TYPED_OPTIONS: Final[frozenset[str]] = frozenset(
    {"max_uses", "allowed_domains", "blocked_domains"}
)
_MCP_SERVER_FIELDS: Final[frozenset[str]] = frozenset(
    {"url", "authorization_env", "allowed_tools"}
)
_NAME_RE: Final[re.Pattern[str]] = re.compile(BUILTIN_TOOL_RESOURCE_PATTERN)

logger: Final[logging.Logger] = logging.getLogger(__name__)


@dataclass(frozen=True)
class McpServer:
    """An MCP server this deployment names for callers to pick."""

    name: str
    url: str
    authorization_env: str | None
    allowed_tools: tuple[str, ...] | None

    def options(self) -> dict[str, Any]:
        """The options that point the provider at the server."""
        options: dict[str, Any] = {"server_label": self.name, "server_url": self.url}
        if self.authorization_env:
            options["authorization"] = os.environ[self.authorization_env]
        return options


def _settings_object(env: str) -> dict[str, Any]:
    """A setting holding a JSON object; empty when unset.

    Raises:
        ValueError: The setting is not a JSON object.
    """
    raw: str = os.environ.get(env, "").strip()
    if not raw:
        return {}
    try:
        value: Any = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"{env} is not valid JSON: {error.msg}.") from None
    if isinstance(value, dict):
        return value
    raise ValueError(f"{env} must be a JSON object keyed by name.")


def _checked_name(env: str, name: str) -> str:
    """A configured server or store name, checked against the request pattern.

    A JSON object's keys are always strings, so only the pattern is checked.

    Raises:
        ValueError: The name could not be sent in a request.
    """
    if not _NAME_RE.match(name):
        raise ValueError(
            f"{env} names {name!r}; a name is letters, digits, '_' or '-', "
            "at most 64 characters."
        )
    return name


def _string_list(value: Any) -> bool:
    """True for a non-empty list of non-empty strings."""
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, str) and item for item in value)
    )


def mcp_servers() -> dict[str, McpServer]:
    """The MCP servers this deployment names, by name.

    Raises:
        ValueError: The setting is malformed, a URL is not https, or the
            variable holding a server's token is unset. Startup calls this,
            so a broken setting stops the service instead of failing calls.
    """
    servers: dict[str, McpServer] = {}
    for name, entry in _settings_object(MCP_SERVERS_ENV).items():
        _checked_name(MCP_SERVERS_ENV, name)
        if not isinstance(entry, dict) or set(entry) - _MCP_SERVER_FIELDS:
            raise ValueError(
                f"{MCP_SERVERS_ENV}[{name!r}] takes url, authorization_env and "
                "allowed_tools."
            )
        url: Any = entry.get("url")
        if not isinstance(url, str) or not url.startswith("https://"):
            raise ValueError(f"{MCP_SERVERS_ENV}[{name!r}].url must be an https URL.")
        token_env: Any = entry.get("authorization_env")
        if token_env is not None and (
            not isinstance(token_env, str) or not os.environ.get(token_env)
        ):
            raise ValueError(
                f"{MCP_SERVERS_ENV}[{name!r}].authorization_env names "
                f"{token_env!r}, which is not set."
            )
        tools: Any = entry.get("allowed_tools")
        if tools is not None and not _string_list(tools):
            raise ValueError(
                f"{MCP_SERVERS_ENV}[{name!r}].allowed_tools must be a non-empty "
                "list of tool names; leave it out to allow every tool."
            )
        servers[name] = McpServer(
            name=name,
            url=url,
            authorization_env=token_env,
            allowed_tools=tuple(tools) if tools is not None else None,
        )
    return servers


def file_search_stores() -> dict[str, dict[str, tuple[str, ...]]]:
    """The file stores this deployment names: name -> engine -> store ids.

    Engines are the library's policy names: openai-responses takes vector
    store ids, google-gemini file search store names.

    Raises:
        ValueError: The setting is malformed or names an unknown engine.
    """
    stores: dict[str, dict[str, tuple[str, ...]]] = {}
    for name, entry in _settings_object(FILE_SEARCH_STORES_ENV).items():
        _checked_name(FILE_SEARCH_STORES_ENV, name)
        if not isinstance(entry, dict) or not entry:
            raise ValueError(
                f"{FILE_SEARCH_STORES_ENV}[{name!r}] maps an engine to its store ids."
            )
        by_engine: dict[str, tuple[str, ...]] = {}
        for engine, ids in entry.items():
            if engine not in FROZENSET_POLICY_ENGINES:
                raise ValueError(
                    f"{FILE_SEARCH_STORES_ENV}[{name!r}] names engine {engine!r}. "
                    f"Engines: {', '.join(sorted(FROZENSET_POLICY_ENGINES))}."
                )
            if not _string_list(ids):
                raise ValueError(
                    f"{FILE_SEARCH_STORES_ENV}[{name!r}][{engine!r}] must be a "
                    "non-empty list of store ids."
                )
            by_engine[engine] = tuple(ids)
        stores[name] = by_engine
    return stores


def file_search_store_names(engine: str | None) -> list[str]:
    """The file stores this deployment names for an engine."""
    return sorted(
        name for name, by_engine in file_search_stores().items() if engine in by_engine
    )


# What a deployment allows when its models.json sets no policy: no tool.
_DENY_ALL: Final[AIBuiltinToolPolicy] = AIBuiltinToolPolicy(deny=["*"])
_NO_POLICY: Final[str] = "models.json sets no completions.builtin_tools"


def _deployment_section() -> AIBuiltinToolPolicy | None:
    """The deployment's `completions.builtin_tools`, or None without one.

    None too when models.json is unset or cannot be read.
    """
    from .clients import deployment_models_config

    config: Any = deployment_models_config()
    completions: Any = getattr(config, "completions", None)
    section: Any = getattr(completions, "builtin_tools", None)
    return section if isinstance(section, AIBuiltinToolPolicy) else None


def deployment_policy() -> AIBuiltinToolPolicy:
    """The deployment's built-in tool policy, from its models.json.

    The library reads a missing section as allowing every tool. The service
    reads it, and a models.json that is unset or cannot be read, as allowing
    none: tools are billed and what they read skips the input guardrails, so
    they stay off until a deployment opens them.
    """
    section: AIBuiltinToolPolicy | None = _deployment_section()
    return _DENY_ALL if section is None else section


def log_builtin_tools_config() -> None:
    """Check the settings and say at startup what the deployment allows.

    Raises:
        ValueError: An MCP server or file store setting is malformed.
    """
    servers: dict[str, McpServer] = mcp_servers()
    stores: dict[str, dict[str, tuple[str, ...]]] = file_search_stores()
    policy: AIBuiltinToolPolicy = deployment_policy()
    if _deployment_section() is None:
        logger.info("built-in tools: none allowed (%s)", _NO_POLICY)
    elif "*:*" in policy.deny:
        logger.info(
            "built-in tools: none allowed (completions.builtin_tools denies '*')"
        )
    else:
        logger.warning(
            "built-in tools: allowed by completions.builtin_tools (allow=%s, "
            "deny=%s); uses are billed, and what they read skips the input "
            "guardrails",
            ",".join(policy.allow) or "all",
            ",".join(policy.deny) or "none",
        )
    if servers:
        logger.info("built-in tools: MCP servers %s", ", ".join(sorted(servers)))
    if stores:
        logger.info("built-in tools: file stores %s", ", ".join(sorted(stores)))


def _serving(client: Any) -> Any:
    """The client that serves first: a fallback chain's primary, or itself."""
    if isinstance(client, AiFallbackCompletions):
        return client.primary
    return client


def tool_engine(client: Any) -> str | None:
    """The library's engine name for a client's built-in tools, or None."""
    adapter: Any = getattr(_serving(client), "TOOL_ADAPTER", None)
    engine: Any = getattr(adapter, "STR_ENGINE", None)
    return engine if isinstance(engine, str) else None


def model_specs(client: Any) -> dict[str, AIBuiltinToolSpec]:
    """The built-in tools a client's model has and its policy allows."""
    capabilities: Any = getattr(client, "capabilities", None)
    specs: Any = getattr(capabilities, "builtin_tool_specs", None)
    if not isinstance(specs, dict):
        return {}
    return {
        kind: spec
        for kind, spec in specs.items()
        if isinstance(spec, AIBuiltinToolSpec)
    }


def pins_first_model(entries: list[str | BuiltinTool] | None, *, profile: bool) -> bool:
    """Whether a call's built-in tools keep it on its first model.

    The service checks a call against the model that serves it: the
    deployment's policy on a model profile's call, and each tool's options,
    MCP server and file store everywhere, and without a signing key the
    kinds whose sandbox must be sealed. A fallback chain could move the call
    to another model, even another engine, that was not checked, and the
    library sends an option that model's spec does not list on to the
    provider unchanged. So such a call runs with no fallback.

    Args:
        entries: The request's `builtin_tools`.
        profile: True when the call runs under a model profile.

    Returns:
        bool: True when the call must not fall back.
    """
    if not entries:
        return False
    if profile:
        return True
    if not sandbox_ids_kept() and any(
        _kind_of(entry) in _ANY_SEALED_KIND for entry in entries
    ):
        # The check that refuses it without a signing key needs the engine.
        return True
    return any(
        isinstance(entry, BuiltinTool)
        and bool(entry.options or entry.server or entry.store)
        for entry in entries
    )


def _kind_of(entry: str | BuiltinTool) -> str:
    """An entry's kind name."""
    return entry if isinstance(entry, str) else entry.kind


def refuse_on_grant(entries: list[str | BuiltinTool] | None, grant: Any) -> None:
    """Refuse built-in tools on a run grant's turn, before anything is spent.

    Raises:
        HTTPException: 403.
    """
    if entries and grant is not None:
        raise HTTPException(
            status_code=403,
            detail=(
                "A run grant's turns cannot use built-in tools: web fetch "
                "would reach any URL the run names, from outside its sandbox."
            ),
        )


def _bad(detail: str) -> HTTPException:
    """A 400 for a request's built-in tools."""
    return HTTPException(status_code=400, detail=f"builtin_tools: {detail}")


def requested_builtin_tools(
    entries: list[str | BuiltinTool] | None,
    client: Any,
    *,
    profile: bool,
    one_shot: bool,
    token: Any = None,
) -> tuple[AIBuiltinTool, ...] | None:
    """A request's built-in tools as the library's, once this service allows them.

    The library then checks the policy of the document the client was built
    from, the model, and the options' values.

    Args:
        entries: The request's `builtin_tools`: kind names or tool objects.
        client: The pooled client that will serve the call.
        profile: True when the client was built from a model profile's
            document, whose policy is not the deployment's.
        one_shot: True for a completion, which has no turn for a tool call
            the caller must answer.
        token: The request's user token, whose model list the advisor's
            model must be on; None without one.

    Returns:
        tuple[AIBuiltinTool, ...] | None: The tools, or None for none.

    Raises:
        AiBuiltinToolDeniedError: On a profile call, the deployment's policy
            denies a tool, by its kind or the provider's name. Mapped to 403.
        HTTPException: 400 for a kind listed twice, an option the model's
            spec does not list or that names a resource, an MCP server or
            file store this deployment does not name, a tool the caller
            would run on a completion, a value the library refuses, or a
            call that must run on one model and has none named to check.
            403 for an advisor model the user token does not allow.
    """
    if not entries:
        return None
    if not profile and _deployment_section() is None:
        # The library would read the missing section as allowing every tool.
        kind_first: str = _kind_of(entries[0])
        raise AiBuiltinToolDeniedError(
            f"This deployment does not allow the built-in tool {kind_first}: "
            f"its {_NO_POLICY}.",
            engine=tool_engine(client) or "",
            kind=kind_first,
            reason=_NO_POLICY,
        )
    pinned: bool = pins_first_model(entries, profile=profile)
    if pinned:
        _require_one_model(client, profile=profile)
    engine: str | None = tool_engine(client)
    specs: dict[str, AIBuiltinToolSpec] = model_specs(client)
    policy: AIBuiltinToolPolicy | None = deployment_policy() if profile else None
    tools: list[AIBuiltinTool] = []
    seen: set[tuple[str, str | None]] = set()
    for raw in entries:
        entry: BuiltinTool = BuiltinTool(kind=raw) if isinstance(raw, str) else raw
        kind: str = entry.kind
        # Only MCP repeats, once per server; the library refuses any other.
        resource: str | None = entry.server if kind == KIND_MCP else None
        if (kind, resource) in seen:
            raise _bad(f"{kind!r} is listed twice.")
        seen.add((kind, resource))
        if kind in _SEALED_SANDBOX_KINDS.get(engine or "", frozenset()) and (
            not sandbox_ids_kept()
        ):
            raise _bad(
                f"{kind!r} on {engine} keeps its sandbox in the conversation, "
                "and this deployment has no HTTP_USER_TOKEN_SECRETS to seal it "
                "to its caller with."
            )
        spec: AIBuiltinToolSpec | None = _call_spec(client, specs, kind)
        options: dict[str, Any] = _caller_options(entry, spec)
        options.update(_resource_options(entry, engine, profile=profile))
        if kind == KIND_ADVISOR:
            _require_token_allows_advisor(token, engine, options)
        tool: AIBuiltinTool = _library_tool(entry, options)
        if policy is not None:
            _require_deployment_allows(client, policy, tool)
        if one_shot and (
            (spec is not None and _needs_caller(client, tool, spec))
            # Unpinned, another model in the chain, or the one `auto`
            # picks, may serve it, and it runs on the caller there.
            or (not pinned and kind in _CALLER_RUN_KINDS)
        ):
            raise _bad(
                f"{kind!r} needs the caller to run it or approve it, and a "
                "completion has no turn for that. Use /v1/conversations/turn."
            )
        tools.append(tool)
    _require_library_accepts(client, tuple(tools))
    return tuple(tools)


def _require_library_accepts(client: Any, tools: tuple[AIBuiltinTool, ...]) -> None:
    """Build the serving model's request for the tools, and drop it.

    The library refuses some values only while it builds the call (an option
    value the provider does not take, a kind listed twice), and a refusal
    there reached the caller as a 500 on a turn. Built here, it is a 400.

    Raises:
        HTTPException: 400 with the library's reason, tokens taken out.
    """
    serving: Any = _serving(client)
    adapter: Any = getattr(serving, "TOOL_ADAPTER", None)
    model: str = str(getattr(serving, "model_name", "") or "")
    try:
        checked: tuple[AIBuiltinTool, ...] = normalize_builtin_tools(list(tools))
        if adapter is not None:
            # A kind outside the model's catalog is the library's to refuse
            # at call time (403 by policy, else 400); its adapter has no
            # entry for one and would fail on the lookup.
            catalog: Any = adapter.specs(model)
            known: tuple[AIBuiltinTool, ...] = tuple(
                tool
                for tool in checked
                if isinstance(catalog, dict) and tool.kind in catalog
            )
            if known:
                adapter.builtin_request(known, model)
    except ValueError as error:
        if has_own_handler(error):
            raise
        reason: str = str(error)
        for tool in tools:
            reason = _redacted(reason, dict(tool.options))
        raise _bad(reason) from None


def _require_one_model(client: Any, *, profile: bool) -> None:
    """Refuse a call that must run on one model when it has none to check.

    Raises:
        HTTPException: 400 for a router (`auto`), a client with no built-in
            tools to check, or a chain that could still fall back.
    """
    chain: bool = (
        isinstance(client, AiFallbackCompletions) and len(client.candidates) > 1
    )
    if chain or tool_engine(client) is None:
        why: str = (
            "a model profile's call"
            if profile
            else "a call whose tools set options, server or store, or that "
            "needs a sealed sandbox,"
        )
        raise _bad(
            f"{why} is checked against the one model that serves it, so it "
            "needs a named engine and model, not `auto` routing."
        )


def _require_token_allows_advisor(
    token: Any, engine: str | None, options: dict[str, Any]
) -> None:
    """Hold the advisor's model to the user token's model list.

    Raises:
        HTTPException: 403 when the token does not allow that model.
    """
    model: Any = options.get("model")
    if not isinstance(model, str) or not model:
        # The library would send it without one, and a model the token
        # cannot be checked against must not be left to the provider.
        raise _bad("an advisor entry names its model in options.model.")
    if token is None or engine is None:
        return
    if not token.allows_model(engine, model):
        raise HTTPException(
            status_code=403,
            detail=(
                f"builtin_tools: this user token does not allow the advisor "
                f"model {engine}:{model}."
            ),
        )


def _call_spec(
    client: Any, specs: dict[str, AIBuiltinToolSpec], kind: str
) -> AIBuiltinToolSpec | None:
    """The spec a request's tool is checked against.

    `capabilities` leaves out a kind whose usual version the lists deny, yet
    a call can pick a version they allow (a `tool_search` variant), and the
    library then serves it from the model's whole catalog. The spec is read
    from there too, so the options allowlist holds for that call as well.
    """
    spec: AIBuiltinToolSpec | None = specs.get(kind)
    if spec is not None:
        return spec
    serving: Any = _serving(client)
    adapter: Any = getattr(serving, "TOOL_ADAPTER", None)
    if adapter is None:
        return None
    catalog: Any = adapter.specs(str(getattr(serving, "model_name", "") or ""))
    found: Any = catalog.get(kind) if isinstance(catalog, dict) else None
    return found if isinstance(found, AIBuiltinToolSpec) else None


def _require_deployment_allows(
    client: Any, policy: AIBuiltinToolPolicy, tool: AIBuiltinTool
) -> None:
    """Refuse a tool the deployment's lists deny, on a profile's call.

    The library checks both of the tool's names: its kind, and the
    provider's name for what the request would send, so an entry such as
    `claude:web_search_20250305` or a variant's name applies too. That name
    depends on the options, so the tool is checked once it is built.

    Raises:
        AiBuiltinToolDeniedError: The lists deny it. Mapped to 403.
    """
    serving: Any = _serving(client)
    adapter: Any = getattr(serving, "TOOL_ADAPTER", None)
    if adapter is None:
        # Nothing to check the policy against, so nothing is let through.
        raise _bad(
            f"{tool.kind!r} cannot be checked against this deployment's "
            "policy on a client with no built-in tools."
        )
    reason: str | None = adapter.denial_reason(
        policy, tool, str(getattr(serving, "model_name", "") or "")
    )
    if reason is not None:
        raise AiBuiltinToolDeniedError(
            f"This deployment does not allow the built-in tool {tool.kind} "
            f"on {adapter.STR_ENGINE}: {reason}.",
            engine=adapter.STR_ENGINE,
            kind=tool.kind,
            reason=reason,
        )


def _caller_options(
    entry: BuiltinTool, spec: AIBuiltinToolSpec | None
) -> dict[str, Any]:
    """The entry's `options`, each one the model's spec lists.

    With no spec to check them against (a kind the model's catalog lacks, or
    a client with no built-in tools), no option is taken: the library would
    send an unlisted option on to the provider unchanged.

    Raises:
        HTTPException: 400 for an option that names a resource, a typed
            option set under `options`, or one the spec does not list.
    """
    options: dict[str, Any] = dict(entry.options or {})
    reserved: frozenset[str] = _RESOURCE_OPTIONS.get(entry.kind, frozenset())
    refused: frozenset[str] = _refused_options(entry.kind)
    for name in options:
        if name in refused:
            raise _bad(
                f"{entry.kind!r} does not take {name!r} here: it would name a "
                "provider sandbox or tool type, which this service sets."
            )
        if name in reserved:
            noun: str = "server" if entry.kind == KIND_MCP else "store"
            raise _bad(
                f"{entry.kind!r} takes its {name} from this deployment; name "
                f"the {noun} in `{noun}` instead."
            )
        if name in _TYPED_OPTIONS:
            raise _bad(f"set {name} on the entry itself, not in its options.")
        if spec is None:
            raise _bad(
                f"{entry.kind!r} has no spec on this model to check {name!r} "
                "against, so it takes no options here."
            )
        if spec.option(name) is None:
            listed: str = ", ".join(
                option.name
                for option in spec.options
                if option.name not in reserved | refused | _TYPED_OPTIONS
            )
            raise _bad(
                f"{entry.kind!r} on this model takes no option {name!r}. "
                f"It takes: {listed or 'none'}."
            )
    return options


def _refused_options(kind: str) -> frozenset[str]:
    """Options a caller may never set on a kind, whatever its spec lists."""
    return _NEVER_OPTIONS | _SANDBOX_OPTIONS.get(kind, frozenset())


def _resource_options(
    entry: BuiltinTool, engine: str | None, *, profile: bool
) -> dict[str, Any]:
    """The options that name the entry's MCP server or file store.

    Raises:
        HTTPException: 400 when the entry names one on the wrong kind, names
            none where one is required, names one this deployment does not
            have for the engine, or is on a model profile's call.
    """
    if entry.server is not None and entry.kind != KIND_MCP:
        raise _bad("`server` is for an mcp entry.")
    if entry.store is not None and entry.kind != KIND_FILE_SEARCH:
        raise _bad("`store` is for a file_search entry.")
    if entry.kind not in (KIND_MCP, KIND_FILE_SEARCH):
        return {}
    if profile:
        raise _bad(
            f"{entry.kind!r} reaches servers and stores this deployment names "
            "for its own provider keys, so a model profile's call cannot use it."
        )
    if entry.kind == KIND_MCP:
        return _mcp_options(entry)
    stores: dict[str, dict[str, tuple[str, ...]]] = file_search_stores()
    ids: tuple[str, ...] | None = stores.get(entry.store or "", {}).get(engine or "")
    if ids is None:
        raise _bad(
            "a file_search entry names one of this deployment's file stores "
            "for the engine in `store`. It names: "
            f"{', '.join(file_search_store_names(engine)) or 'none'}."
        )
    field: str = (
        "file_search_store_names" if engine == ENGINE_GEMINI else "vector_store_ids"
    )
    return {field: list(ids)}


def _mcp_options(entry: BuiltinTool) -> dict[str, Any]:
    """The options for the MCP server an entry names.

    Raises:
        HTTPException: 400 for a server the deployment does not name, an
            allowed_tools that is not a non-empty list of names, or tools
            beyond the ones the server allows.
    """
    servers: dict[str, McpServer] = mcp_servers()
    server: McpServer | None = servers.get(entry.server or "")
    if server is None:
        raise _bad(
            "an mcp entry names one of this deployment's MCP servers in "
            f"`server`. It names: {', '.join(sorted(servers)) or 'none'}."
        )
    options: dict[str, Any] = server.options()
    wanted: Any = (entry.options or {}).get("allowed_tools")
    if wanted is not None and (
        not isinstance(wanted, list)
        or not wanted
        or not all(isinstance(name, str) and name for name in wanted)
    ):
        # Checked on every server: Claude reads a string one tool per
        # character, and fails on a number. An empty list could read as
        # no filter at all.
        raise _bad("an mcp entry's allowed_tools is a non-empty list of names.")
    if server.allowed_tools is None:
        return options
    if wanted is None:
        options["allowed_tools"] = list(server.allowed_tools)
    elif not set(wanted) <= set(server.allowed_tools):
        raise _bad(
            f"MCP server {server.name!r} allows only "
            f"{', '.join(server.allowed_tools)}."
        )
    return options


def _library_tool(entry: BuiltinTool, options: dict[str, Any]) -> AIBuiltinTool:
    """One request entry as the library's tool; its validators are the rules.

    Raises:
        HTTPException: 400 with the library's reason, never the options: an
            MCP entry's hold the server's token.
    """
    try:
        return AIBuiltinTool(
            kind=entry.kind,
            max_uses=entry.max_uses,
            allowed_domains=entry.allowed_domains,
            blocked_domains=entry.blocked_domains,
            options=options,
        )
    except ValidationError as error:
        reason: str = "; ".join(
            str(detail.get("msg", "")).removeprefix("Value error, ")
            for detail in error.errors(include_input=False)
        )
        raise _bad(_redacted(reason, options)) from None
    except ValueError as error:
        raise _bad(_redacted(str(error), options)) from None


def _redacted(reason: str, options: dict[str, Any]) -> str:
    """A library reason with an MCP server's token taken out."""
    token: Any = options.get("authorization")
    if isinstance(token, str) and token and token in reason:
        return reason.replace(token, "[redacted]")
    return reason


def _needs_caller(client: Any, tool: AIBuiltinTool, spec: AIBuiltinToolSpec) -> bool:
    """True when the caller would have to run or approve the tool."""
    adapter: Any = getattr(_serving(client), "TOOL_ADAPTER", None)
    needs: Any = getattr(adapter, "needs_caller", None)
    if callable(needs):
        return bool(needs(tool, spec))
    return str(spec.runs_on.value) == RUNS_ON_CALLER


def capability_specs(client: Any, engine: str | None) -> dict[str, BuiltinToolSpec]:
    """A model's built-in tools as /v1/models reports them.

    The library has already left out what the deployment's policy denies.
    MCP is listed only when the deployment names a server, file search only
    when it names a store for the engine. Options that name a server, store
    or sandbox are left out: the service fills the first two and refuses the
    third.
    """
    reported: dict[str, BuiltinToolSpec] = {}
    if _deployment_section() is None:
        # Every request is refused, whatever the library would list.
        return reported
    sealed: frozenset[str] = (
        frozenset()
        if sandbox_ids_kept()
        else _SEALED_SANDBOX_KINDS.get(engine or "", frozenset())
    )
    for kind, spec in model_specs(client).items():
        if kind in sealed:
            continue
        if kind == KIND_MCP and not mcp_servers():
            continue
        if kind == KIND_FILE_SEARCH and not file_search_store_names(engine):
            continue
        hidden: frozenset[str] = _RESOURCE_OPTIONS.get(
            kind, frozenset()
        ) | _refused_options(kind)
        reported[kind] = BuiltinToolSpec(
            kind=spec.kind,
            runs_on=spec.runs_on.value,
            provider_type=spec.provider_type,
            description=spec.description,
            options=[
                BuiltinToolOptionSpec(
                    name=option.name,
                    type=option.type,
                    required=option.required,
                    description=option.description,
                )
                for option in spec.options
                if option.name not in hidden
            ],
            with_own_tools=spec.with_own_tools,
            beta=spec.beta,
        )
    return reported


def builtin_tool_fields(result: Any) -> dict[str, Any]:
    """The response fields that say what a call's built-in tools did.

    Args:
        result: The library's turn or prompt result. A test double without
            the fields reads as a call that used none.

    Returns:
        dict[str, Any]: `builtin_tool_uses`, `sources`, `builtin_tool_calls`,
            and `builtin_tool_usd`, the fee of the answer's uses.
    """
    uses: Any = getattr(result, "builtin_tool_uses", None)
    sources: Any = getattr(result, "sources", None)
    calls: Any = getattr(result, "builtin_tool_calls", None)
    return {
        "builtin_tool_uses": dict(uses) if isinstance(uses, dict) else {},
        "sources": [
            WebSource(url=source.url, title=source.title)
            for source in (sources if isinstance(sources, list) else [])
        ],
        "builtin_tool_calls": [
            _call(call) for call in (calls if isinstance(calls, list) else [])
        ],
        "builtin_tool_usd": _answer_fee(result),
    }


def _call(call: Any) -> BuiltinToolCall:
    """One provider-run tool use, its files' bytes as base64."""
    return BuiltinToolCall(
        id=call.id,
        kind=call.kind,
        ok=call.ok,
        input=dict(call.input),
        output=call.output,
        files=[
            BuiltinToolFile(
                mime_type=file.mime_type,
                data=(
                    base64.b64encode(file.data).decode("ascii")
                    if file.data is not None
                    else None
                ),
                file_id=file.file_id,
                container_id=file.container_id,
                name=file.name,
            )
            for file in call.files
        ],
    )


def _answer_fee(result: Any) -> str | None:
    """The built-in tool fee of the calls that produced the answer.

    Read from the request's cost report. A paused turn the library resumed is
    one answer made of several calls, and the report marks each of them
    served, so the fee is summed over the served calls.

    Returns:
        str | None: The fee, or None when no tool ran, or when a call that
            ran one has a use with no price on record.
    """
    report: Any = getattr(result, "cost", None)
    calls: Any = getattr(report, "calls", None)
    if not isinstance(calls, list):
        return None
    used: list[Any] = [
        item
        for item in calls
        if getattr(item, "served", False) and getattr(item, "builtin_tool_uses", None)
    ]
    if not used:
        return None
    if any(
        item.builtin_tool_usd is None or getattr(item, "builtin_tool_unpriced", ())
        for item in used
    ):
        return None
    return str(sum((item.builtin_tool_usd for item in used), Decimal(0)))


def with_builtin_fee(usd_cost: str | None, fields: dict[str, Any]) -> str | None:
    """A call's token cost with its built-in tool fee added.

    `usd_cost` is priced here from token usage, and a use is billed on top
    of tokens, so the fee is added, once. When a tool ran and its fee has no
    price on record, the call's cost is unknown, and it reads null like any
    other unpriced call.
    """
    if not fields["builtin_tool_uses"] or usd_cost is None:
        return usd_cost
    fee: str | None = fields["builtin_tool_usd"]
    if fee is None:
        return None
    return str(Decimal(usd_cost) + Decimal(fee))
