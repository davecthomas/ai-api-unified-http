"""Which OpenAI input items a caller's history may hold.

An OpenAI Responses input item can do more than replay a turn. An
`additional_tools` item adds tool definitions, and so does the tool list of a
`tool_search_output`. An `item_reference` pulls in an item stored under the
deployment's key, and a `configuration_update` changes the response settings.
The library sends history items to OpenAI as written, so any of these would
reach the provider without passing the deployment's built-in tool policy, the
options allowlist or the sandbox seal. That would include a code interpreter
bound to another caller's container.

A history may hold only the item types a response returns, or that answer a
call, and the tool list of a tool search result may hold only the kinds of
tool a caller defines itself. Entries without a `type` (every other engine's
messages, and a caller's plain ones) are not this check's to read.
"""

from __future__ import annotations

from typing import Any, Final

from .builtin_tools import McpServer, mcp_servers

# What OpenAI returns in a response's output, and what answers a call in it.
_ITEM_TYPES: Final[frozenset[str]] = frozenset(
    {
        "message",
        "reasoning",
        "compaction",
        "function_call",
        "function_call_output",
        "custom_tool_call",
        "custom_tool_call_output",
        "web_search_call",
        "file_search_call",
        "code_interpreter_call",
        "image_generation_call",
        "computer_call",
        "computer_call_output",
        "local_shell_call",
        "local_shell_call_output",
        "shell_call",
        "shell_call_output",
        "apply_patch_call",
        "apply_patch_call_output",
        "mcp_list_tools",
        "mcp_call",
        "mcp_approval_request",
        "mcp_approval_response",
        "tool_search_call",
        "tool_search_output",
    }
)
_MESSAGE: Final[str] = "message"
_TOOL_SEARCH_OUTPUT: Final[str] = "tool_search_output"
# Tools a caller defines itself; a namespace holds only these.
_CALLER_TOOL_TYPES: Final[frozenset[str]] = frozenset({"function", "custom"})
_NAMESPACE: Final[str] = "namespace"
# Items that name a deployment MCP server's tools. While a tool list is in
# context OpenAI does not fetch the server's again, so a caller's list could
# offer a tool the server's allowed_tools leaves out.
_MCP_ITEMS: Final[frozenset[str]] = frozenset(
    {"mcp_list_tools", "mcp_approval_request", "mcp_call"}
)


class HistoryItemError(ValueError):
    """A history holds an item that could change the request, not replay it."""


def require_known_items(messages: list[Any]) -> None:
    """Refuse a history entry that is not a replayed OpenAI item.

    Runs on the history as the library will send it: after conversation
    tokens are expanded and neutral tool results take the engine's shape.

    Raises:
        HistoryItemError: An untyped entry with no role or with an id, an item
            type outside the list, a typed item that claims the assistant's
            role, a tool search result that loads anything but function and
            custom tools, or an MCP item naming a server this deployment does
            not have or a tool outside its allowed_tools.
    """
    for index, entry in enumerate(messages):
        if not isinstance(entry, dict):
            continue
        if "type" not in entry:
            if not isinstance(entry.get("role"), str) or "id" in entry:
                # OpenAI can read an untyped entry with an id as an
                # item_reference, whose type is optional. No engine's own
                # message is untyped with an id, or without a role.
                raise HistoryItemError(
                    f"messages[{index}]: an entry without a type needs a role "
                    "and carries no id."
                )
            continue
        kind: Any = entry["type"]
        if not isinstance(kind, str) or kind not in _ITEM_TYPES:
            raise HistoryItemError(
                f"messages[{index}]: an item of type {kind!r} cannot be sent in "
                "a history. Send back the items a turn returned, as returned."
            )
        if kind != _MESSAGE and entry.get("role") == "assistant":
            # An assistant message's top-level container_id is read as
            # Claude's sandbox; a typed item never carries the role.
            raise HistoryItemError(f"messages[{index}]: a {kind} item carries no role.")
        if kind == _TOOL_SEARCH_OUTPUT and not _caller_tools(entry.get("tools")):
            raise HistoryItemError(
                f"messages[{index}]: a tool search result may load only "
                "function and custom tools, and namespaces of them."
            )
        if kind in _MCP_ITEMS:
            _require_allowed_mcp_tools(index, kind, entry)


def _require_allowed_mcp_tools(index: int, kind: str, entry: dict[str, Any]) -> None:
    """Hold an MCP item to the deployment server it names.

    Raises:
        HistoryItemError: The item names no server this deployment has, or
            a tool outside the server's allowed_tools.
    """
    label: Any = entry.get("server_label")
    server: McpServer | None = (
        mcp_servers().get(label) if isinstance(label, str) else None
    )
    if server is None:
        raise HistoryItemError(
            f"messages[{index}]: a {kind} item names no MCP server this "
            "deployment has."
        )
    if server.allowed_tools is None:
        return
    names: list[Any] = [entry.get("name")]
    if kind == "mcp_list_tools":
        tools: Any = entry.get("tools") or []
        names = (
            [tool.get("name") if isinstance(tool, dict) else None for tool in tools]
            if isinstance(tools, list)
            else [None]
        )
    outside: list[Any] = [name for name in names if name not in server.allowed_tools]
    if outside:
        raise HistoryItemError(
            f"messages[{index}]: a {kind} item names a tool outside the "
            f"{label!r} server's allowed_tools: {outside!r}."
        )


def _caller_tools(tools: Any) -> bool:
    """Whether a tool list holds only tools a caller defines itself."""
    if tools is None:
        return True
    if not isinstance(tools, list):
        return False
    for tool in tools:
        if not isinstance(tool, dict):
            return False
        kind: Any = tool.get("type")
        if kind == _NAMESPACE:
            inner: Any = tool.get("tools")
            if (
                inner is None
                or not _caller_tools(inner)
                or any(
                    isinstance(each, dict) and each.get("type") == _NAMESPACE
                    for each in inner
                )
            ):
                return False
        elif kind not in _CALLER_TOOL_TYPES:
            return False
    return True
