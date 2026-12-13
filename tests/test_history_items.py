"""A caller's history may replay OpenAI items, never change the request.

An OpenAI input item can add tools, fetch a stored item or change settings;
the library sends history as written, so those would pass every built-in
tool check. See history_items.py.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from ai_api_unified.completions.ai_openai_responses_tools import (
    AIToolAdapterOpenAIResponses,
)

from ai_api_unified_http.builtin_tools import MCP_SERVERS_ENV
from ai_api_unified_http.history_items import HistoryItemError, require_known_items

HOSTED: dict[str, Any] = {"type": "code_interpreter", "container": "cntr_someone"}
FUNCTION: dict[str, Any] = {"type": "function", "name": "lookup", "parameters": {}}


@pytest.mark.parametrize(
    "item",
    [
        {"type": "additional_tools", "role": "developer", "tools": [HOSTED]},
        {"type": "item_reference", "id": "msg_someone_elses"},
        {"type": "configuration_update", "reasoning": {"effort": "high"}},
        {"type": "program", "id": "p", "call_id": "c", "code": "x", "fingerprint": "f"},
        {"type": "tool_search_output", "tools": [HOSTED]},
        {"type": "tool_search_output", "tools": [{"type": "web_search"}]},
        {
            "type": "tool_search_output",
            "tools": [{"type": "namespace", "name": "n", "tools": [HOSTED]}],
        },
        {"type": "tool_search_output", "tools": "web_search"},
        {
            "role": "assistant",
            "type": "shell_call",
            "environment": {"type": "container_reference", "container_id": "c"},
        },
        {"type": ["message"]},
        {"id": "ci_someone_elses"},
        {"role": "user", "id": "msg_someone_elses"},
    ],
    ids=[
        "adds tools",
        "fetches a stored item",
        "changes settings",
        "not a response item",
        "a search loads a hosted tool",
        "a search loads web search",
        "a namespace holds a hosted tool",
        "a tool list that is not a list",
        "a typed item with the assistant role",
        "a type that is not a name",
        "an untyped item reference",
        "an untyped entry with an id",
    ],
)
def test_an_item_that_changes_the_request_is_refused(item: dict[str, Any]) -> None:
    with pytest.raises(HistoryItemError):
        require_known_items([{"role": "user", "content": "hi"}, item])


def test_a_result_answering_a_tool_search_is_held_to_the_same_rule() -> None:
    """The library builds the item from the caller's result, tools and all."""
    built: dict[str, Any] | None = AIToolAdapterOpenAIResponses.tool_result_message(
        tool_call_id="tool_search_call:ts_1",
        result={"tools": [HOSTED]},
        is_error=False,
    )
    assert built is not None and built["tools"] == [HOSTED]
    with pytest.raises(HistoryItemError):
        require_known_items([built])


def test_a_replayed_turn_passes() -> None:
    require_known_items(
        [
            {"role": "user", "content": "plot it"},
            {"type": "message", "role": "assistant", "content": []},
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {"type": "web_search_call", "id": "ws_1", "status": "completed"},
            {"type": "code_interpreter_call", "id": "ci_1", "container_id": "c"},
            {"type": "function_call", "call_id": "f1", "name": "lookup"},
            {"type": "function_call_output", "call_id": "f1", "output": "ok"},
            {"type": "tool_search_call", "id": "ts_1", "call_id": "ts_1"},
            {
                "type": "tool_search_output",
                "call_id": "ts_1",
                "tools": [
                    FUNCTION,
                    {"type": "custom", "name": "grep"},
                    {"type": "namespace", "name": "crm", "tools": [FUNCTION]},
                ],
            },
            {
                "type": "mcp_approval_response",
                "approval_request_id": "a",
                "approve": False,
            },
        ]
    )


def test_other_engines_messages_are_not_read() -> None:
    require_known_items(
        [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "model", "parts": [{"text": "hello"}]},
            {"role": "assistant", "content": "x", "container_id": "c"},
        ]
    )


class TestMcpItems:
    """A caller's tool list must not widen a server's allowed_tools."""

    @pytest.fixture(autouse=True)
    def docs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DOCS_MCP_TOKEN", "docs-secret-token")
        monkeypatch.setenv(
            MCP_SERVERS_ENV,
            json.dumps(
                {
                    "docs": {
                        "url": "https://mcp.example.com/mcp",
                        "authorization_env": "DOCS_MCP_TOKEN",
                        "allowed_tools": ["search", "read"],
                    },
                    "wiki": {"url": "https://wiki.example.com/mcp"},
                }
            ),
        )

    @pytest.mark.parametrize(
        "item",
        [
            {
                "type": "mcp_list_tools",
                "server_label": "docs",
                "tools": [{"name": "search"}, {"name": "delete_page"}],
            },
            {
                "type": "mcp_approval_request",
                "server_label": "docs",
                "name": "delete_page",
                "arguments": "{}",
            },
            {"type": "mcp_call", "server_label": "docs", "name": "delete_page"},
            {"type": "mcp_list_tools", "server_label": "elsewhere", "tools": []},
            {"type": "mcp_list_tools", "server_label": "docs", "tools": "search"},
        ],
        ids=[
            "lists a tool left out",
            "asks to run a tool left out",
            "ran a tool left out",
            "names no deployment server",
            "a tool list that is not a list",
        ],
    )
    def test_an_item_outside_the_server_is_refused(self, item: dict[str, Any]) -> None:
        with pytest.raises(HistoryItemError):
            require_known_items([item])

    def test_a_replayed_listing_passes(self) -> None:
        require_known_items(
            [
                {
                    "type": "mcp_list_tools",
                    "server_label": "docs",
                    "tools": [{"name": "search"}, {"name": "read"}],
                },
                {"type": "mcp_call", "server_label": "docs", "name": "read"},
                # A server without allowed_tools offers every tool it lists.
                {
                    "type": "mcp_list_tools",
                    "server_label": "wiki",
                    "tools": [{"name": "anything"}],
                },
            ]
        )
