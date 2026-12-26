# tests/test_builtin_tools.py

"""
Built-in tools on completions and conversation turns.

The library decides what a model has, applies the models.json policy, and
runs the tools; these tests cover what the service adds around that:

- the shipped models.json denies every tool, and a denied kind is missing
  from a real client's capabilities and refused with 403;
- a request's options are taken by allowlist, from the model's spec, less the
  options that name a server, a store or a provider sandbox;
- MCP servers and file stores come from the deployment's settings, by name;
- a completion refuses a tool the caller would run, and maps a refusal and a
  paused run to their own codes, buffered and streamed;
- a turn returns a caller-run tool as a tool call marked `builtin_tool`;
- a sandbox id in history survives only for the caller it was issued to;
- a call checked against one model stays on it;
- what the tools did (uses, sources, calls and their files, the fee) reaches
  the caller on every path.

Every client is a test double or a real library client whose provider is
never reached: no test makes a network call.
"""

import base64
import json
import socket
from collections.abc import Iterator
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pydantic
import pytest
from ai_api_unified import (
    AIBuiltinTool,
    AIBuiltinToolCall,
    AiBuiltinToolDeniedError,
    AIBuiltinToolFile,
    AIBuiltinToolKind,
    AIBuiltinToolPolicy,
    AIFactory,
    AiFallbackCompletions,
    AIFinishReason,
    AiModelDeniedError,
    AiProviderRefusalError,
    AIRequestCostLineItem,
    AIRequestCostReport,
    AISource,
    AITokenUsage,
    AIToolCall,
    AITurnResult,
)
from ai_api_unified.ai_models_config import parse_models_document
from ai_api_unified.completions.ai_anthropic_tools import AIToolAdapterAnthropic
from ai_api_unified.completions.ai_google_gemini_tools import (
    AIToolAdapterGoogleGemini,
)
from ai_api_unified.completions.ai_openai_responses_tools import (
    AIToolAdapterOpenAIResponses,
)
from conftest import REPO_ROOT, TEST_API_KEY
from fastapi import HTTPException
from fastapi.testclient import TestClient
from turn_stream_fake import wire_turn_stream

from ai_api_unified_http import auth
from ai_api_unified_http.app import create_app
from ai_api_unified_http.builtin_tools import (
    FILE_SEARCH_STORES_ENV,
    MCP_SERVERS_ENV,
    _library_tool,
    builtin_tool_fields,
    deployment_policy,
    pins_first_model,
    requested_builtin_tools,
    with_builtin_fee,
)
from ai_api_unified_http.clients import _unchecked
from ai_api_unified_http.conversation_token import decode_conversation_token
from ai_api_unified_http.sandbox_ids import (
    SEAL_KEY,
    SandboxIdError,
    seal_sandbox_ids,
    verified_sandbox_ids,
)
from ai_api_unified_http.schemas import BuiltinTool, BuiltinToolKind

COMPLETIONS: str = "/v1/completions"
STRUCTURED: str = "/v1/structured"
TURN: str = "/v1/conversations/turn"
MODELS: str = "/v1/models"
ROUTE: str = "/v1/route"

SIGNING_KEY: str = "k" * 48
OTHER_KEY: str = "other-suite-key"
USAGE = AITokenUsage(input_tokens=1000, output_tokens=100, total_tokens=1100)
TOKEN_COST: Decimal = Decimal("0.0042")
SEARCH_FEE: Decimal = Decimal("0.02")
PNG: bytes = b"\x89PNG\r\n\x1a\nfake"
SOURCES: list[AISource] = [
    AISource(url="https://pypi.org/project/ai-api-unified/", title="ai-api-unified"),
    AISource(url="https://example.com/notes"),
]
CALLS: list[AIBuiltinToolCall] = [
    AIBuiltinToolCall(
        id="srvtoolu_1",
        kind="web_search",
        input={"query": "ai-api-unified latest"},
    ),
    AIBuiltinToolCall(
        id="srvtoolu_2",
        kind="code_execution",
        input={"code": "plot()"},
        output="done",
        files=[
            AIBuiltinToolFile(mime_type="image/png", data=PNG, name="plot.png"),
            AIBuiltinToolFile(file_id="file_9", container_id="cntr_1"),
        ],
    ),
]

CLAUDE_SPECS: dict[str, Any] = AIToolAdapterAnthropic.specs("claude-sonnet-5-5")
OPENAI_SPECS: dict[str, Any] = AIToolAdapterOpenAIResponses.specs("gpt-5.5")
GEMINI_SPECS: dict[str, Any] = AIToolAdapterGoogleGemini.specs("gemini-3-pro")


def _item(
    call_id: str,
    uses: dict[str, int],
    fee: str | None,
    *,
    served: bool = True,
    unpriced: tuple[str, ...] = (),
) -> AIRequestCostLineItem:
    return AIRequestCostLineItem(
        call_id=call_id,
        provider="anthropic",
        provider_engine="claude",
        model="claude-sonnet-5-5",
        operation="asend_conversation",
        served=served,
        builtin_tool_uses=uses,
        builtin_tool_usd=Decimal(fee) if fee is not None else None,
        builtin_tool_unpriced=unpriced,
    )


def _report(items: list[AIRequestCostLineItem]) -> AIRequestCostReport:
    return AIRequestCostReport(
        request_id="test",
        operation="asend_conversation",
        status="ok",
        started_at_utc=datetime.now(UTC),
        elapsed_ms=1.0,
        calls=items,
    )


def _turn(
    finish_reason: AIFinishReason = AIFinishReason.COMPLETE,
    *,
    fee: str | None = "0.02",
    tool_calls: list[AIToolCall] | None = None,
) -> AITurnResult:
    return AITurnResult(
        text="ai-api-unified 4.15.0 is the latest release.",
        finish_reason=finish_reason,
        raw_content=[{"type": "text", "text": "ai-api-unified 4.15.0"}],
        usage=USAGE,
        builtin_tool_uses={"web_search": 2},
        sources=SOURCES,
        builtin_tool_calls=CALLS,
        tool_calls=tool_calls or [],
        cost=_report([_item("c1", {"web_search": 2}, fee)]),
    )


def _fake(adapter: Any, specs: dict[str, Any], model: str) -> MagicMock:
    client = MagicMock()
    client.model_name = model
    client.TOOL_ADAPTER = adapter
    client.capabilities.builtin_tool_specs = dict(specs)
    client.capabilities.pricing.token_rates = object()
    client.capabilities.pricing.compute_token_cost.return_value = TOKEN_COST
    client.asend_conversation = AsyncMock(return_value=_turn())
    client.extend_messages_with_turn.side_effect = lambda messages, turn: [
        *messages,
        {"role": "assistant", "content": turn.raw_content},
    ]
    return wire_turn_stream(client)


@pytest.fixture
def fake_client() -> MagicMock:
    return _fake(AIToolAdapterAnthropic, CLAUDE_SPECS, "claude-sonnet-5-5")


@pytest.fixture
def pooled(fake_client: MagicMock) -> Iterator[MagicMock]:
    with patch(
        "ai_api_unified_http.routes_v1.get_completions_client",
        return_value=fake_client,
    ) as getter:
        yield getter


@pytest.fixture
def mcp_docs(monkeypatch: pytest.MonkeyPatch) -> None:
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


@pytest.fixture
def stores(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        FILE_SEARCH_STORES_ENV,
        json.dumps(
            {
                "handbook": {
                    "openai-responses": ["vs_handbook"],
                    "google-gemini": ["fileSearchStores/handbook"],
                }
            }
        ),
    )


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test whose library client would reach a provider."""

    def _refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a test reached for the network")

    monkeypatch.setattr(socket.socket, "connect", _refuse)


def _events(body: str) -> list[tuple[str, dict[str, Any]]]:
    """An SSE body as (event, data) pairs, keepalive comments dropped."""
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        lines: list[str] = [line for line in block.splitlines() if line]
        name: str = next(
            (line[len("event: ") :] for line in lines if line.startswith("event: ")),
            "",
        )
        data: str = "".join(
            line[len("data: ") :] for line in lines if line.startswith("data: ")
        )
        if name:
            events.append((name, json.loads(data)))
    return events


def _completion(tools: list[Any], **fields: Any) -> dict[str, Any]:
    return {"engine": "claude", "prompt": "hi", "builtin_tools": tools, **fields}


def _turn_body(builtin: list[Any] | None = None, **fields: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "engine": "claude",
        "system_prompt": "s",
        "messages": [{"role": "user", "content": "latest release?"}],
        **fields,
    }
    if builtin is not None:
        body["builtin_tools"] = builtin
    return body


def _sent_tools(fake_client: MagicMock) -> tuple[AIBuiltinTool, ...]:
    return fake_client.asend_conversation.call_args.kwargs["builtin_tools"]


def _real_claude(policy: dict[str, Any] | None) -> Any:
    """A real Claude client from the shipped models.json with another policy.

    The configured-model check is off, as for the service's describing
    clients, so building it reaches no provider.
    """
    document: dict[str, Any] = json.loads(
        (REPO_ROOT / "config" / "models.json").read_text()
    )
    if policy is None:
        document["completions"].pop("builtin_tools", None)
    else:
        document["completions"]["builtin_tools"] = policy
    return AIFactory.get_ai_completions_client(
        completions_engine="claude",
        model_name="claude-sonnet-5-5",
        config=_unchecked(parse_models_document(document)),
        api_keys={"anthropic": "sk-ant-test"},
        credential_id="tests",
        fallbacks=[],
    )


def test_the_schema_names_the_librarys_kinds() -> None:
    assert set(BuiltinToolKind.__args__) == {kind.value for kind in AIBuiltinToolKind}


class TestThePolicy:
    def test_the_shipped_models_json_denies_every_tool(self) -> None:
        policy: AIBuiltinToolPolicy = deployment_policy()
        for engine in ("claude", "openai-responses", "google-gemini", "bedrock"):
            for kind in AIBuiltinToolKind:
                assert policy.denial_reason(engine, kind.value) is not None

    def test_a_denied_kind_is_missing_and_refused_with_403(
        self, client: TestClient, no_network: None
    ) -> None:
        real: Any = _real_claude({"deny": ["*"]})
        assert real.capabilities.builtin_tool_specs == {}
        with (
            patch(
                "ai_api_unified_http.routes_v1.get_completions_client",
                return_value=real,
            ),
            patch(
                "ai_api_unified_http.routes_v1.AIFactory.list_completion_models",
                return_value=[],
            ),
        ):
            listed: dict[str, Any] = client.get(
                MODELS, params={"engine": "claude"}
            ).json()
            response = client.post(TURN, json=_turn_body(["web_search"]))
        assert listed["capabilities"]["builtin_tool_specs"] == {}
        assert response.status_code == 403, response.text
        body: dict[str, Any] = response.json()
        assert body["error"] == "builtin_tool_denied"
        assert body["builtin_tool"] == "web_search"
        assert body["engine"] == "claude"
        assert "*" in body["denial_reason"]

    def test_an_allow_list_opens_only_its_kinds(
        self, client: TestClient, no_network: None
    ) -> None:
        real: Any = _real_claude({"allow": ["claude:web_*"]})
        with (
            patch(
                "ai_api_unified_http.routes_v1.get_completions_client",
                return_value=real,
            ),
            patch(
                "ai_api_unified_http.routes_v1.AIFactory.list_completion_models",
                return_value=[],
            ),
        ):
            specs: dict[str, Any] = client.get(
                MODELS, params={"engine": "claude"}
            ).json()["capabilities"]["builtin_tool_specs"]
        assert sorted(specs) == ["web_fetch", "web_search"]
        assert specs["web_search"]["runs_on"] == "provider"
        assert [option["name"] for option in specs["web_search"]["options"]] == [
            "max_uses",
            "allowed_domains",
            "blocked_domains",
        ]

    def test_a_provider_name_is_not_a_kind(
        self, client: TestClient, pooled: MagicMock
    ) -> None:
        # Native tools are not offered: a kind the library has no name for
        # could carry fields no check here reads.
        response = client.post(COMPLETIONS, json=_completion(["web_search_20250305"]))
        assert response.status_code == 422
        pooled.assert_not_called()

    def test_a_profiles_document_cannot_widen_the_deployments(
        self, fake_client: MagicMock
    ) -> None:
        with (
            patch(
                "ai_api_unified_http.builtin_tools.deployment_policy",
                return_value=AIBuiltinToolPolicy(deny=["claude:web_fetch"]),
            ),
            pytest.raises(AiBuiltinToolDeniedError) as denied,
        ):
            requested_builtin_tools(
                ["web_search", "web_fetch"], fake_client, profile=True, one_shot=False
            )
        assert denied.value.kind == "web_fetch"
        assert denied.value.engine == "claude"

    @pytest.mark.parametrize(
        ("pattern", "entry", "denied"),
        [
            # The version a plain web_search sends on Claude.
            ("claude:web_search_20250305", "web_search", True),
            (
                "claude:tool_search_tool_regex_*",
                {"kind": "tool_search", "options": {"variant": "regex"}},
                True,
            ),
            (
                "claude:tool_search_tool_regex_*",
                {"kind": "tool_search", "options": {"variant": "bm25"}},
                False,
            ),
        ],
    )
    def test_a_deployment_entry_by_provider_name_holds_on_a_profile(
        self,
        fake_client: MagicMock,
        pattern: str,
        entry: str | dict[str, Any],
        denied: bool,
    ) -> None:
        tool: str | BuiltinTool = (
            entry if isinstance(entry, str) else BuiltinTool(**entry)
        )
        with patch(
            "ai_api_unified_http.builtin_tools.deployment_policy",
            return_value=AIBuiltinToolPolicy(deny=[pattern]),
        ):
            if not denied:
                assert requested_builtin_tools(
                    [tool], fake_client, profile=True, one_shot=False
                )
                return
            with pytest.raises(AiBuiltinToolDeniedError) as refused:
                requested_builtin_tools(
                    [tool], fake_client, profile=True, one_shot=False
                )
        assert pattern in refused.value.reason

    def test_a_denied_tool_from_the_library_is_a_403(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        fake_client.asend_conversation.side_effect = AiBuiltinToolDeniedError(
            "denied",
            engine="claude",
            kind="code_execution",
            reason="denied by policy pattern '*:*'",
        )
        response = client.post(TURN, json=_turn_body(["code_execution"]))
        assert response.status_code == 403
        assert response.json()["denial_reason"] == "denied by policy pattern '*:*'"


class TestOptions:
    def test_typed_options_and_listed_ones_reach_the_library(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        response = client.post(
            TURN,
            json=_turn_body(
                [
                    {
                        "kind": "web_search",
                        "max_uses": 3,
                        "allowed_domains": ["PyPI.org"],
                    },
                    {"kind": "tool_search", "options": {"variant": "regex"}},
                ]
            ),
        )
        assert response.status_code == 200, response.text
        assert _sent_tools(fake_client) == (
            AIBuiltinTool(kind="web_search", max_uses=3, allowed_domains=("pypi.org",)),
            AIBuiltinTool(kind="tool_search", options={"variant": "regex"}),
        )

    @pytest.mark.parametrize(
        ("entry", "reason"),
        [
            # Not in the spec: an MCP tool's headers, say, would reach the
            # provider unread.
            (
                {"kind": "web_search", "options": {"headers": {"x": "y"}}},
                "takes no option 'headers'",
            ),
            ({"kind": "web_search", "options": {"type": "x"}}, "tool type"),
            ({"kind": "web_search", "options": {"max_uses": 2}}, "entry itself"),
            (
                {"kind": "mcp", "server": "docs", "options": {"server_url": "x"}},
                "from this deployment",
            ),
            ({"kind": "web_search", "server": "docs"}, "for an mcp entry"),
            # Anthropic's per-tool configs would sidestep the server's
            # allowed_tools ceiling.
            (
                {"kind": "mcp", "server": "docs", "options": {"configs": {}}},
                "takes no option 'configs'",
            ),
            (
                {
                    "kind": "mcp",
                    "server": "wiki",
                    "options": {"default_config": {"enabled": True}},
                },
                "takes no option 'default_config'",
            ),
            (
                {"kind": "web_search", "allowed_domains": ["https://pypi.org"]},
                "not a bare domain",
            ),
            (
                {
                    "kind": "web_search",
                    "allowed_domains": ["pypi.org"],
                    "blocked_domains": ["example.com"],
                },
                "not both",
            ),
        ],
    )
    def test_an_entry_outside_the_rules_is_a_400_before_any_call(
        self,
        client: TestClient,
        pooled: MagicMock,
        fake_client: MagicMock,
        mcp_docs: None,
        entry: dict[str, Any],
        reason: str,
    ) -> None:
        response = client.post(TURN, json=_turn_body([entry]))
        assert response.status_code == 400, response.text
        assert reason in response.json()["detail"]
        fake_client.asend_conversation.assert_not_called()

    def test_a_version_the_lists_allow_is_still_held_to_its_spec(
        self, fake_client: MagicMock
    ) -> None:
        # Denying bm25 drops tool_search from capabilities; the library
        # still serves the regex variant from the model's whole catalog.
        del fake_client.capabilities.builtin_tool_specs["tool_search"]
        with pytest.raises(HTTPException) as refused:
            requested_builtin_tools(
                [
                    BuiltinTool(
                        kind="tool_search",
                        options={"variant": "regex", "headers": {"x": "y"}},
                    )
                ],
                fake_client,
                profile=False,
                one_shot=False,
            )
        assert "takes no option 'headers'" in refused.value.detail
        assert requested_builtin_tools(
            [BuiltinTool(kind="tool_search", options={"variant": "regex"})],
            fake_client,
            profile=False,
            one_shot=False,
        )

    def test_a_kind_listed_twice_is_a_400(
        self, client: TestClient, pooled: MagicMock
    ) -> None:
        response = client.post(
            TURN, json=_turn_body(["web_search", {"kind": "web_search"}])
        )
        assert response.status_code == 400
        assert "listed twice" in response.json()["detail"]

    @pytest.mark.parametrize("field", ["allowed_domains", "blocked_domains"])
    def test_an_empty_domain_list_is_refused_not_widened(
        self, client: TestClient, pooled: MagicMock, field: str
    ) -> None:
        response = client.post(
            TURN, json=_turn_body([{"kind": "web_fetch", field: []}])
        )
        assert response.status_code == 422

    def test_an_unknown_entry_field_is_refused(
        self, client: TestClient, pooled: MagicMock
    ) -> None:
        response = client.post(
            TURN,
            json=_turn_body([{"kind": "web_search", "allowed_domain": ["x.org"]}]),
        )
        assert response.status_code == 422

    @pytest.mark.parametrize(
        ("kind", "option"), [("code_execution", "container"), ("shell", "environment")]
    )
    def test_an_option_naming_a_sandbox_is_refused(
        self, client: TestClient, kind: str, option: str
    ) -> None:
        # The provider key is shared: another caller's sandbox id would reach
        # its files.
        openai: MagicMock = _fake(AIToolAdapterOpenAIResponses, OPENAI_SPECS, "gpt-5.5")
        with patch(
            "ai_api_unified_http.routes_v1.get_completions_client", return_value=openai
        ):
            response = client.post(
                TURN,
                json=_turn_body(
                    [{"kind": kind, "options": {option: {"type": "auto"}}}],
                    engine="openai-responses",
                ),
            )
        assert response.status_code == 400
        assert "sandbox" in response.json()["detail"]
        openai.asend_conversation.assert_not_called()

    @pytest.mark.parametrize(
        "provider_options",
        [
            {"container": "cntr_other"},
            {"extra_body": {"container": "cntr_other"}},
            {"extra_body": {"tools": [{"container": {"id": "cntr_other"}}]}},
            {
                "tools": [
                    {
                        "type": "shell",
                        "environment": {
                            "type": "container_reference",
                            "container_id": "cntr_other",
                        },
                    }
                ]
            },
            {"input": [{"type": "code_interpreter_call", "container_id": "c"}]},
        ],
    )
    def test_the_route_endpoint_refuses_a_sandbox_too(
        self, client: TestClient, provider_options: dict[str, Any]
    ) -> None:
        response = client.post(
            ROUTE,
            json={"router": {}, "prompt": "hi", "provider_options": provider_options},
        )
        assert response.status_code == 400
        assert "sandbox" in response.json()["detail"]


def test_a_kind_other_than_mcp_is_listed_once(fake_client: MagicMock) -> None:
    """The library refuses a repeat, which reached a turn as a 500."""
    with pytest.raises(HTTPException) as refused:
        requested_builtin_tools(
            [
                BuiltinTool(kind="web_search", max_uses=1),
                BuiltinTool(kind="web_search", max_uses=2),
            ],
            fake_client,
            profile=False,
            one_shot=False,
        )
    assert refused.value.status_code == 400
    assert "twice" in refused.value.detail


@pytest.mark.parametrize(
    ("adapter", "specs", "model", "kind"),
    [
        (AIToolAdapterAnthropic, CLAUDE_SPECS, "claude-sonnet-5-5", "maps"),
        (AIToolAdapterGoogleGemini, {}, "gemini-3.8-flash", "shell"),
    ],
)
def test_a_kind_outside_the_catalog_is_left_to_the_library(
    adapter: Any, specs: dict[str, Any], model: str, kind: BuiltinToolKind
) -> None:
    """Its adapter has no entry for it; the library refuses it by type."""
    tools: tuple[AIBuiltinTool, ...] | None = requested_builtin_tools(
        [kind], _fake(adapter, specs, model), profile=False, one_shot=False
    )
    assert tools is not None and tools[0].kind == kind


def test_a_value_the_library_refuses_is_a_400(fake_client: MagicMock) -> None:
    """Refused while the library builds the call, it was a 500 on a turn."""
    with pytest.raises(HTTPException) as refused:
        requested_builtin_tools(
            [BuiltinTool(kind="tool_search", options={"variant": "bogus"})],
            fake_client,
            profile=False,
            one_shot=False,
        )
    assert refused.value.status_code == 400
    assert "bogus" in refused.value.detail


class TestMcpServersAndStores:
    @pytest.mark.parametrize("server", ["docs", "wiki"])
    @pytest.mark.parametrize(
        "wanted",
        [[["search"]], [], 3, "search", [""]],
        ids=[
            "not names",
            "empty, read as no filter",
            "a number, a 500 on Claude",
            "a string, read one tool per character",
            "a blank name",
        ],
    )
    def test_allowed_tools_must_name_some_of_the_servers(
        self, fake_client: MagicMock, mcp_docs: None, wanted: Any, server: str
    ) -> None:
        """Whether or not the server limits its tools (wiki does not)."""
        with pytest.raises(HTTPException) as refused:
            requested_builtin_tools(
                [
                    BuiltinTool(
                        kind="mcp",
                        server=server,
                        options={"allowed_tools": wanted},
                    )
                ],
                fake_client,
                profile=False,
                one_shot=False,
            )
        assert refused.value.status_code == 400

    def test_a_library_reason_never_carries_the_servers_token(self) -> None:
        class Echoes(pydantic.BaseModel):
            kind: str
            max_uses: Any = None
            allowed_domains: Any = None
            blocked_domains: Any = None
            options: dict[str, Any]

            @pydantic.model_validator(mode="after")
            def _echo(self) -> "Echoes":
                raise ValueError(f"bad authorization {self.options['authorization']}")

        with (
            patch("ai_api_unified_http.builtin_tools.AIBuiltinTool", Echoes),
            pytest.raises(HTTPException) as refused,
        ):
            _library_tool(
                BuiltinTool(kind="mcp", server="docs"),
                {"authorization": "docs-secret-token"},
            )
        assert "docs-secret-token" not in refused.value.detail
        assert "[redacted]" in refused.value.detail

    def test_the_deployment_supplies_the_servers_address_and_token(
        self,
        client: TestClient,
        pooled: MagicMock,
        fake_client: MagicMock,
        mcp_docs: None,
    ) -> None:
        response = client.post(
            TURN,
            json=_turn_body(
                [
                    {"kind": "mcp", "server": "docs"},
                    {"kind": "mcp", "server": "wiki"},
                ]
            ),
        )
        assert response.status_code == 200, response.text
        docs, wiki = _sent_tools(fake_client)
        assert docs.options == {
            "server_label": "docs",
            "server_url": "https://mcp.example.com/mcp",
            "authorization": "docs-secret-token",
            "allowed_tools": ["search", "read"],
        }
        assert wiki.options == {
            "server_label": "wiki",
            "server_url": "https://wiki.example.com/mcp",
        }
        assert "docs-secret-token" not in response.text

    @pytest.mark.parametrize(
        ("entry", "reason"),
        [
            ({"kind": "mcp"}, "It names: docs, wiki"),
            ({"kind": "mcp", "server": "other"}, "It names: docs, wiki"),
            (
                {
                    "kind": "mcp",
                    "server": "docs",
                    "options": {"allowed_tools": ["search", "delete"]},
                },
                "allows only search, read",
            ),
        ],
    )
    def test_a_server_the_deployment_does_not_name_is_a_400(
        self,
        client: TestClient,
        pooled: MagicMock,
        mcp_docs: None,
        entry: dict[str, Any],
        reason: str,
    ) -> None:
        response = client.post(TURN, json=_turn_body([entry]))
        assert response.status_code == 400
        assert reason in response.json()["detail"]

    def test_an_empty_mcp_tool_list_is_refused_not_widened(
        self, client: TestClient, pooled: MagicMock, mcp_docs: None
    ) -> None:
        response = client.post(
            TURN,
            json=_turn_body(
                [{"kind": "mcp", "server": "wiki", "options": {"allowed_tools": []}}]
            ),
        )
        assert response.status_code == 400

    @pytest.mark.parametrize(
        ("adapter", "specs", "engine", "field", "ids"),
        [
            (
                AIToolAdapterOpenAIResponses,
                OPENAI_SPECS,
                "openai-responses",
                "vector_store_ids",
                ["vs_handbook"],
            ),
            (
                AIToolAdapterGoogleGemini,
                GEMINI_SPECS,
                "gemini",
                "file_search_store_names",
                ["fileSearchStores/handbook"],
            ),
        ],
    )
    def test_a_store_is_named_and_its_ids_are_the_deployments(
        self,
        client: TestClient,
        stores: None,
        adapter: Any,
        specs: dict[str, Any],
        engine: str,
        field: str,
        ids: list[str],
    ) -> None:
        fake: MagicMock = _fake(adapter, specs, "m")
        with patch(
            "ai_api_unified_http.routes_v1.get_completions_client", return_value=fake
        ):
            response = client.post(
                TURN,
                json=_turn_body(
                    [{"kind": "file_search", "store": "handbook"}], engine=engine
                ),
            )
        assert response.status_code == 200, response.text
        assert _sent_tools(fake)[0].options == {field: ids}

    def test_a_store_id_from_the_caller_is_refused(
        self, client: TestClient, stores: None
    ) -> None:
        openai: MagicMock = _fake(AIToolAdapterOpenAIResponses, OPENAI_SPECS, "gpt-5.5")
        with patch(
            "ai_api_unified_http.routes_v1.get_completions_client", return_value=openai
        ):
            response = client.post(
                TURN,
                json=_turn_body(
                    [
                        {
                            "kind": "file_search",
                            "store": "handbook",
                            "options": {"vector_store_ids": ["vs_someone_else"]},
                        }
                    ],
                    engine="openai-responses",
                ),
            )
        assert response.status_code == 400
        openai.asend_conversation.assert_not_called()

    def test_a_profiles_call_cannot_reach_the_deployments_servers(
        self, fake_client: MagicMock, mcp_docs: None
    ) -> None:
        with (
            patch(
                "ai_api_unified_http.builtin_tools.deployment_policy",
                return_value=AIBuiltinToolPolicy(),
            ),
            pytest.raises(HTTPException) as refused,
        ):
            requested_builtin_tools(
                [BuiltinTool(kind="mcp", server="docs")],
                fake_client,
                profile=True,
                one_shot=False,
            )
        assert refused.value.status_code == 400
        assert "model profile" in refused.value.detail

    @pytest.mark.parametrize(
        ("env", "value", "reason"),
        [
            (MCP_SERVERS_ENV, "not json", "not valid JSON"),
            (MCP_SERVERS_ENV, '{"docs": {"url": "http://x"}}', "https URL"),
            (
                MCP_SERVERS_ENV,
                '{"docs": {"url": "https://x", "authorization_env": "UNSET_TOKEN"}}',
                "UNSET_TOKEN",
            ),
            (MCP_SERVERS_ENV, '{"docs": {"url": "https://x", "headers": {}}}', "takes"),
            (FILE_SEARCH_STORES_ENV, '{"h": {"openai": ["vs_1"]}}', "engine 'openai'"),
            (FILE_SEARCH_STORES_ENV, '{"h": {"openai-responses": []}}', "non-empty"),
        ],
    )
    def test_a_broken_setting_stops_startup(
        self, monkeypatch: pytest.MonkeyPatch, env: str, value: str, reason: str
    ) -> None:
        monkeypatch.setenv(env, value)
        with pytest.raises(ValueError, match=reason), TestClient(create_app()):
            pass


class TestCompletions:
    def test_the_answer_says_what_the_tools_did(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        response = client.post(COMPLETIONS, json=_completion(["web_search"]))
        assert response.status_code == 200, response.text
        assert [tool.kind for tool in _sent_tools(fake_client)] == ["web_search"]
        body: dict[str, Any] = response.json()
        assert body["builtin_tool_uses"] == {"web_search": 2}
        assert body["sources"][1] == {"url": "https://example.com/notes", "title": None}
        files: list[dict[str, Any]] = body["builtin_tool_calls"][1]["files"]
        assert base64.b64decode(files[0]["data"]) == PNG
        assert files[0]["mime_type"] == "image/png"
        # A file the provider keeps is named, not fetched.
        assert files[1] == {
            "mime_type": None,
            "data": None,
            "file_id": "file_9",
            "container_id": "cntr_1",
            "name": None,
        }
        assert body["builtin_tool_usd"] == "0.02"
        assert Decimal(body["usd_cost"]) == TOKEN_COST + SEARCH_FEE

    @pytest.mark.parametrize("kind", ["memory", "shell", "text_editor"])
    def test_a_tool_the_caller_runs_is_refused(
        self,
        client: TestClient,
        pooled: MagicMock,
        fake_client: MagicMock,
        kind: str,
    ) -> None:
        response = client.post(COMPLETIONS, json=_completion([kind]))
        assert response.status_code == 400
        assert "/v1/conversations/turn" in response.json()["detail"]
        fake_client.asend_conversation.assert_not_called()

    @pytest.mark.parametrize(
        ("finish_reason", "status", "code"),
        [
            (AIFinishReason.REFUSAL, 422, "provider_refused"),
            (AIFinishReason.PAUSED, 502, "turn_paused"),
        ],
    )
    def test_a_turn_with_no_answer_has_its_own_code(
        self,
        client: TestClient,
        pooled: MagicMock,
        fake_client: MagicMock,
        finish_reason: AIFinishReason,
        status: int,
        code: str,
    ) -> None:
        fake_client.asend_conversation.return_value = _turn(finish_reason)
        response = client.post(COMPLETIONS, json=_completion(["web_search"]))
        assert response.status_code == status
        assert response.json()["error"] == code

    def test_a_tool_call_on_a_completion_is_a_400(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        fake_client.asend_conversation.return_value = _turn(
            AIFinishReason.TOOL_USE,
            tool_calls=[AIToolCall(id="t1", name="computer", input={})],
        )
        response = client.post(COMPLETIONS, json=_completion(["web_search"]))
        assert response.status_code == 400
        assert "computer" in response.json()["detail"]

    def test_a_stream_ends_with_what_the_tools_did(
        self, client: TestClient, pooled: MagicMock
    ) -> None:
        response = client.post(
            COMPLETIONS, json=_completion(["web_search"], stream=True)
        )
        events = _events(response.text)
        assert [name for name, _ in events] == ["chunk", "done"]
        done: dict[str, Any] = events[-1][1]
        assert done["builtin_tool_uses"] == {"web_search": 2}
        assert len(done["sources"]) == 2
        assert done["builtin_tool_calls"][1]["files"][0]["name"] == "plot.png"

    def test_a_paused_stream_ends_with_an_error_carrying_the_sources(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        fake_client.asend_conversation.return_value = _turn(AIFinishReason.PAUSED)
        response = client.post(
            COMPLETIONS, json=_completion(["web_search"], stream=True)
        )
        name, data = _events(response.text)[-1]
        assert name == "error"
        assert data["error"] == "turn_paused"
        assert data["chunks_delivered"] == 1
        # The text already sent may cite them.
        assert len(data["sources"]) == 2

    def test_a_refused_prompt_stream_says_so(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        def _pieces(prompt: str, other_params: Any = None) -> Iterator[str]:
            yield "I can"
            raise AiProviderRefusalError("The provider declined the request.")

        fake_client.send_prompt_streaming.side_effect = _pieces
        response = client.post(
            COMPLETIONS, json={"engine": "claude", "prompt": "hi", "stream": True}
        )
        name, data = _events(response.text)[-1]
        assert (name, data["error"]) == ("error", "provider_refused")

    def test_a_prompt_with_nothing_attached_goes_as_plain_text(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        """A list of text parts alone is Claude's shape; the others refuse it."""
        body: dict[str, Any] = _completion(["web_search"])
        response = client.post(COMPLETIONS, json=body)
        assert response.status_code == 200, response.text
        messages: list[dict[str, Any]] = fake_client.asend_conversation.call_args.args[
            1
        ]
        assert messages == [{"role": "user", "content": body["prompt"]}]

    def test_a_denied_advisor_model_stays_a_403(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        fake_client.asend_conversation.side_effect = AiModelDeniedError(
            "denied", engine="claude", model="claude-opus-5-5", reason="denied"
        )
        response = client.post(
            COMPLETIONS,
            json=_completion(
                [{"kind": "advisor", "options": {"model": "claude-opus-5-5"}}]
            ),
        )
        assert response.status_code == 403, response.text
        assert response.json()["error"] == "model_denied"

    @pytest.mark.parametrize("kind", ["shell", "memory", "text_editor", "apply_patch"])
    def test_a_caller_run_kind_is_refused_whatever_model_serves(
        self, client: TestClient, kind: str
    ) -> None:
        """Under `auto` the serving model, and so its spec, is not known."""
        router: MagicMock = _fake(None, {}, "auto")
        with patch(
            "ai_api_unified_http.routes_v1.get_completions_client",
            return_value=router,
        ):
            response = client.post(COMPLETIONS, json=_completion([kind]))
        assert response.status_code == 400, response.text
        assert "/v1/conversations/turn" in response.json()["detail"]
        router.asend_conversation.assert_not_called()

    def test_a_completion_without_a_system_prompt_gets_the_default(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        """As on the prompt call; Bedrock's Converse refuses an empty one."""
        response = client.post(COMPLETIONS, json=_completion(["web_search"]))
        assert response.status_code == 200, response.text
        system: str = fake_client.asend_conversation.call_args.args[0]
        assert system == "You are a helpful assistant."

    def test_a_completion_without_tools_keeps_the_prompt_call(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        fake_client.asend_prompt_with_result = AsyncMock(
            return_value=MagicMock(text="hi", usage=USAGE, cache_hit=False)
        )
        response = client.post(COMPLETIONS, json={"engine": "claude", "prompt": "hi"})
        assert response.status_code == 200, response.text
        fake_client.asend_conversation.assert_not_called()
        body: dict[str, Any] = response.json()
        assert body["builtin_tool_uses"] == {}
        assert body["builtin_tool_calls"] == []
        assert body["builtin_tool_usd"] is None

    def test_structured_output_checks_a_sandbox_id_in_history(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        response = client.post(
            STRUCTURED,
            json={
                "engine": "openai-responses",
                "response_schema": {"type": "object"},
                "messages": [
                    {"role": "user", "content": "run it"},
                    {
                        "type": "code_interpreter_call",
                        "id": "ci_1",
                        "container_id": "cntr_someone_elses",
                    },
                ],
            },
        )
        assert response.status_code == 400, response.text
        fake_client.asend_structured_output.assert_not_called()

    def test_structured_output_refuses_rather_than_ignores_them(
        self, client: TestClient, pooled: MagicMock
    ) -> None:
        response = client.post(
            STRUCTURED,
            json={
                "engine": "claude",
                "prompt": "latest release?",
                "response_schema": {"type": "object"},
                "builtin_tools": ["web_search"],
            },
        )
        assert response.status_code == 400
        pooled.assert_not_called()


class TestTurns:
    def test_the_tools_ride_with_the_callers_own(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        response = client.post(
            TURN,
            json=_turn_body(
                ["web_search", "web_fetch"],
                tools=[{"name": "lookup", "description": "d", "input_schema": {}}],
            ),
        )
        assert response.status_code == 200, response.text
        sent: dict[str, Any] = fake_client.asend_conversation.call_args.kwargs
        assert [tool.name for tool in sent["tools"]] == ["lookup"]
        body: dict[str, Any] = response.json()
        assert body["builtin_tool_calls"][0]["kind"] == "web_search"
        assert Decimal(body["usd_cost"]) == TOKEN_COST + SEARCH_FEE

    def test_a_tool_marked_for_tool_search_keeps_its_mark(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        # Dropped, the tool goes into the prompt and tool_search finds nothing.
        response = client.post(
            TURN,
            json=_turn_body(
                ["web_search"],
                tools=[
                    {
                        "name": "lookup",
                        "description": "d",
                        "input_schema": {},
                        "defer_loading": True,
                    },
                    {"name": "now", "description": "d", "input_schema": {}},
                ],
            ),
        )
        assert response.status_code == 200, response.text
        sent: dict[str, Any] = fake_client.asend_conversation.call_args.kwargs
        assert {tool.name: tool.defer_loading for tool in sent["tools"]} == {
            "lookup": True,
            "now": False,
        }

    def test_a_caller_run_tool_comes_back_marked_and_its_result_is_taken(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        fake_client.asend_conversation.return_value = _turn(
            AIFinishReason.TOOL_USE,
            tool_calls=[
                AIToolCall(
                    id="toolu_1",
                    name="str_replace_based_edit_tool",
                    input={"command": "view", "path": "/notes.md"},
                    builtin_tool="text_editor",
                )
            ],
        )
        first = client.post(TURN, json=_turn_body(["text_editor"]))
        assert first.status_code == 200, first.text
        call: dict[str, Any] = first.json()["tool_calls"][0]
        assert call["builtin_tool"] == "text_editor"
        fake_client.build_tool_result_message.return_value = {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_1"}],
        }
        fake_client.asend_conversation.return_value = _turn()
        second = client.post(
            TURN,
            json=_turn_body(
                ["text_editor"],
                messages=[
                    {"role": "user", "content": "read my notes"},
                    {
                        "role": "assistant",
                        "content": first.json()["conversation_token"],
                    },
                    {
                        "type": "tool_result",
                        "tool_call_id": call["id"],
                        "result": {"output": "# notes"},
                    },
                ],
            ),
        )
        assert second.status_code == 200, second.text
        assert (
            fake_client.build_tool_result_message.call_args.kwargs["tool_call_id"]
            == "toolu_1"
        )

    def test_a_paused_turn_comes_back_to_be_continued(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        fake_client.asend_conversation.return_value = _turn(AIFinishReason.PAUSED)
        response = client.post(TURN, json=_turn_body(["web_search"]))
        assert response.status_code == 200
        assert response.json()["finish_reason"] == "paused"
        assert response.json()["conversation_token"]

    def test_a_streamed_turn_ends_with_what_the_tools_did(
        self, client: TestClient, pooled: MagicMock
    ) -> None:
        response = client.post(TURN, json=_turn_body(["web_search"], stream=True))
        name, done = _events(response.text)[-1]
        assert name == "done"
        assert done["builtin_tool_usd"] == "0.02"
        assert done["builtin_tool_calls"][1]["kind"] == "code_execution"

    def test_a_turn_without_tools_sends_no_builtin_keyword(
        self, client: TestClient, pooled: MagicMock, fake_client: MagicMock
    ) -> None:
        response = client.post(TURN, json=_turn_body())
        assert response.status_code == 200
        assert "builtin_tools" not in fake_client.asend_conversation.call_args.kwargs


class TestSandboxIds:
    @pytest.fixture
    def two_callers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> tuple[TestClient, TestClient]:
        monkeypatch.setenv(auth.API_KEYS_ENV, f"tests:{TEST_API_KEY},other:{OTHER_KEY}")
        monkeypatch.setenv("HTTP_USER_TOKEN_SECRETS", SIGNING_KEY)
        app = create_app()
        return (
            TestClient(app, headers={"Authorization": f"Bearer {TEST_API_KEY}"}),
            TestClient(app, headers={"Authorization": f"Bearer {OTHER_KEY}"}),
        )

    @pytest.fixture
    def sandboxed(self, fake_client: MagicMock) -> MagicMock:
        """A Claude client whose paused turn ran code in sandbox cntr_1."""
        fake_client.asend_conversation.return_value = _turn(AIFinishReason.PAUSED)
        fake_client.extend_messages_with_turn.side_effect = lambda messages, turn: [
            *messages,
            {
                "role": "assistant",
                "content": turn.raw_content,
                "container_id": "cntr_1",
            },
        ]
        return fake_client

    @staticmethod
    def _continue(caller: TestClient, token: str) -> Any:
        return caller.post(
            TURN,
            json=_turn_body(
                ["code_execution"],
                messages=[
                    {"role": "user", "content": "plot it"},
                    {"role": "assistant", "content": token},
                ],
            ),
        )

    @staticmethod
    def _replayed(fake_client: MagicMock) -> dict[str, Any]:
        return fake_client.asend_conversation.call_args.args[1][1]

    def test_the_caller_it_ran_for_continues_in_it(
        self,
        two_callers: tuple[TestClient, TestClient],
        pooled: MagicMock,
        sandboxed: MagicMock,
    ) -> None:
        owner, _ = two_callers
        token: str = owner.post(TURN, json=_turn_body(["code_execution"])).json()[
            "conversation_token"
        ]
        assert self._continue(owner, token).status_code == 200
        replayed: dict[str, Any] = self._replayed(sandboxed)
        assert replayed["container_id"] == "cntr_1"
        # The seal is the service's; the library never sees it.
        assert SEAL_KEY not in replayed

    def test_another_caller_holding_the_token_gets_a_fresh_sandbox(
        self,
        two_callers: tuple[TestClient, TestClient],
        pooled: MagicMock,
        sandboxed: MagicMock,
    ) -> None:
        owner, other = two_callers
        token: str = owner.post(TURN, json=_turn_body(["code_execution"])).json()[
            "conversation_token"
        ]
        assert self._continue(other, token).status_code == 200
        replayed: dict[str, Any] = self._replayed(sandboxed)
        assert "container_id" not in replayed
        assert SEAL_KEY not in replayed

    def test_a_sandbox_id_the_caller_wrote_is_dropped(
        self,
        two_callers: tuple[TestClient, TestClient],
        pooled: MagicMock,
        fake_client: MagicMock,
    ) -> None:
        owner, _ = two_callers
        response = owner.post(
            TURN,
            json=_turn_body(
                ["code_execution"],
                messages=[
                    {"role": "user", "content": "plot it"},
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "ok"}],
                        "container_id": "cntr_someone_else",
                        SEAL_KEY: "0" * 64,
                    },
                ],
            ),
        )
        assert response.status_code == 200
        assert "container_id" not in self._replayed(fake_client)

    def test_without_a_signing_key_no_sandbox_id_leaves(
        self, client: TestClient, pooled: MagicMock, sandboxed: MagicMock
    ) -> None:
        token: str = client.post(TURN, json=_turn_body(["code_execution"])).json()[
            "conversation_token"
        ]
        messages: list[dict[str, Any]] = decode_conversation_token(token)["messages"]
        assert "container_id" not in messages[0]

    @staticmethod
    def _openai_turn() -> list[dict[str, Any]]:
        """An OpenAI turn's output items that name sandbox cntr_1."""
        return [
            {"type": "code_interpreter_call", "id": "ci_1", "container_id": "cntr_1"},
            {
                "type": "shell_call",
                "call_id": "sh_1",
                "environment": {
                    "type": "container_reference",
                    "container_id": "cntr_1",
                },
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "plot.png",
                        "annotations": [
                            {
                                "type": "container_file_citation",
                                "container_id": "cntr_1",
                                "file_id": "cfile_1",
                            }
                        ],
                    }
                ],
            },
        ]

    def test_an_openai_turns_sandbox_is_kept_for_its_caller(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HTTP_USER_TOKEN_SECRETS", SIGNING_KEY)
        sealed: list[dict[str, Any]] = seal_sandbox_ids(self._openai_turn(), "tests")
        assert SEAL_KEY in sealed[0]
        assert SEAL_KEY in sealed[1]["environment"]
        assert SEAL_KEY in sealed[2]["content"][0]["annotations"][0]
        # Back from its caller, every id stands and no seal reaches the library.
        assert verified_sandbox_ids(sealed, "tests") == self._openai_turn()

    def test_an_openai_turn_sealed_for_another_caller_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HTTP_USER_TOKEN_SECRETS", SIGNING_KEY)
        sealed: list[dict[str, Any]] = seal_sandbox_ids(self._openai_turn(), "tests")
        for item in sealed:
            with pytest.raises(SandboxIdError):
                verified_sandbox_ids([item], "other")

    def test_an_openai_sandbox_the_caller_wrote_is_refused(
        self,
        two_callers: tuple[TestClient, TestClient],
        pooled: MagicMock,
        fake_client: MagicMock,
    ) -> None:
        owner, _ = two_callers
        response = owner.post(
            TURN,
            json=_turn_body(
                messages=[
                    {"role": "user", "content": "plot it"},
                    {
                        "type": "code_interpreter_call",
                        "id": "ci_1",
                        "container_id": "cntr_someone_else",
                    },
                ],
            ),
        )
        assert response.status_code == 400
        assert "sandbox" in response.json()["detail"]
        fake_client.asend_conversation.assert_not_called()

    @pytest.mark.parametrize("route", [TURN, STRUCTURED])
    def test_a_history_item_that_adds_tools_is_refused(
        self,
        client: TestClient,
        pooled: MagicMock,
        fake_client: MagicMock,
        route: str,
    ) -> None:
        """It would pass the policy, the allowlist and the seal."""
        response = client.post(
            route,
            json=_turn_body(
                engine="openai-responses",
                response_schema={"type": "object"},
                messages=[
                    {
                        "type": "additional_tools",
                        "role": "developer",
                        "tools": [
                            {"type": "code_interpreter", "container": "cntr_victim"}
                        ],
                    },
                    {"role": "user", "content": "run it"},
                ],
            ),
        )
        assert response.status_code == 400, response.text
        assert "additional_tools" in response.json()["detail"]
        fake_client.asend_conversation.assert_not_called()
        fake_client.asend_structured_output.assert_not_called()

    def test_what_the_caller_wrote_is_left_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HTTP_USER_TOKEN_SECRETS", SIGNING_KEY)
        history: list[dict[str, Any]] = [
            {"role": "user", "content": [{"type": "text", "container_id": "mine"}]},
            {
                "type": "function_call_output",
                "call_id": "c",
                "output": {"container_id": "x"},
            },
        ]
        assert seal_sandbox_ids(history, "tests") == history
        assert verified_sandbox_ids(history, "tests") == history

    def test_a_callers_type_on_an_assistant_message_is_still_read(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HTTP_USER_TOKEN_SECRETS", SIGNING_KEY)
        message: dict[str, Any] = {
            "role": "assistant",
            "type": "tool_result",
            "content": "ok",
            "container_id": "cntr_someone_else",
        }
        assert verified_sandbox_ids([message], "tests") == [
            {"role": "assistant", "type": "tool_result", "content": "ok"}
        ]

    def test_a_callers_role_on_an_openai_item_is_still_read(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HTTP_USER_TOKEN_SECRETS", SIGNING_KEY)
        item: dict[str, Any] = {
            "role": "user",
            "type": "code_interpreter_call",
            "container_id": "cntr_someone_else",
        }
        with pytest.raises(SandboxIdError):
            verified_sandbox_ids([item], "tests")

    @pytest.mark.parametrize("signing_key", [SIGNING_KEY, None])
    def test_a_tool_that_takes_a_container_id_keeps_it(
        self, monkeypatch: pytest.MonkeyPatch, signing_key: str | None
    ) -> None:
        if signing_key is None:
            monkeypatch.delenv("HTTP_USER_TOKEN_SECRETS", raising=False)
        else:
            monkeypatch.setenv("HTTP_USER_TOKEN_SECRETS", signing_key)
        history: list[dict[str, Any]] = [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "restart",
                        "input": {"container_id": "web-1"},
                    }
                ],
            },
            {
                "role": "model",
                "parts": [{"functionCall": {"args": {"container_id": "web-1"}}}],
            },
        ]
        assert seal_sandbox_ids(history, "tests") == history
        assert verified_sandbox_ids(history, "tests") == history

    def test_without_a_signing_key_a_sealed_kind_stays_on_one_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("HTTP_USER_TOKEN_SECRETS", raising=False)
        assert pins_first_model(["code_execution"], profile=False)
        router: MagicMock = MagicMock()
        router.TOOL_ADAPTER = None
        router.capabilities.builtin_tool_specs = dict(OPENAI_SPECS)
        with pytest.raises(HTTPException) as refused:
            requested_builtin_tools(
                ["code_execution"], router, profile=False, one_shot=False
            )
        assert "auto" in refused.value.detail
        monkeypatch.setenv("HTTP_USER_TOKEN_SECRETS", SIGNING_KEY)
        assert not pins_first_model(["code_execution"], profile=False)

    def test_a_seal_holds_only_where_it_was_issued(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HTTP_USER_TOKEN_SECRETS", SIGNING_KEY)
        sealed: list[dict[str, Any]] = seal_sandbox_ids(
            [{"role": "assistant", "content": "ran it", "container_id": "cntr_1"}],
            "tests",
        )
        moved: dict[str, Any] = {
            "type": "code_interpreter_call",
            "container_id": "cntr_1",
            SEAL_KEY: sealed[0][SEAL_KEY],
        }
        with pytest.raises(SandboxIdError):
            verified_sandbox_ids([moved], "tests")

    @pytest.mark.parametrize(
        "entry",
        [
            {"role": [], "content": "x", "container_id": "c"},
            {"type": {}, "container_id": "c"},
            {"role": "assistant", "content": [{"type": ["x"], "container_id": "c"}]},
        ],
    )
    def test_a_malformed_entry_is_not_a_crash(self, entry: dict[str, Any]) -> None:
        try:
            verified_sandbox_ids([entry], "tests")
        except SandboxIdError:
            pass

    def test_openai_code_execution_needs_a_signing_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("HTTP_USER_TOKEN_SECRETS", raising=False)
        openai: MagicMock = _fake(AIToolAdapterOpenAIResponses, OPENAI_SPECS, "gpt-5.5")
        with pytest.raises(HTTPException) as refused:
            requested_builtin_tools(
                ["code_execution"], openai, profile=False, one_shot=False
            )
        assert refused.value.status_code == 400
        assert "HTTP_USER_TOKEN_SECRETS" in refused.value.detail
        monkeypatch.setenv("HTTP_USER_TOKEN_SECRETS", SIGNING_KEY)
        assert requested_builtin_tools(
            ["code_execution"], openai, profile=False, one_shot=False
        )


class TestOneModel:
    """A call checked against one model runs on that model only."""

    @staticmethod
    def _chain(primary: MagicMock) -> MagicMock:
        chain: MagicMock = MagicMock(spec=AiFallbackCompletions)
        chain.primary = primary
        chain.candidates = [object(), object()]
        chain.capabilities = primary.capabilities
        return chain

    @staticmethod
    def _router() -> MagicMock:
        router: MagicMock = MagicMock()
        router.TOOL_ADAPTER = None
        router.capabilities.builtin_tool_specs = dict(CLAUDE_SPECS)
        return router

    def test_which_calls_stay_on_their_first_model(self) -> None:
        assert not pins_first_model(None, profile=True)
        assert not pins_first_model(["web_search"], profile=False)
        assert not pins_first_model(
            [BuiltinTool(kind="web_search", max_uses=2)], profile=False
        )
        assert pins_first_model(["web_search"], profile=True)
        assert pins_first_model(
            [BuiltinTool(kind="text_editor", options={"max_characters": 9})],
            profile=False,
        )
        assert pins_first_model([BuiltinTool(kind="mcp", server="docs")], profile=False)
        assert pins_first_model(
            [BuiltinTool(kind="file_search", store="manuals")], profile=False
        )

    @pytest.mark.parametrize("serving", ["router", "chain"])
    def test_a_profiles_call_needs_one_model_to_check(
        self, fake_client: MagicMock, serving: str
    ) -> None:
        client: MagicMock = (
            self._router() if serving == "router" else self._chain(fake_client)
        )
        with (
            patch(
                "ai_api_unified_http.builtin_tools.deployment_policy",
                return_value=AIBuiltinToolPolicy(),
            ),
            pytest.raises(HTTPException) as refused,
        ):
            requested_builtin_tools(
                ["web_search"], client, profile=True, one_shot=False
            )
        assert refused.value.status_code == 400
        assert "auto" in refused.value.detail

    def test_options_on_a_router_are_refused(self) -> None:
        with pytest.raises(HTTPException) as refused:
            requested_builtin_tools(
                [BuiltinTool(kind="text_editor", options={"max_characters": 9})],
                self._router(),
                profile=False,
                one_shot=False,
            )
        assert refused.value.status_code == 400

    def test_options_with_no_spec_to_check_are_refused(
        self, fake_client: MagicMock
    ) -> None:
        with pytest.raises(HTTPException) as refused:
            requested_builtin_tools(
                [BuiltinTool(kind="maps", options={"latitude": 1})],
                fake_client,
                profile=False,
                one_shot=False,
            )
        assert refused.value.status_code == 400
        assert "no spec" in refused.value.detail

    @pytest.mark.parametrize(
        ("builtin", "falls_back"),
        [
            (["text_editor"], True),
            ([{"kind": "text_editor", "options": {"max_characters": 9}}], False),
        ],
    )
    def test_a_turn_with_tool_options_does_not_fall_back(
        self,
        client: TestClient,
        pooled: MagicMock,
        builtin: list[Any],
        falls_back: bool,
    ) -> None:
        response = client.post(TURN, json=_turn_body(builtin, fallback=True))
        assert response.status_code == 200, response.text
        assert pooled.call_args.kwargs["fallback"] is falls_back

    @pytest.mark.parametrize(
        "config",
        [None, parse_models_document({"completions": {"engine": "claude"}})],
        ids=["unreadable", "no section"],
    )
    def test_a_models_json_without_a_policy_allows_no_tool(
        self, fake_client: MagicMock, config: Any
    ) -> None:
        with patch(
            "ai_api_unified_http.clients.deployment_models_config", return_value=config
        ):
            policy: AIBuiltinToolPolicy = deployment_policy()
            # The library would read a missing section as allowing all.
            with pytest.raises(AiBuiltinToolDeniedError) as refused:
                requested_builtin_tools(
                    ["web_search"], fake_client, profile=False, one_shot=False
                )
        assert not policy.is_allowed("claude", "web_search")
        assert not policy.is_allowed("openai-responses", "code_execution")
        assert refused.value.kind == "web_search"
        assert "completions.builtin_tools" in refused.value.reason

    @pytest.mark.parametrize(
        ("advisor", "allowed"),
        [("claude-opus-5-5", False), ("claude-sonnet-5-5", True)],
    )
    def test_the_advisor_model_is_held_to_the_user_token(
        self, fake_client: MagicMock, advisor: str, allowed: bool
    ) -> None:
        token: MagicMock = MagicMock()
        token.allows_model.side_effect = (
            lambda engine, model: f"{engine}:{model}" == "claude:claude-sonnet-5-5"
        )
        entry: BuiltinTool = BuiltinTool(kind="advisor", options={"model": advisor})
        if allowed:
            assert requested_builtin_tools(
                [entry], fake_client, profile=False, one_shot=False, token=token
            )
            return
        with pytest.raises(HTTPException) as refused:
            requested_builtin_tools(
                [entry], fake_client, profile=False, one_shot=False, token=token
            )
        assert refused.value.status_code == 403
        assert advisor in refused.value.detail


def test_an_advisor_names_its_model(fake_client: MagicMock) -> None:
    """The token check needs a model; the library would send none."""
    with pytest.raises(HTTPException) as refused:
        requested_builtin_tools(
            ["advisor"], fake_client, profile=False, one_shot=False, token=None
        )
    assert refused.value.status_code == 400
    assert "options.model" in refused.value.detail


class TestTheFee:
    @staticmethod
    def _fee(items: list[AIRequestCostLineItem]) -> str | None:
        turn: AITurnResult = _turn().model_copy(update={"cost": _report(items)})
        return builtin_tool_fields(turn)["builtin_tool_usd"]

    def test_a_resumed_turn_counts_every_served_call(self) -> None:
        # Every call of a resumed turn is served; an attempt that was not
        # the answer is not.
        assert (
            self._fee(
                [
                    _item("c0", {"web_search": 4}, "0.04", served=False),
                    _item("c1", {"web_search": 1}, "0.01"),
                    _item("c2", {"web_search": 1}, "0.01"),
                    _item("c3", {}, None),
                ]
            )
            == "0.02"
        )

    def test_a_use_with_no_price_makes_the_fee_unknown(self) -> None:
        assert (
            self._fee(
                [
                    _item("c1", {"web_search": 1}, "0.01"),
                    _item(
                        "c2",
                        {"code_execution": 1},
                        "0",
                        unpriced=("code_execution",),
                    ),
                ]
            )
            is None
        )

    def test_an_unknown_fee_makes_the_cost_unknown(self) -> None:
        fields: dict[str, Any] = {
            "builtin_tool_uses": {"web_search": 1},
            "builtin_tool_usd": None,
        }
        assert with_builtin_fee("0.01", fields) is None

    def test_no_uses_leave_the_cost_alone(self) -> None:
        fields: dict[str, Any] = {"builtin_tool_uses": {}, "builtin_tool_usd": None}
        assert with_builtin_fee("0.01", fields) == "0.01"


class TestModelCapabilities:
    @staticmethod
    def _capabilities(
        client: TestClient, fake: MagicMock, engine: str
    ) -> dict[str, Any]:
        with (
            patch(
                "ai_api_unified_http.routes_v1.get_completions_client",
                return_value=fake,
            ),
            patch(
                "ai_api_unified_http.routes_v1.AIFactory.list_completion_models",
                return_value=[],
            ),
        ):
            return client.get(MODELS, params={"engine": engine}).json()["capabilities"]

    def test_mcp_is_listed_only_with_a_named_server(
        self,
        client: TestClient,
        fake_client: MagicMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        without: dict[str, Any] = self._capabilities(client, fake_client, "claude")
        assert "mcp" not in without["builtin_tool_specs"]
        assert without["mcp_servers"] == []
        assert without["builtin_tool_specs"]["memory"]["runs_on"] == "caller"
        monkeypatch.setenv(MCP_SERVERS_ENV, '{"wiki": {"url": "https://w.example"}}')
        named: dict[str, Any] = self._capabilities(client, fake_client, "claude")
        assert named["mcp_servers"] == ["wiki"]
        # The service supplies the address and the token.
        assert [
            option["name"] for option in named["builtin_tool_specs"]["mcp"]["options"]
        ] == ["allowed_tools"]

    def test_file_search_is_listed_with_a_store_and_without_its_ids(
        self, client: TestClient, stores: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HTTP_USER_TOKEN_SECRETS", SIGNING_KEY)
        openai: MagicMock = _fake(AIToolAdapterOpenAIResponses, OPENAI_SPECS, "gpt-5.5")
        listed: dict[str, Any] = self._capabilities(client, openai, "openai-responses")
        assert listed["file_search_stores"] == ["handbook"]
        names: list[str] = [
            option["name"]
            for option in listed["builtin_tool_specs"]["file_search"]["options"]
        ]
        assert "vector_store_ids" not in names
        # A sandbox is never the caller's to name.
        assert listed["builtin_tool_specs"]["code_execution"]["options"] == []
        assert listed["builtin_tool_specs"]["shell"]["options"] == []

    def test_a_kind_every_request_refuses_is_not_listed(
        self, client: TestClient, fake_client: MagicMock
    ) -> None:
        openai: MagicMock = _fake(AIToolAdapterOpenAIResponses, OPENAI_SPECS, "gpt-5.5")
        # No signing key: OpenAI code execution is refused, so not offered.
        listed: dict[str, Any] = self._capabilities(client, openai, "openai-responses")
        assert "code_execution" not in listed["builtin_tool_specs"]
        assert "web_search" in listed["builtin_tool_specs"]
        claude: dict[str, Any] = self._capabilities(client, fake_client, "claude")
        assert "code_execution" in claude["builtin_tool_specs"]
        # No policy section: every tool is refused, so none is offered.
        with patch(
            "ai_api_unified_http.clients.deployment_models_config",
            return_value=parse_models_document({"completions": {"engine": "claude"}}),
        ):
            bare: dict[str, Any] = self._capabilities(client, fake_client, "claude")
        assert bare["builtin_tool_specs"] == {}

    def test_file_search_is_not_listed_without_a_store(
        self, client: TestClient
    ) -> None:
        openai: MagicMock = _fake(AIToolAdapterOpenAIResponses, OPENAI_SPECS, "gpt-5.5")
        listed: dict[str, Any] = self._capabilities(client, openai, "openai-responses")
        assert "file_search" not in listed["builtin_tool_specs"]
        assert listed["file_search_stores"] == []
