# tests/test_call_options.py

"""
The router options and provider settings a request may set for one call.

The router here is the library's own, built from a models document, with only
the OpenAI SDK replaced. What a test reads is the request that would have
reached the provider, so an option the library does not take off shows up.
"""

from collections.abc import Iterator
from decimal import Decimal
from typing import Any
from unittest.mock import patch

import pytest
from ai_api_unified import AIFactory
from ai_api_unified.ai_models_config import parse_models_document
from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletion

from ai_api_unified_http.app import create_app
from ai_api_unified_http.auth import AUTH_DISABLED_ENV
from ai_api_unified_http.call_options import (
    PROVIDER_SETTINGS,
    CallOptionError,
    checked_provider_settings,
)

COMPLETIONS: str = "/v1/completions"
STRUCTURED: str = "/v1/structured"
TURN: str = "/v1/conversations/turn"
PREVIEW: str = "/v1/route/preview"
SDK: str = "openai.resources.chat.completions"
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"n": {"type": "integer"}},
    "required": ["n"],
}
BODIES: dict[str, dict[str, Any]] = {
    COMPLETIONS: {"prompt": "What is 2 + 2?"},
    STRUCTURED: {"prompt": "What is 2 + 2?", "response_schema": SCHEMA},
    TURN: {
        "system_prompt": "Be brief.",
        "messages": [{"role": "user", "content": "What is 2 + 2?"}],
    },
}
TUNED: list[str] = [STRUCTURED, TURN]


def _model(name: str) -> dict[str, str]:
    return {"engine": "openai", "model": name}


DOCUMENT: dict[str, Any] = {
    # Off: it asks the provider which models it has.
    "model_check": {"mode": "off"},
    "completions": {
        "engine": "openai",
        "model": "gpt-6-luna",
        "fallbacks": ["openai:gpt-5.6-luna"],
    },
    "router": {
        "tiers": [
            {"name": "easy", "candidates": [_model("gpt-5.4-mini")]},
            {"name": "medium", "candidates": [_model("gpt-6.1-terra")]},
            {"name": "hard", "candidates": [_model("gpt-6.2-sol")]},
        ]
    },
}


@pytest.fixture
def sent() -> Iterator[list[dict[str, Any]]]:
    """Each request that would have reached OpenAI."""
    requests: list[dict[str, Any]] = []

    async def create(_: Any, **request: Any) -> ChatCompletion:
        requests.append(request)
        return ChatCompletion.model_validate(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": request["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"n": 4}'},
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                },
            }
        )

    def refuse(_: Any, **__: Any) -> None:
        raise AssertionError("a buffered route made a synchronous call")

    with (
        patch(f"{SDK}.AsyncCompletions.create", create),
        patch(f"{SDK}.Completions.create", refuse),
    ):
        yield requests


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """The app, with `auto` on the router and a named engine on a plain chain."""
    monkeypatch.setenv(AUTH_DISABLED_ENV, "true")
    document: Any = parse_models_document(DOCUMENT)
    keys: dict[str, Any] = {
        "api_keys": {"openai": "sk-test-not-real"},
        "credential_id": "test-call-options",
    }
    router: Any = AIFactory.get_ai_completions_client(config=document, **keys)
    plain: Any = AIFactory.get_ai_completions_client(
        config=document.model_copy(update={"router": None}), **keys
    )

    def getter(engine: str, model: str | None = None, **_: Any) -> Any:
        return router if engine == "auto" else plain

    monkeypatch.setenv("AI_MODEL_CHECK", "off")
    with patch(
        "ai_api_unified_http.routes_v1.get_completions_client", side_effect=getter
    ):
        yield TestClient(create_app())


def _post(client: TestClient, path: str, **fields: Any) -> Any:
    return client.post(path, json={"engine": "auto", **BODIES[path], **fields})


class TestRouting:
    @pytest.mark.parametrize("path", list(BODIES))
    def test_a_call_goes_to_the_tier_it_names(
        self, client: TestClient, sent: list[dict[str, Any]], path: str
    ) -> None:
        response = _post(client, path, route="HARD")
        assert response.status_code == 200, response.text
        [request] = sent
        assert request["model"] == "gpt-6.2-sol"
        body: dict[str, Any] = response.json()
        assert (body["route_tier"], body["route_method"]) == ("hard", "override")
        assert body["model"] == "gpt-6.2-sol"
        assert body["calls"][-1]["route_tier"] == "hard"

    @pytest.mark.parametrize("path", list(BODIES))
    def test_default_is_the_routers_default_chain(
        self, client: TestClient, sent: list[dict[str, Any]], path: str
    ) -> None:
        assert _post(client, path, route="default").status_code == 200
        assert sent[0]["model"] == "gpt-6-luna"

    @pytest.mark.parametrize("path", list(BODIES))
    def test_a_pin_answers_on_that_model_and_says_so(
        self, client: TestClient, sent: list[dict[str, Any]], path: str
    ) -> None:
        response = _post(client, path, pin="openai:gpt-6.1-terra")
        assert response.status_code == 200, response.text
        assert [request["model"] for request in sent] == ["gpt-6.1-terra"]
        body: dict[str, Any] = response.json()
        assert body["model_pin"] == "openai:gpt-6.1-terra"
        assert body["route_method"] == "model_pin"

    @pytest.mark.parametrize("path", TUNED)
    def test_a_floor_raises_the_pick(
        self, client: TestClient, sent: list[dict[str, Any]], path: str
    ) -> None:
        response = _post(client, path, route_floor="medium", route_ceiling="hard")
        assert response.status_code == 200, response.text
        assert sent[0]["model"] == "gpt-6.1-terra"
        assert response.json()["route_method"] == "floor"

    @pytest.mark.parametrize("path", TUNED)
    def test_no_option_reaches_the_provider(
        self, client: TestClient, sent: list[dict[str, Any]], path: str
    ) -> None:
        _post(client, path, route_floor="easy", route_ceiling="hard")
        _post(client, path, route="easy")
        _post(client, path, pin="gpt-6.1-terra")
        assert len(sent) == 3
        for request in sent:
            assert not {"route", "route_floor", "route_ceiling", "pin"} & set(request)

    @pytest.mark.parametrize("path", list(BODIES))
    @pytest.mark.parametrize(
        ("fields", "reason"),
        [
            ({"route": "impossible"}, "is not a tier of this router"),
            ({"pin": "openai:gpt-made-up"}, "is not one of this router's models"),
            ({"pin": "gpt-6.1-terra", "route": "hard"}, "cannot be sent with route"),
        ],
    )
    def test_a_choice_the_router_does_not_have_is_refused(
        self,
        client: TestClient,
        sent: list[dict[str, Any]],
        path: str,
        fields: dict[str, str],
        reason: str,
    ) -> None:
        response = _post(client, path, **fields)
        assert response.status_code == 400, response.text
        assert reason in response.json()["detail"]
        assert sent == []

    @pytest.mark.parametrize("path", TUNED)
    def test_a_floor_above_the_ceiling_is_refused(
        self, client: TestClient, sent: list[dict[str, Any]], path: str
    ) -> None:
        response = _post(client, path, route_floor="hard", route_ceiling="easy")
        assert response.status_code == 400, response.text
        assert "is above route_ceiling" in response.json()["detail"]
        assert sent == []

    @pytest.mark.parametrize("path", list(BODIES))
    @pytest.mark.parametrize("fields", [{"route": "hard"}, {"pin": "gpt-6.1-terra"}])
    def test_a_named_engine_takes_none_of_them(
        self,
        client: TestClient,
        sent: list[dict[str, Any]],
        path: str,
        fields: dict[str, str],
    ) -> None:
        # Only a router takes these off; sent on, they reach the provider.
        response = _post(client, path, engine="openai", **fields)
        assert response.status_code == 400, response.text
        assert "engine 'auto'" in response.json()["detail"]
        assert sent == []

    @pytest.mark.parametrize("path", [COMPLETIONS, TURN])
    def test_a_stream_takes_no_pin(
        self, client: TestClient, sent: list[dict[str, Any]], path: str
    ) -> None:
        response = _post(client, path, pin="gpt-6.1-terra", stream=True)
        assert response.status_code == 400, response.text
        assert "streamed" in response.json()["detail"]
        assert sent == []

    def test_made_up_pins_add_nothing_to_the_shared_router(
        self, client: TestClient, sent: list[dict[str, Any]]
    ) -> None:
        # The library would build and keep a client for each.
        for number in range(5):
            _post(client, TURN, pin=f"openai:made-up-{number}")
        with patch(
            "ai_api_unified_http.routes_v1.routing_options", return_value={}
        ) as seen:
            _post(client, TURN)
        router: Any = seen.call_args.args[0]
        assert [one.model for one in router.default_client.candidates] == [
            "gpt-6-luna",
            "gpt-5.6-luna",
        ]


class TestPreview:
    def test_it_names_the_model_and_calls_none(
        self, client: TestClient, sent: list[dict[str, Any]]
    ) -> None:
        response = client.post(
            PREVIEW,
            json={
                "engine": "auto",
                "messages": BODIES[TURN]["messages"],
                "route_floor": "hard",
                "max_response_tokens": 1000,
            },
        )
        assert response.status_code == 200, response.text
        body: dict[str, Any] = response.json()
        assert (body["tier"], body["method"]) == ("hard", "floor")
        assert (body["engine"], body["model"]) == ("openai", "gpt-6.2-sol")
        assert body["max_output_tokens"] == 1000
        assert body["input_token_source"] == "estimated"
        assert Decimal(body["usd_max"]) > Decimal(body["usd_input"]) > 0
        assert Decimal(body["usd_cost"]) == 0
        assert body["request_id"]
        assert sent == []

    def test_a_named_engine_previews_itself(
        self, client: TestClient, sent: list[dict[str, Any]]
    ) -> None:
        body: dict[str, Any] = client.post(
            PREVIEW, json={"engine": "openai", "prompt": "hi"}
        ).json()
        assert (body["tier"], body["method"]) == (None, "direct")
        assert body["model"] == "gpt-6-luna"
        assert sent == []

    @pytest.mark.parametrize(
        ("fields", "reason"),
        [
            ({}, "Provide prompt or messages"),
            ({"prompt": "hi", "route": "impossible"}, "is not a tier"),
            ({"prompt": "hi", "engine": "openai", "route": "hard"}, "engine 'auto'"),
        ],
    )
    def test_a_preview_that_cannot_be_made_is_refused(
        self, client: TestClient, fields: dict[str, str], reason: str
    ) -> None:
        response = client.post(PREVIEW, json={"engine": "auto", **fields})
        assert response.status_code == 400, response.text
        assert reason in response.json()["detail"]


class TestClassifyingAConversation:
    def test_the_route_endpoint_takes_messages(
        self, client: TestClient, sent: list[dict[str, Any]]
    ) -> None:
        response = client.post(
            "/v1/route",
            json={
                "router": {**DOCUMENT["router"], "default_tier": "easy"},
                "messages": BODIES[TURN]["messages"],
                "provider_options": {"route": "medium"},
            },
        )
        assert response.status_code == 200, response.text
        assert response.json()["tier"] == "medium"
        assert sent == []

    def test_it_needs_a_prompt_or_messages(self, client: TestClient) -> None:
        response = client.post("/v1/route", json={"router": DOCUMENT["router"]})
        assert response.status_code == 400
        assert "Provide prompt or messages" in response.json()["detail"]


class TestProviderSettings:
    @pytest.mark.parametrize("path", TUNED)
    def test_an_allowed_setting_reaches_the_provider(
        self, client: TestClient, sent: list[dict[str, Any]], path: str
    ) -> None:
        response = _post(
            client,
            path,
            engine="openai",
            provider_options={"top_p": 0.4, "seed": 7, "stop": ["END"]},
        )
        assert response.status_code == 200, response.text
        [request] = sent
        assert (request["top_p"], request["seed"]) == (0.4, 7)
        assert request["stop"] == ["END"]

    @pytest.mark.parametrize("path", TUNED)
    @pytest.mark.parametrize(
        "name",
        [
            # Each would get round a check made on the request's own field,
            # reach another caller's data, or cost more than is recorded.
            "messages",
            "system",
            "input",
            "model",
            "tools",
            "mcp_servers",
            "container",
            "previous_response_id",
            "conversation",
            "extra_body",
            "extra_headers",
            "store",
            "service_tier",
            "metadata",
            "fallback",
        ],
    )
    def test_any_other_name_is_refused(
        self, client: TestClient, sent: list[dict[str, Any]], path: str, name: str
    ) -> None:
        response = _post(client, path, engine="openai", provider_options={name: "x"})
        assert response.status_code == 400, response.text
        assert name in response.json()["detail"]
        assert sent == []

    @pytest.mark.parametrize("value", [{"a": 1}, [{"a": 1}], [1], None])
    def test_a_setting_takes_no_object(self, value: Any) -> None:
        with pytest.raises(CallOptionError, match="takes a number"):
            checked_provider_settings({"stop": value})

    def test_a_setting_with_its_own_field_is_named(self) -> None:
        with pytest.raises(CallOptionError, match="'max_response_tokens' field"):
            checked_provider_settings({"max_tokens": 5})

    def test_the_schema_lists_what_is_allowed(self, client: TestClient) -> None:
        schemas: dict[str, Any] = client.get("/openapi.json").json()["components"][
            "schemas"
        ]
        text: str = schemas["ConversationTurnRequest"]["properties"][
            "provider_options"
        ]["description"]
        for name in PROVIDER_SETTINGS:
            assert f"`{name}`" in text
