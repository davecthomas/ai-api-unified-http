# tests/test_request_tags.py

"""
A client's own tags on the log and cost events its calls emit.

Every route that calls a model takes `tags`, checked by the library's rules
before anything is spent, plus the names this service sets itself. The tags
must reach the library call wherever it runs: inside the route, through a
stream produced after the route returned, and beside the model profile's own
tags. OpenAI's `metadata` is read as tags, and never refused over them.

Tests marked `needs_tags` run on ai-api-unified 4.11.0 and later, which checks
tags; `before_tags` covers an earlier library, which refuses tags and serves
everything else as before.
"""

import logging
from collections.abc import Iterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest
from ai_api_unified import AIFinishReason, AITokenUsage, AITurnResult
from ai_api_unified.middleware import (
    get_observability_context,
    reset_observability_context,
    set_observability_context,
)
from fastapi.testclient import TestClient

from ai_api_unified_http import request_tags
from ai_api_unified_http.app import create_app
from ai_api_unified_http.caller_context import TEAM_ID_HEADER
from ai_api_unified_http.request_tags import (
    InvalidTagsError,
    apply_metadata_tags,
    checked_tags,
)

# conftest.py's key; tests are not a package, so it is restated here.
TEST_API_KEY: str = "test-suite-key"
AUTH: dict[str, str] = {"Authorization": f"Bearer {TEST_API_KEY}"}

needs_tags = pytest.mark.skipif(
    not request_tags.tags_supported(), reason="the library predates tags (4.11.0)"
)
before_tags = pytest.mark.skipif(
    request_tags.tags_supported(), reason="the library checks tags"
)

# The least body each tagged route takes, so its tags decide the answer.
BODIES: dict[str, dict[str, Any]] = {
    "/v1/completions": {"engine": "claude", "prompt": "hi"},
    "/v1/structured": {"engine": "claude", "prompt": "hi", "response_schema": {}},
    "/v1/conversations/turn": {
        "engine": "claude",
        "system_prompt": "",
        "messages": [{"role": "user", "content": "hi"}],
    },
    "/v1/embeddings": {"engine": "openai", "inputs": ["hi"]},
    "/v1/tokens/count": {"engine": "claude", "prompt": "hi"},
    "/v1/embeddings/multimodal": {"engine": "google-gemini", "text": "hi"},
    "/v1/route/preview": {"engine": "claude", "prompt": "hi"},
    "/v1/batches": {
        "engine": "claude",
        "requests": [{"custom_id": "a", "prompt": "hi"}],
    },
    "/v1/images": {"prompt": "a sunset"},
    "/v1/videos": {"prompt": "a sunset"},
    "/v1/speech": {"text": "hi"},
    "/v1/speech/stream": {"text": "hi"},
    "/v1/speech/dialogue": {
        "turns": [{"speaker": "Ann", "text": "hi"}],
        "speaker_voices": {"Ann": "Kore"},
    },
    "/v1/speech/dialogue/stream": {
        "turns": [{"speaker": "Ann", "text": "hi"}],
        "speaker_voices": {"Ann": "Kore"},
    },
    "/v1/transcriptions": {"audio_base64": "AAAA", "mime_type": "audio/wav"},
    "/v1/route": {"router": {}, "prompt": "hi"},
    "/v1/classify/choice": {
        "text": "hi",
        "choices": [{"value": "a"}, {"value": "b"}],
    },
    "/v1/classify/predicate": {"text": "hi", "instructions": "Is it a greeting?"},
    "/v1/classify/score": {"text": "hi", "levels": [{"label": "a"}, {"label": "b"}]},
}

TURN: AITurnResult = AITurnResult(
    text="hello",
    tool_calls=[],
    finish_reason=AIFinishReason.COMPLETE,
    raw_content=[{"type": "text", "text": "hello"}],
    usage=AITokenUsage(input_tokens=3, output_tokens=2, total_tokens=5),
)


def _tags_now() -> dict[str, str]:
    """The tags the library would stamp on an event emitted here."""
    return dict(get_observability_context().tags or {})


@pytest.fixture
def seen() -> list[dict[str, str]]:
    """The tags each library call saw, in call order."""
    return []


@pytest.fixture
def library(seen: list[dict[str, str]]) -> Iterator[MagicMock]:
    """A completions client that records the tags inside each call."""
    fake = MagicMock()
    fake.capabilities.pricing = None

    def count(prompt: str) -> int:
        seen.append(_tags_now())
        return 7

    async def converse(*args: Any, **kwargs: Any) -> AITurnResult:
        seen.append(_tags_now())
        return TURN

    def stream(*args: Any, **kwargs: Any) -> Iterator[str]:
        # Read at each step: the steps run after the route has returned.
        for piece in ("he", "llo"):
            seen.append(_tags_now())
            yield piece

    fake.count_tokens = MagicMock(side_effect=count)
    fake.asend_conversation = AsyncMock(side_effect=converse)
    fake.send_prompt_streaming = MagicMock(side_effect=stream)
    with patch(
        "ai_api_unified_http.routes_v1.get_completions_client", return_value=fake
    ):
        yield fake


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


def _post(client: TestClient, path: str, tags: Any, **headers: str) -> Any:
    return client.post(
        path, json={**BODIES[path], "tags": tags}, headers={**AUTH, **headers}
    )


class TestEveryModelRouteTakesTags:
    def test_the_table_names_every_tagged_route(self, client: TestClient) -> None:
        # A new model route that takes tags must refuse bad ones too, which
        # the next test checks for every route this table names.
        spec: dict[str, Any] = client.get("/openapi.json").json()
        schemas: dict[str, Any] = spec["components"]["schemas"]
        tagged: set[str] = set()
        for path, operations in spec["paths"].items():
            for operation in operations.values():
                content = operation.get("requestBody", {}).get("content", {})
                for media in content.values():
                    name: str = media["schema"].get("$ref", "").rsplit("/", 1)[-1]
                    if "tags" in schemas.get(name, {}).get("properties", {}):
                        tagged.add(path)
        # A run grant's tags are the issuer's, set once for the whole run.
        tagged.discard("/v1/run-grants")
        assert tagged == set(BODIES)

    @pytest.mark.parametrize("path", sorted(BODIES))
    def test_a_refused_tag_is_a_400_before_anything_is_built(
        self, client: TestClient, path: str
    ) -> None:
        # No client is patched: the refusal comes before any is built, so a
        # bad tag costs no provider call.
        response = _post(client, path, {"team": "elsewhere"})
        assert response.status_code == 400, response.text
        assert response.json()["error"] == "invalid_tags"

    def test_no_tags_and_empty_tags_are_no_tags(self) -> None:
        # On every library: the existing suite, which sends none, is the
        # proof that a request without tags is served as it always was.
        assert checked_tags(None) == {}
        assert checked_tags({}) == {}


@needs_tags
class TestTagsReachTheLibrary:
    def test_a_buffered_call_carries_them_beside_the_headers(
        self, client: TestClient, library: MagicMock, seen: list
    ) -> None:
        response = _post(
            client,
            "/v1/tokens/count",
            {"customer_id": "c-42", "attempt": 2, "beta": True},
            **{TEAM_ID_HEADER: "growth"},
        )
        assert response.status_code == 200, response.text
        [tags] = seen
        assert tags["customer_id"] == "c-42"
        assert tags["attempt"] == "2"
        assert tags["beta"] == "true"
        assert tags["team"] == "growth"

    def test_a_stream_carries_them_after_the_route_returns(
        self, client: TestClient, library: MagicMock, seen: list
    ) -> None:
        body: dict[str, Any] = {
            **BODIES["/v1/completions"],
            "stream": True,
            "tags": {"customer_id": "c-42"},
        }
        response = client.post("/v1/completions", json=body, headers=AUTH)
        assert response.status_code == 200
        assert "event: done" in response.text
        assert len(seen) == 2
        assert all(tags["customer_id"] == "c-42" for tags in seen)

    def test_they_end_with_the_request(
        self, client: TestClient, library: MagicMock, seen: list
    ) -> None:
        _post(client, "/v1/tokens/count", {"customer_id": "c-42"})
        _post(client, "/v1/tokens/count", None)
        assert "customer_id" in seen[0]
        assert "customer_id" not in seen[1]


@needs_tags
class TestRefusals:
    @pytest.mark.parametrize(
        ("tags", "tag"),
        [
            ({"Customer": "c-42"}, "Customer"),
            ({"customer_id": ""}, "customer_id"),
            ({"customer_id": "x" * 129}, "customer_id"),
            ({"customer_id": "line\nbreak"}, "customer_id"),
            ({"customer_id": {"nested": 1}}, "customer_id"),
            ({"customer_id": [1, 2]}, "customer_id"),
            ({"session_id": "s"}, "session_id"),
            ({"project": "p"}, "project"),
            ({"run_id": "r"}, "run_id"),
            ({"profile_id": "p"}, "profile_id"),
            ({"credential_ref": "c"}, "credential_ref"),
            ({"tenant": "t"}, "tenant"),
            ({"purpose": "p"}, "purpose"),
        ],
    )
    def test_the_400_names_the_tag(
        self, client: TestClient, tags: dict[str, Any], tag: str
    ) -> None:
        response = _post(client, "/v1/tokens/count", tags)
        assert response.status_code == 400
        body: dict[str, Any] = response.json()
        assert body["error"] == "invalid_tags"
        assert body["tag"] == tag

    def test_an_integer_too_long_for_text_is_a_400_not_a_500(
        self, client: TestClient
    ) -> None:
        # Python refuses to turn an int of over 4300 digits into text; the
        # body is written by hand, since json.dumps refuses it too. Today
        # the body parser refuses it first; the library would name the tag.
        body: str = (
            '{"engine": "claude", "prompt": "hi", "tags": {"attempt": '
            + "9" * 5000
            + "}}"
        )
        response = client.post(
            "/v1/tokens/count",
            content=body,
            headers={**AUTH, "Content-Type": "application/json"},
        )
        assert 400 <= response.status_code < 500, response.text

    def test_too_many_names_no_tag(self, client: TestClient) -> None:
        tags: dict[str, str] = {f"t{number}": "v" for number in range(21)}
        body: dict[str, Any] = _post(client, "/v1/tokens/count", tags).json()
        assert body["error"] == "invalid_tags"
        assert "tag" not in body

    def test_a_tag_already_on_the_request_cannot_be_replaced(self) -> None:
        # A run grant's own tags are in the context before the route runs.
        token = set_observability_context(tags={"customer_id": "from-grant"})
        try:
            with pytest.raises(InvalidTagsError) as refused:
                checked_tags({"customer_id": "from-sandbox"})
        finally:
            reset_observability_context(token)
        assert refused.value.tag == "customer_id"

    def test_other_errors_keep_the_body_they_had(self, client: TestClient) -> None:
        response = client.post(
            "/v1/tokens/count", json={"engine": "claude"}, headers=AUTH
        )
        assert response.status_code == 422


@before_tags
class TestBeforeLibraryTags:
    def test_tags_are_refused_and_say_why(self, client: TestClient) -> None:
        response = _post(client, "/v1/tokens/count", {"customer_id": "c-42"})
        assert response.status_code == 400
        body: dict[str, Any] = response.json()
        assert body["error"] == "invalid_tags"
        assert request_tags.TAGS_LIBRARY_VERSION in body["detail"]
        assert "tag" not in body

    def test_metadata_is_left_alone(self) -> None:
        assert apply_metadata_tags({"customer_id": "c-42"}) == {}


@needs_tags
class TestOpenAIMetadata:
    @pytest.fixture
    def sdk(self, client: TestClient) -> openai.OpenAI:
        return openai.OpenAI(
            base_url="http://testserver/openai/v1",
            api_key=TEST_API_KEY,
            http_client=client,
            max_retries=0,
        )

    def test_chat_metadata_is_the_calls_tags(
        self, sdk: openai.OpenAI, library: MagicMock, seen: list
    ) -> None:
        sdk.chat.completions.create(
            model="claude",
            messages=[{"role": "system", "content": "Be brief."}]
            + [{"role": "user", "content": "hi"}],
            metadata={"customer_id": "c-42"},
        )
        assert seen[0]["customer_id"] == "c-42"

    def test_responses_metadata_is_the_calls_tags(
        self, sdk: openai.OpenAI, library: MagicMock, seen: list
    ) -> None:
        sdk.responses.create(
            model="claude",
            input="hi",
            instructions="Be brief.",
            metadata={"customer_id": "c-42"},
        )
        assert seen[0]["customer_id"] == "c-42"

    @pytest.mark.parametrize(
        "metadata",
        [{"CustomerId": "c-42"}, {"customer_id": "x" * 300}, {"team": "elsewhere"}],
    )
    def test_metadata_the_rules_refuse_is_left_off_not_refused(
        self,
        sdk: openai.OpenAI,
        library: MagicMock,
        seen: list,
        metadata: dict[str, str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # OpenAI accepts all of these, so a client written for it must not
        # start failing here.
        with caplog.at_level(logging.WARNING, logger=request_tags.__name__):
            response = sdk.chat.completions.create(
                model="claude",
                messages=[{"role": "system", "content": "Be brief."}]
                + [{"role": "user", "content": "hi"}],
                metadata=metadata,
            )
        assert response.choices[0].message.content == "hello"
        assert not set(metadata) & set(seen[0])
        [record] = [r for r in caplog.records if r.name == request_tags.__name__]
        # The rule is logged, never the value.
        assert "x" * 300 not in record.getMessage()

    def test_metadata_that_is_not_an_object_is_left_off(self) -> None:
        assert apply_metadata_tags("customer-42") == {}
        assert apply_metadata_tags(None) == {}
