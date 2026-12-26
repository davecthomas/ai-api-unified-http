# tests/test_request_record.py

"""
The request record on every answer (library 4.27.0).

Three promises are under test:

- Every HTTP request has an id, returned as `X-Request-Id` and as
  `request_id` in the body, and it is the `request_id` of the record the
  library writes for the request's provider calls.
- A caller with a service API key chooses that id.
- An answer says which model answered and what every call cost, from the
  library's own record.

The fakes below do what a library call does: open the library's request
with `request_cost_scope` and record a priced call on it. Nothing reaches a
provider.
"""

import json
import re
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from ai_api_unified import (
    AIConversationStreamEvent,
    AIFinishReason,
    AIPromptResult,
    AiProviderRequestError,
    AIRequestCostReport,
    AIThinkingLevel,
    AITokenUsage,
    AITurnResult,
    get_model_catalog,
)
from ai_api_unified.middleware import get_observability_context
from ai_api_unified.middleware.request_cost import (
    AIRequestCostLineItem,
    request_cost_scope,
)
from ai_api_unified.thinking import AIThinkingResolution
from fastapi.testclient import TestClient

from ai_api_unified_http import artifacts, openai_compat, request_record
from ai_api_unified_http.app import create_app
from ai_api_unified_http.auth import AUTH_DISABLED_ENV
from ai_api_unified_http.request_record import (
    REQUEST_ID_HEADER,
    adopt_caller_request_id,
    collected_records,
    current_request_id,
    media_outcome_fields,
    record_fields,
    supplied_request_id,
)
from ai_api_unified_http.request_tags import InvalidTagsError, checked_purpose
from ai_api_unified_http.schemas import (
    CompletionResponse,
    ConversationTurnResponse,
    EmbeddingsResponse,
    ErrorResponse,
    ImageResponse,
    JobResponse,
    RequestRecord,
    RouteResponse,
    SpeechResponse,
    StructuredResponse,
    TranscriptionResponse,
)
from ai_api_unified_http.user_tokens import USER_TOKEN_SECRETS_ENV

MINTED: re.Pattern[str] = re.compile(r"^[0-9a-f]{32}$")


def _billed(
    operation: str,
    seen: list[str] | None = None,
    *,
    usd: str | None = "0.002",
    served: bool = True,
    outcome: str = "ok",
    **fields: Any,
) -> None:
    """What a library call does: open its request and record one call on it."""
    with request_cost_scope(operation) as scope:
        if seen is not None:
            seen.append(scope.request_id)
        scope.record(
            AIRequestCostLineItem(
                call_id=uuid.uuid4().hex,
                provider=fields.pop("provider", "openai"),
                provider_engine=fields.pop("provider_engine", "openai"),
                model=fields.pop("model", "text-embedding-4-large"),
                operation=operation,
                usd_cost=Decimal(usd) if usd is not None else None,
                served=served,
                outcome=outcome,
                **fields,
            )
        )


def _report(**fields: Any) -> AIRequestCostReport:
    """A request record with one answering call that names its model."""
    return AIRequestCostReport(
        **{
            "request_id": "the-library-made-this",
            "operation": "asend_prompt",
            "status": "ok",
            "started_at_utc": datetime.now(UTC),
            "elapsed_ms": 1.0,
            "total_usd": Decimal("0.0051"),
            "wasted_usd": Decimal("0.0011"),
            "classifier_usd": Decimal("0.0002"),
            "calls": [
                AIRequestCostLineItem(
                    call_id="c0",
                    provider="openai",
                    provider_engine="openai",
                    model="gpt-6-luna",
                    operation="asend_prompt",
                    outcome="error",
                    error_type="TimeoutError",
                    usd_cost=Decimal("0.0011"),
                ),
                AIRequestCostLineItem(
                    call_id="c1",
                    provider="anthropic",
                    provider_engine="claude",
                    model="claude-sonnet-5-6",
                    operation="asend_prompt",
                    provider_reported_model="claude-sonnet-5-6-20261101",
                    provider_response_id="msg_01",
                    usd_cost=Decimal("0.0038"),
                    served=True,
                ),
            ],
            **fields,
        }
    )


@pytest.fixture
def embedder() -> tuple[MagicMock, list[str]]:
    """A pooled embeddings client whose call writes a real library record."""
    seen: list[str] = []

    async def embed(inputs: list[str], input_type: str | None = None) -> list[dict]:
        _billed(
            "generate_embeddings_batch",
            seen,
            provider_reported_model="text-embedding-4-large-2026-09",
        )
        return [{"embedding": [0.1, 0.2]} for _ in inputs]

    fake = MagicMock()
    fake.agenerate_embeddings_batch = AsyncMock(side_effect=embed)
    return fake, seen


def _embed(client: TestClient, fake: MagicMock, **headers: str) -> Any:
    with patch(
        "ai_api_unified_http.routes_v1.get_embeddings_client", return_value=fake
    ):
        return client.post(
            "/v1/embeddings",
            json={"engine": "openai", "inputs": ["one"]},
            headers=headers,
        )


# --- The id on every response ---------------------------------------------------


class TestEveryResponseHasAnId:
    def test_a_plain_route_carries_one(self, anonymous_client: TestClient) -> None:
        response = anonymous_client.get("/healthz")
        assert MINTED.fullmatch(response.headers[REQUEST_ID_HEADER])

    def test_each_request_gets_its_own(self, anonymous_client: TestClient) -> None:
        first: str = anonymous_client.get("/healthz").headers[REQUEST_ID_HEADER]
        second: str = anonymous_client.get("/healthz").headers[REQUEST_ID_HEADER]
        assert first != second

    def test_an_auth_refusal_names_it_in_header_and_body(
        self, anonymous_client: TestClient
    ) -> None:
        response = anonymous_client.post("/v1/completions", json={"prompt": "hi"})
        assert response.status_code == 401
        assert response.json()["request_id"] == response.headers[REQUEST_ID_HEADER]

    def test_a_validation_refusal_names_it(self, client: TestClient) -> None:
        response = client.post("/v1/completions", json={})
        assert response.status_code == 422
        assert response.json()["request_id"] == response.headers[REQUEST_ID_HEADER]

    def test_an_unknown_path_names_it(self, client: TestClient) -> None:
        response = client.get("/v1/no-such-route")
        assert response.status_code == 404
        assert response.json()["request_id"] == response.headers[REQUEST_ID_HEADER]

    def test_a_page_can_read_the_header(self, client: TestClient) -> None:
        response = client.get("/healthz", headers={"origin": "http://localhost:3000"})
        exposed: str = response.headers["access-control-expose-headers"].lower()
        assert REQUEST_ID_HEADER.lower() in exposed

    def test_nothing_is_left_set_after_the_request(self, client: TestClient) -> None:
        client.get("/healthz")
        assert current_request_id() is None


# --- The library's record carries the id -----------------------------------------


class TestTheRecordCarriesTheId:
    def test_the_library_request_has_the_http_requests_id(
        self, client: TestClient, embedder: tuple[MagicMock, list[str]]
    ) -> None:
        fake, seen = embedder
        response = _embed(client, fake)
        assert response.status_code == 200, response.text
        # One id: what the library wrote its record under, what the header
        # says, and what the body says.
        assert seen == [response.headers[REQUEST_ID_HEADER]]
        assert response.json()["request_id"] == seen[0]

    def test_a_service_key_names_the_id(
        self, client: TestClient, embedder: tuple[MagicMock, list[str]]
    ) -> None:
        fake, seen = embedder
        response = _embed(client, fake, **{REQUEST_ID_HEADER: "decision:2026-12-26:17"})
        assert response.headers[REQUEST_ID_HEADER] == "decision:2026-12-26:17"
        assert response.json()["request_id"] == "decision:2026-12-26:17"
        assert seen == ["decision:2026-12-26:17"]

    @pytest.mark.parametrize(
        "unusable",
        ["has a space", "x" * 129, "-leading-dash", "semi;colon", "new\tline", ""],
    )
    def test_an_id_the_service_will_not_log_is_ignored_not_refused(
        self,
        client: TestClient,
        embedder: tuple[MagicMock, list[str]],
        unusable: str,
    ) -> None:
        # A proxy can add the header by itself; the request must still serve.
        fake, seen = embedder
        response = _embed(client, fake, **{REQUEST_ID_HEADER: unusable})
        assert response.status_code == 200
        assert MINTED.fullmatch(response.headers[REQUEST_ID_HEADER])
        assert seen == [response.headers[REQUEST_ID_HEADER]]

    def test_surrounding_space_is_trimmed(self) -> None:
        assert supplied_request_id("  run-7.step-2  ") == "run-7.step-2"
        assert supplied_request_id(None) is None

    @pytest.mark.parametrize("holder", ["run_grant", "user_token"])
    def test_a_sandbox_or_browser_credential_cannot_name_the_id(
        self, holder: str
    ) -> None:
        # Each is handed to code the application does not run. One that
        # could choose the id could write under another request's.
        token = request_record._NOTES.set({"request_id": "minted"})
        try:
            adopt_caller_request_id(
                SimpleNamespace(
                    state=SimpleNamespace(**{holder: object()}),
                    headers={REQUEST_ID_HEADER: "someone-elses-id"},
                )
            )
            assert current_request_id() == "minted"
        finally:
            request_record._NOTES.reset(token)

    def test_a_failed_request_keeps_the_id(self, client: TestClient) -> None:
        seen: list[str] = []

        async def fail(inputs: list[str], input_type: str | None = None) -> None:
            with request_cost_scope("generate_embeddings_batch") as scope:
                seen.append(scope.request_id)
                raise AiProviderRequestError("the provider said no")

        fake = MagicMock()
        fake.agenerate_embeddings_batch = AsyncMock(side_effect=fail)
        response = _embed(client, fake, **{REQUEST_ID_HEADER: "will-fail-1"})
        assert response.status_code >= 400
        assert response.json()["request_id"] == "will-fail-1"
        assert response.headers[REQUEST_ID_HEADER] == "will-fail-1"
        assert seen == ["will-fail-1"]


# --- What the answer says about the record ---------------------------------------


class TestCompletionAnswers:
    def _post(self, client: TestClient, result: AIPromptResult) -> Any:
        fake = MagicMock()
        fake.asend_prompt_with_result = AsyncMock(return_value=result)
        fake.capabilities.pricing.token_rates = None
        with patch(
            "ai_api_unified_http.routes_v1.get_completions_client", return_value=fake
        ):
            return client.post(
                "/v1/completions", json={"engine": "claude", "prompt": "hi"}
            )

    def test_the_answer_says_which_model_answered(self, client: TestClient) -> None:
        response = self._post(client, AIPromptResult(text="four", cost=_report()))
        body: dict[str, Any] = response.json()
        assert body["request_id"] == response.headers[REQUEST_ID_HEADER]
        assert body["provider"] == "anthropic"
        assert body["provider_reported_model"] == "claude-sonnet-5-6-20261101"
        assert body["provider_response_id"] == "msg_01"

    def test_the_answer_lists_every_call_and_what_was_wasted(
        self, client: TestClient
    ) -> None:
        body: dict[str, Any] = self._post(
            client, AIPromptResult(text="four", cost=_report())
        ).json()
        assert body["usd_total"] == "0.0051"
        assert body["usd_wasted"] == "0.0011"
        assert body["usd_classifier"] == "0.0002"
        failed, served = body["calls"]
        assert (failed["outcome"], failed["error_type"], failed["served"]) == (
            "error",
            "TimeoutError",
            False,
        )
        assert failed["provider_reported_model"] is None
        assert (served["provider"], served["model"], served["served"]) == (
            "anthropic",
            "claude-sonnet-5-6",
            True,
        )
        assert served["usd_cost"] == "0.0038"

    def test_the_answer_carries_the_records_own_facts(self, client: TestClient) -> None:
        report: AIRequestCostReport = _report(
            billed_calls=2, failed_calls=1, estimated_calls=1
        )
        body: dict[str, Any] = self._post(
            client, AIPromptResult(text="four", cost=report)
        ).json()
        assert body["request_operation"] == "asend_prompt"
        assert body["request_started_at_utc"] == report.started_at_utc.isoformat()
        assert body["request_elapsed_ms"] == 1.0
        assert (
            body["billed_calls"],
            body["failed_calls"],
            body["unpriced_calls"],
            body["estimated_calls"],
        ) == (2, 1, 0, 1)

    def test_an_unpriced_call_leaves_the_amounts_null(self, client: TestClient) -> None:
        body: dict[str, Any] = self._post(
            client, AIPromptResult(text="four", cost=_report(unpriced_calls=1))
        ).json()
        assert body["usd_wasted"] is None
        assert body["usd_classifier"] is None
        assert body["usd_total"] is None

    def test_reasoning_tokens_are_in_usage(self, client: TestClient) -> None:
        result = AIPromptResult(
            text="four",
            usage=AITokenUsage(input_tokens=9, output_tokens=40, reasoning_tokens=31),
            cost=_report(),
        )
        assert self._post(client, result).json()["usage"]["reasoning_tokens"] == 31

    def test_the_route_and_thinking_are_given_in_full(self, client: TestClient) -> None:
        result = AIPromptResult(
            text="four",
            provider="anthropic",
            route_tier="hard",
            route_method="classifier",
            route_confidence=0.82,
            model_pin="claude:claude-sonnet-5-6",
            thinking=AIThinkingResolution(
                requested=AIThinkingLevel.MAX,
                applied=AIThinkingLevel.HIGH,
                exact=False,
                reason="unsupported_level",
            ),
            cost=_report(),
        )
        body: dict[str, Any] = self._post(client, result).json()
        assert body["route_confidence"] == 0.82
        assert body["model_pin"] == "claude:claude-sonnet-5-6"
        assert body["thinking"] == "high"
        assert body["thinking_resolution"] == {
            "requested": "max",
            "applied": "high",
            "exact": False,
            "reason": "unsupported_level",
        }

    def test_a_record_with_no_calls_still_states_the_id(
        self, client: TestClient
    ) -> None:
        response = self._post(
            client, AIPromptResult(text="four", cost=_report(calls=[]))
        )
        body: dict[str, Any] = response.json()
        assert body["request_id"] == response.headers[REQUEST_ID_HEADER]
        assert body["calls"] == []
        assert body["provider_reported_model"] is None

    def test_a_stream_states_the_id_before_and_after(self, client: TestClient) -> None:
        def chunks() -> Any:
            _billed(
                "send_prompt_streaming",
                provider="anthropic",
                provider_engine="claude",
                model="claude-sonnet-5-6",
                provider_response_id="msg_stream",
            )
            yield "Hel"
            yield "lo"

        fake = MagicMock()
        fake.send_prompt_streaming = MagicMock(return_value=chunks())
        fake.capabilities.pricing.token_rates = None
        with patch(
            "ai_api_unified_http.routes_v1.get_completions_client", return_value=fake
        ):
            response = client.post(
                "/v1/completions",
                json={"engine": "claude", "prompt": "hi", "stream": True},
                headers={REQUEST_ID_HEADER: "stream-9"},
            )
        # The header is sent before the first event.
        assert response.headers[REQUEST_ID_HEADER] == "stream-9"
        done: dict[str, Any] = json.loads(
            response.text.split("event: done\ndata: ", 1)[1].split("\n", 1)[0]
        )
        assert done["request_id"] == "stream-9"
        assert done["provider_response_id"] == "msg_stream"
        assert [call["served"] for call in done["calls"]] == [True]


class TestStreamedTurn:
    def test_the_streams_own_request_has_the_id(self, client: TestClient) -> None:
        # The library opens a stream's request at its first read, which the
        # route makes in a task of its own. The id has to be there too.
        seen: list[str] = []

        async def stream(
            system_prompt: str, messages: list[dict[str, Any]], **kwargs: Any
        ) -> Any:
            with request_cost_scope("send_conversation_streaming") as scope:
                seen.append(scope.request_id)
            yield AIConversationStreamEvent(text="hello")
            yield AIConversationStreamEvent(
                turn=AITurnResult(
                    text="hello",
                    finish_reason=AIFinishReason.COMPLETE,
                    raw_content=[{"type": "text", "text": "hello"}],
                    provider="anthropic",
                    cost=_report(),
                )
            )

        fake = MagicMock()
        fake.capabilities.pricing = None
        fake.asend_conversation_streaming = stream
        fake.extend_messages_with_turn.side_effect = lambda messages, turn: [
            *messages,
            {"role": "assistant", "content": turn.raw_content},
        ]
        with patch(
            "ai_api_unified_http.routes_v1.get_completions_client", return_value=fake
        ):
            response = client.post(
                "/v1/conversations/turn",
                json={
                    "engine": "claude",
                    "system_prompt": "s",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
                headers={REQUEST_ID_HEADER: "turn-stream-3"},
            )
        assert response.status_code == 200, response.text
        assert response.headers[REQUEST_ID_HEADER] == "turn-stream-3"
        assert seen == ["turn-stream-3"]
        done: dict[str, Any] = json.loads(
            response.text.split("event: done\ndata: ", 1)[1].split("\n", 1)[0]
        )
        assert done["request_id"] == "turn-stream-3"
        assert done["provider_reported_model"] == "claude-sonnet-5-6-20261101"
        assert done["provider"] == "anthropic"


# --- Answers with no token usage --------------------------------------------------


class TestMediaAnswers:
    def test_embeddings_say_what_they_cost(
        self, client: TestClient, embedder: tuple[MagicMock, list[str]]
    ) -> None:
        fake, _ = embedder
        body: dict[str, Any] = _embed(client, fake).json()
        assert body["usd_cost"] == "0.002"
        assert body["usd_total"] == "0.002"
        assert body["provider"] == "openai"
        assert body["provider_reported_model"] == "text-embedding-4-large-2026-09"
        assert len(body["calls"]) == 1

    def test_several_library_requests_are_read_as_one(self) -> None:
        # Speech-to-text tries one engine after another: each is its own
        # library request, all under the one id.
        with collected_records() as collected:
            _billed("speech_to_text", usd="0.001", served=False, outcome="error")
            _billed("speech_to_text", usd="0.003", provider_response_id="req_2")
        fields: dict[str, Any] = media_outcome_fields(collected)
        assert fields["usd_cost"] == "0.003"
        assert fields["usd_total"] == "0.004"
        assert fields["provider_response_id"] == "req_2"
        assert [call["outcome"] for call in fields["calls"]] == ["error", "ok"]

    @pytest.mark.parametrize("usage", [{"input_tokens": 12}, {}])
    def test_an_unknown_cost_is_null_and_never_zero(self, usage: dict) -> None:
        # With usage the library counts the call as unpriced. With none it
        # totals the request as zero, which would read as free.
        with collected_records() as collected:
            _billed("generate_images", usd=None, **usage)
        fields: dict[str, Any] = media_outcome_fields(collected)
        assert fields["usd_cost"] is None
        assert fields["usd_total"] is None
        assert len(fields["calls"]) == 1

    def test_a_cache_hit_costs_nothing(self) -> None:
        hit = AIRequestCostReport(
            request_id="r",
            operation="generate_embeddings_batch",
            status="ok",
            started_at_utc=datetime.now(UTC),
            elapsed_ms=0.0,
            cache_hit=True,
            usd_saved=Decimal("0.002"),
        )
        fields: dict[str, Any] = media_outcome_fields([hit])
        assert (fields["usd_cost"], fields["usd_total"]) == ("0", "0")
        assert fields["calls"] == []

    def test_a_call_that_opened_no_request_reads_as_no_record(self) -> None:
        with collected_records() as collected:
            pass
        fields: dict[str, Any] = media_outcome_fields(collected)
        assert (fields["usd_cost"], fields["usd_total"]) == (None, None)
        assert fields["calls"] == []

    def test_a_failed_call_is_collected(self) -> None:
        with (
            pytest.raises(AiProviderRequestError),
            collected_records() as collected,
            request_cost_scope("generate_images"),
        ):
            raise AiProviderRequestError("no")
        assert [report.status for report in collected.reports] == ["error"]


# --- Video jobs -------------------------------------------------------------------


class TestVideoJobs:
    @pytest.fixture(autouse=True)
    def store(self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(artifacts.ARTIFACT_DIR_ENV, str(tmp_path / "artifacts"))

    def test_the_job_keeps_what_its_calls_cost(self) -> None:
        from ai_api_unified_http.jobs import run_video_job

        job = SimpleNamespace(status=SimpleNamespace(value="succeeded"))

        def submit(prompt: str, properties: Any) -> Any:
            _billed("submit_video_generation", usd="0.40", model="veo-4")
            return job

        client = MagicMock()
        client.submit_video_generation = MagicMock(side_effect=submit)
        client.download_video_result = MagicMock(
            return_value=SimpleNamespace(
                artifacts=[SimpleNamespace(data=b"bytes", mime_type="video/mp4")]
            )
        )
        record = artifacts.JobRecord(job_id=artifacts.new_id(), request_id="job-req-1")
        artifacts.write_job("first", record)

        run_video_job("first", record, client, "a sunset", object())

        final = artifacts.read_job("first", record.job_id)
        assert final.status == "ready"
        assert final.request_id == "job-req-1"
        assert final.outcome is not None
        assert final.outcome["usd_total"] == "0.40"
        assert [call["model"] for call in final.outcome["calls"]] == ["veo-4"]

    def test_a_read_states_the_jobs_own_request(self) -> None:
        from ai_api_unified_http.routes_v1 import _job_response

        record = artifacts.JobRecord(
            job_id="j1",
            status="ready",
            request_id="job-req-1",
            # Written while another request's id was current.
            outcome={"request_id": "a-poll", "usd_cost": "0.40", "usd_total": "0.40"},
        )
        response: JobResponse = _job_response(record, [])
        assert response.request_id == "job-req-1"
        assert response.usd_total == "0.40"

    def test_a_queued_job_has_the_id_and_no_cost(self) -> None:
        from ai_api_unified_http.routes_v1 import _job_response

        response: JobResponse = _job_response(
            artifacts.JobRecord(job_id="j1", request_id="job-req-1"), []
        )
        assert (response.request_id, response.usd_cost) == ("job-req-1", None)

    def test_a_record_from_a_newer_release_still_reads(self) -> None:
        record = artifacts.JobRecord(job_id=artifacts.new_id())
        artifacts.write_job("first", record)
        path = artifacts._job_path("first", record.job_id)
        path.write_text(json.dumps({**json.loads(path.read_text()), "later": 1}))
        assert artifacts.read_job("first", record.job_id).job_id == record.job_id


# --- Batches, the route endpoint, the model list ----------------------------------


class TestBatches:
    @pytest.fixture
    def client(self, monkeypatch: pytest.MonkeyPatch) -> TestClient:
        # Batches stamp their ids with the user token secret.
        monkeypatch.setenv(AUTH_DISABLED_ENV, "1")
        monkeypatch.setenv(
            USER_TOKEN_SECRETS_ENV, "batch-test-secret-0123456789abcdef0123"
        )
        return TestClient(create_app())

    def test_a_batch_says_how_each_request_will_think(self, client: TestClient) -> None:
        job = SimpleNamespace(
            batch_id="batch_abc123",
            provider_batch_id="msgbatch_1",
            status=SimpleNamespace(value="in_progress"),
            request_count=1,
            succeeded_count=0,
            errored_count=0,
            canceled_count=0,
            expired_count=0,
            processing_count=1,
            submitted_at_utc=None,
            ended_at_utc=None,
            provider_model_name="claude-haiku-5-5-20261001",
            thinking={
                "a": AIThinkingResolution(
                    requested=AIThinkingLevel.MEDIUM,
                    applied=None,
                    exact=False,
                    reason="no_thinking_control",
                )
            },
            provider_metadata={"expires_at": datetime(2027, 1, 1, tzinfo=UTC), "n": 2},
        )
        fake = MagicMock()
        fake.submit_batch = MagicMock(return_value=job)
        with patch(
            "ai_api_unified_http.routes_v1.get_completions_client", return_value=fake
        ):
            response = client.post(
                "/v1/batches",
                json={
                    "engine": "claude",
                    "requests": [{"custom_id": "a", "prompt": "first"}],
                },
            )
        body: dict[str, Any] = response.json()
        assert response.status_code == 200, response.text
        assert body["thinking"] == {
            "a": {
                "requested": "medium",
                "applied": None,
                "exact": False,
                "reason": "no_thinking_control",
            }
        }
        assert body["provider_model_name"] == "claude-haiku-5-5-20261001"
        # A value JSON cannot carry travels as its text.
        assert body["provider_metadata"] == {
            "expires_at": "2027-01-01 00:00:00+00:00",
            "n": 2,
        }
        assert body["request_id"] == response.headers[REQUEST_ID_HEADER]


class TestModelList:
    def test_models_carry_the_catalogs_description(self, client: TestClient) -> None:
        described = next(
            entry
            for entry in get_model_catalog().models
            if entry.provider == "anthropic" and entry.description_url
        )
        info = MagicMock()
        info.provider = described.provider
        info.model = described.model
        info.status.value = "active"
        info.sunset_date = None
        info.recommended_replacement = None
        info.pricing = None
        with (
            patch(
                "ai_api_unified_http.routes_v1.get_completions_client",
                return_value=MagicMock(),
            ),
            patch(
                "ai_api_unified_http.routes_v1.AIFactory.list_completion_models",
                return_value=[described.model],
            ),
            patch("ai_api_unified_http.routes_v1.get_model_info", return_value=info),
        ):
            body = client.get("/v1/models", params={"engine": "claude"}).json()
        entry: dict[str, Any] = body["catalog"][0]
        assert entry["description"] == described.description
        assert entry["description_source"] == "published"
        assert entry["description_url"] == described.description_url


# --- The published shape -----------------------------------------------------------


class TestPublishedShape:
    @pytest.mark.parametrize(
        "model",
        [
            CompletionResponse,
            StructuredResponse,
            ConversationTurnResponse,
            EmbeddingsResponse,
            ImageResponse,
            SpeechResponse,
            TranscriptionResponse,
            JobResponse,
            RouteResponse,
        ],
    )
    def test_every_answer_that_calls_a_provider_has_the_record(
        self, model: type[RequestRecord]
    ) -> None:
        assert issubclass(model, RequestRecord)
        for name in (
            "request_id",
            "provider",
            "provider_reported_model",
            "provider_response_id",
            "calls",
        ):
            assert name in model.model_fields

    def test_the_schema_documents_the_id_and_the_new_fields(
        self, client: TestClient
    ) -> None:
        schemas: dict[str, Any] = client.get("/openapi.json").json()["components"][
            "schemas"
        ]
        assert "request_id" in schemas["ErrorResponse"]["properties"]
        assert "request_id" in ErrorResponse.model_fields
        assert "reasoning_tokens" in schemas["TokenUsage"]["properties"]
        completion: dict[str, Any] = schemas["CompletionResponse"]["properties"]
        for name in ("route_confidence", "model_pin", "thinking_resolution"):
            assert name in completion
        call: dict[str, Any] = schemas["RequestCall"]["properties"]
        for name in ("provider_reported_model", "provider_response_id", "served"):
            assert name in call
        for name in ("description", "description_source", "description_url"):
            assert name in schemas["ModelInfo"]["properties"]
        for name in ("thinking", "provider_metadata", "provider_model_name"):
            assert name in schemas["BatchJobResponse"]["properties"]

    def test_a_call_keeps_a_field_a_later_library_adds(self) -> None:
        fields: dict[str, Any] = record_fields(_report())
        record = RequestRecord(**fields)
        dumped: dict[str, Any] = record.model_dump()["calls"][1]
        # Whatever the library lists for a call is served, not a fixed subset.
        assert set(_report().calls[1].to_event_fields()) <= set(dumped)


class TestOpenAICompatibleRoutes:
    def test_the_id_is_in_the_header_and_the_body_keeps_openais_shape(
        self, client: TestClient
    ) -> None:
        response = client.get(f"{openai_compat.PREFIX}/models")
        assert response.status_code == 200, response.text
        assert len(response.headers[REQUEST_ID_HEADER]) == 32
        assert "request_id" not in response.json()


# --- The purpose of a call ----------------------------------------------------------


class TestPurpose:
    def test_a_stated_purpose_is_on_the_calls_record(
        self, client: TestClient, embedder: tuple[MagicMock, list[str]]
    ) -> None:
        fake, _ = embedder
        tags: list[dict[str, str]] = []
        inner = fake.agenerate_embeddings_batch.side_effect

        async def embed(inputs: list[str], input_type: str | None = None) -> Any:
            tags.append(dict(get_observability_context().tags))
            return await inner(inputs, input_type)

        fake.agenerate_embeddings_batch = AsyncMock(side_effect=embed)
        with patch(
            "ai_api_unified_http.routes_v1.get_embeddings_client", return_value=fake
        ):
            response = client.post(
                "/v1/embeddings",
                json={"engine": "openai", "inputs": ["one"], "purpose": "index_docs"},
            )
        assert response.status_code == 200, response.text
        # The library's cost events carry this tag as their top-level `purpose`.
        assert tags[0]["purpose"] == "index_docs"

    def test_a_blank_purpose_is_refused_before_any_call(
        self, client: TestClient, embedder: tuple[MagicMock, list[str]]
    ) -> None:
        fake, seen = embedder
        with patch(
            "ai_api_unified_http.routes_v1.get_embeddings_client", return_value=fake
        ):
            response = client.post(
                "/v1/embeddings",
                json={"engine": "openai", "inputs": ["one"], "purpose": "   "},
            )
        assert response.status_code == 400
        assert response.json()["error"] == "invalid_tags"
        assert response.json()["tag"] == "purpose"
        assert seen == []

    def test_a_sandbox_or_browser_credential_cannot_state_one(self) -> None:
        # Purpose says what spend was for, as team and project do.
        token = request_record._NOTES.set({"request_id": "minted"})
        try:
            with pytest.raises(InvalidTagsError) as refused:
                checked_purpose("summaries")
            assert refused.value.tag == "purpose"
        finally:
            request_record._NOTES.reset(token)

    def test_a_tag_named_purpose_is_still_refused(self, client: TestClient) -> None:
        response = client.post(
            "/v1/embeddings",
            json={"engine": "openai", "inputs": ["one"], "tags": {"purpose": "x"}},
        )
        assert response.status_code == 400
        assert response.json()["tag"] == "purpose"


class TestBatchItemThinking:
    def test_each_request_takes_its_own_level(self, monkeypatch: Any) -> None:
        monkeypatch.setenv(AUTH_DISABLED_ENV, "1")
        monkeypatch.setenv(
            USER_TOKEN_SECRETS_ENV, "batch-test-secret-0123456789abcdef0123"
        )
        fake = MagicMock()
        fake.submit_batch = MagicMock(side_effect=RuntimeError("stop here"))
        with patch(
            "ai_api_unified_http.routes_v1.get_completions_client", return_value=fake
        ):
            TestClient(create_app(), raise_server_exceptions=False).post(
                "/v1/batches",
                json={
                    "engine": "claude",
                    "requests": [
                        {"custom_id": "a", "prompt": "first", "thinking": "high"},
                        {"custom_id": "b", "prompt": "second"},
                    ],
                },
            )
        (items,) = fake.submit_batch.call_args.args
        assert [item.thinking for item in items] == [AIThinkingLevel.HIGH, None]
