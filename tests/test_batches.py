# tests/test_batches.py

"""
Batch is the only endpoint family where the caller comes back later.

Everything else answers in one round trip. A batch is submitted, polled, and
collected across separate calls, which puts two things under test that no other
endpoint has: the handle has to survive the trip out and back, and it has to
carry enough with it to find the batch again. A batch lives in one provider's
account, so the id alone does not say where.

The rest is refusing what the provider would refuse more slowly and more
expensively.
"""

from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from ai_api_unified import AiProviderRequestError
from ai_api_unified.completions.ai_anthropic_completions import AiAnthropicCompletions
from fastapi.testclient import TestClient

from ai_api_unified_http import rate_limit
from ai_api_unified_http.app import create_app
from ai_api_unified_http.auth import AUTH_DISABLED_ENV
from ai_api_unified_http.batch_ids import stamp_batch_id
from ai_api_unified_http.schemas import MAX_BATCH_REQUESTS
from ai_api_unified_http.user_tokens import USER_TOKEN_SECRETS_ENV

SUBMITTED = datetime(2026, 8, 10, 12, 0, tzinfo=UTC)
SECRET: str = "batch-test-secret-0123456789abcdef0123"
# With authentication off every request is the "anonymous" caller.
CALLER: str = "anonymous"


def _stamped(batch_id: str = "batch_abc123", engine: str = "claude") -> str:
    """The batch id the submit call would have returned to this caller."""
    return stamp_batch_id(CALLER, engine, batch_id)


@pytest.fixture(autouse=True)
def clean_counter() -> None:
    rate_limit.reset_counter()
    yield
    rate_limit.reset_counter()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv(AUTH_DISABLED_ENV, "1")
    monkeypatch.setenv(USER_TOKEN_SECRETS_ENV, SECRET)
    return TestClient(create_app())


def _job(status: str = "in_progress", ended: datetime | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        batch_id="batch_abc123",
        provider_batch_id="msgbatch_xyz",
        status=SimpleNamespace(value=status),
        request_count=2,
        succeeded_count=0,
        errored_count=0,
        canceled_count=0,
        expired_count=0,
        processing_count=2,
        submitted_at_utc=SUBMITTED,
        ended_at_utc=ended,
        provider_engine="anthropic",
        provider_model_name="claude-haiku-4-5",
        provider_metadata={},
    )


def _pooled(fake: MagicMock):
    return patch(
        "ai_api_unified_http.routes_v1.get_completions_client", return_value=fake
    )


BODY = {
    "engine": "claude",
    "requests": [
        {"custom_id": "a", "prompt": "first"},
        {"custom_id": "b", "prompt": "second"},
    ],
}


class TestSubmit:
    def test_a_batch_returns_a_handle(self, client: TestClient) -> None:
        fake = MagicMock()
        fake.submit_batch = MagicMock(return_value=_job())
        with _pooled(fake):
            response = client.post("/v1/batches", json=BODY)

        body = response.json()
        assert response.status_code == 200
        assert body["batch_id"] == _stamped()
        assert body["batch_id"].startswith("batch_abc123~")
        assert body["status"] == "in_progress"
        assert body["request_count"] == 2

    def test_the_handle_carries_the_engine_back(self, client: TestClient) -> None:
        # Without this the caller holds an id they cannot use: every later call
        # needs to know which provider account holds the batch.
        fake = MagicMock()
        fake.submit_batch = MagicMock(return_value=_job())
        with _pooled(fake):
            body = client.post("/v1/batches", json=BODY).json()
        assert body["engine"] == "claude"

    def test_prompts_reach_the_library_as_batch_items(self, client: TestClient) -> None:
        fake = MagicMock()
        fake.submit_batch = MagicMock(return_value=_job())
        with _pooled(fake):
            client.post("/v1/batches", json=BODY)

        (items,), _ = fake.submit_batch.call_args
        assert [i.custom_id for i in items] == ["a", "b"]
        assert [i.prompt for i in items] == ["first", "second"]

    def test_a_cache_request_travels_on_its_item(self, client: TestClient) -> None:
        fake = MagicMock()
        fake.submit_batch = MagicMock(return_value=_job())
        with _pooled(fake):
            client.post(
                "/v1/batches",
                json={
                    "engine": "claude",
                    "requests": [
                        {
                            "custom_id": "a",
                            "prompt": "first",
                            "system_prompt": "shared",
                            "prompt_cache": {"retention": "extended"},
                        },
                        {"custom_id": "b", "prompt": "second"},
                    ],
                },
            )

        (items,), _ = fake.submit_batch.call_args
        assert items[0].prompt_cache.retention.value == "extended"
        assert items[1].prompt_cache is None

    def test_timestamps_serialize_as_iso_strings(self, client: TestClient) -> None:
        fake = MagicMock()
        fake.submit_batch = MagicMock(return_value=_job())
        with _pooled(fake):
            body = client.post("/v1/batches", json=BODY).json()
        assert body["submitted_at_utc"] == "2026-08-10T12:00:00+00:00"
        assert body["ended_at_utc"] is None

    def test_duplicate_custom_ids_are_400_and_name_the_offenders(
        self, client: TestClient
    ) -> None:
        # The library raises ValueError for this, which would leave as a 500.
        # It is the caller's mistake and they can fix it from the message.
        fake = MagicMock()
        with _pooled(fake):
            response = client.post(
                "/v1/batches",
                json={
                    "engine": "claude",
                    "requests": [
                        {"custom_id": "dup", "prompt": "one"},
                        {"custom_id": "dup", "prompt": "two"},
                    ],
                },
            )
        assert response.status_code == 400
        assert "dup" in response.json()["detail"]
        fake.submit_batch.assert_not_called()

    def test_an_empty_batch_is_refused_without_a_provider_call(
        self, client: TestClient
    ) -> None:
        fake = MagicMock()
        with _pooled(fake):
            response = client.post(
                "/v1/batches", json={"engine": "claude", "requests": []}
            )
        assert response.status_code == 400
        fake.submit_batch.assert_not_called()

    def test_too_many_requests_is_422(self, client: TestClient) -> None:
        response = client.post(
            "/v1/batches",
            json={
                "engine": "claude",
                "requests": [
                    {"custom_id": str(n), "prompt": "x"}
                    for n in range(MAX_BATCH_REQUESTS + 1)
                ],
            },
        )
        assert response.status_code == 422


class TestPollAndCollect:
    def test_status_requires_the_engine(self, client: TestClient) -> None:
        # A batch id alone does not identify which provider holds it, so the
        # engine is a required query parameter rather than an optional one.
        response = client.get("/v1/batches/batch_abc123")
        assert response.status_code == 422

    def test_status_reports_counts(self, client: TestClient) -> None:
        fake = MagicMock()
        fake.get_batch = MagicMock(return_value=_job(status="ended", ended=SUBMITTED))
        with _pooled(fake):
            body = client.get(f"/v1/batches/{_stamped()}?engine=claude").json()
        assert body["status"] == "ended"
        assert body["ended_at_utc"] == "2026-08-10T12:00:00+00:00"
        fake.get_batch.assert_called_once_with("batch_abc123")
        assert body["batch_id"] == _stamped()

    def test_results_are_keyed_by_custom_id(self, client: TestClient) -> None:
        fake = MagicMock()
        fake.get_batch_results = MagicMock(
            return_value=[
                SimpleNamespace(
                    custom_id="b",
                    status=SimpleNamespace(value="succeeded"),
                    text="second answer",
                    error_message=None,
                    provider_prompt_tokens=10,
                    provider_completion_tokens=4,
                    provider_metadata={},
                ),
                SimpleNamespace(
                    custom_id="a",
                    status=SimpleNamespace(value="errored"),
                    text=None,
                    error_message="overloaded",
                    provider_prompt_tokens=None,
                    provider_completion_tokens=None,
                    provider_metadata={},
                ),
            ]
        )
        with _pooled(fake):
            body = client.get(f"/v1/batches/{_stamped()}/results?engine=claude").json()

        # Provider order, not request order — the ids are what correlate.
        assert [r["custom_id"] for r in body["results"]] == ["b", "a"]
        succeeded = body["results"][0]
        assert succeeded["text"] == "second answer"
        assert succeeded["usage"]["input_tokens"] == 10

    def test_results_report_cache_reads_and_writes(self, client: TestClient) -> None:
        # A cached Anthropic batch bills its reads below the input rate and its
        # writes above it, so a caller pricing the batch needs both.
        fake = MagicMock()
        fake.get_batch_results = MagicMock(
            return_value=[
                SimpleNamespace(
                    custom_id="a",
                    status=SimpleNamespace(value="succeeded"),
                    text="answer",
                    error_message=None,
                    provider_prompt_tokens=1200,
                    provider_completion_tokens=40,
                    provider_cached_input_tokens=1000,
                    provider_cache_write_5m_tokens=0,
                    provider_cache_write_1h_tokens=180,
                    provider_metadata={},
                )
            ]
        )
        with _pooled(fake):
            usage = client.get(
                f"/v1/batches/{_stamped()}/results?engine=claude"
            ).json()["results"][0]["usage"]
        assert usage["cached_input_tokens"] == 1000
        assert usage["cache_write_5m_tokens"] == 0
        assert usage["cache_write_1h_tokens"] == 180

    def test_a_failed_item_carries_its_reason_and_no_text(
        self, client: TestClient
    ) -> None:
        # An item can fail while the batch as a whole ends normally.
        fake = MagicMock()
        fake.get_batch_results = MagicMock(
            return_value=[
                SimpleNamespace(
                    custom_id="a",
                    status=SimpleNamespace(value="errored"),
                    text=None,
                    error_message="overloaded",
                    provider_prompt_tokens=None,
                    provider_completion_tokens=None,
                    provider_metadata={},
                )
            ]
        )
        with _pooled(fake):
            item = client.get(f"/v1/batches/{_stamped()}/results?engine=claude").json()[
                "results"
            ][0]
        assert item["status"] == "errored"
        assert item["text"] is None
        assert item["error_message"] == "overloaded"


class TestCancel:
    def test_cancel_returns_the_canceling_state(self, client: TestClient) -> None:
        fake = MagicMock()
        fake.cancel_batch = MagicMock(return_value=_job(status="canceling"))
        with _pooled(fake):
            body = client.post(f"/v1/batches/{_stamped()}/cancel?engine=claude").json()
        assert body["status"] == "canceling"
        fake.cancel_batch.assert_called_once_with("batch_abc123")


class TestSurface:
    def test_run_batch_is_not_exposed(self, client: TestClient) -> None:
        # It submits, polls, and blocks until the batch ends. Behind an HTTP
        # endpoint that means holding a connection open for hours and losing
        # everything if it drops.
        paths = client.get("/openapi.json").json()["paths"]
        assert not [p for p in paths if "batch" in p and "run" in p]

    def test_every_batch_path_is_documented(self, client: TestClient) -> None:
        paths = client.get("/openapi.json").json()["paths"]
        assert {p for p in paths if "batches" in p} == {
            "/v1/batches",
            "/v1/batches/{batch_id}",
            "/v1/batches/{batch_id}/results",
            "/v1/batches/{batch_id}/cancel",
        }

    def test_batch_endpoints_require_a_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Auth is middleware rather than a per-route dependency precisely so a
        # new route cannot be added unprotected. This asserts that held.
        monkeypatch.delenv(AUTH_DISABLED_ENV, raising=False)
        monkeypatch.setenv("HTTP_API_KEYS", "test:a-key")
        keyed = TestClient(create_app())
        assert keyed.post("/v1/batches", json=BODY).status_code == 401
        assert keyed.get("/v1/batches/x?engine=claude").status_code == 401


class TestOwnership:
    """A batch id works only for the caller that submitted the batch.

    Every caller's batches sit in the service's one provider account, so the
    provider's id alone would let any caller read or cancel any other's.
    """

    @pytest.fixture
    def two_callers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> tuple[TestClient, TestClient]:
        monkeypatch.delenv(AUTH_DISABLED_ENV, raising=False)
        monkeypatch.setenv("HTTP_API_KEYS", "alice:alice-key,bob:bob-key")
        monkeypatch.setenv(USER_TOKEN_SECRETS_ENV, SECRET)
        app = create_app()
        return (
            TestClient(app, headers={"Authorization": "Bearer alice-key"}),
            TestClient(app, headers={"Authorization": "Bearer bob-key"}),
        )

    def _submitted(self, alice: TestClient) -> str:
        fake = MagicMock()
        fake.submit_batch = MagicMock(return_value=_job())
        with _pooled(fake):
            return alice.post("/v1/batches", json=BODY).json()["batch_id"]

    def test_the_submitter_can_poll_collect_and_cancel(
        self, two_callers: tuple[TestClient, TestClient]
    ) -> None:
        alice, _ = two_callers
        batch_id: str = self._submitted(alice)
        fake = MagicMock()
        fake.get_batch = MagicMock(return_value=_job())
        fake.get_batch_results = MagicMock(return_value=[])
        fake.cancel_batch = MagicMock(return_value=_job(status="canceling"))
        with _pooled(fake):
            assert alice.get(f"/v1/batches/{batch_id}?engine=claude").status_code == 200
            assert (
                alice.get(f"/v1/batches/{batch_id}/results?engine=claude").status_code
                == 200
            )
            assert (
                alice.post(f"/v1/batches/{batch_id}/cancel?engine=claude").status_code
                == 200
            )
        fake.cancel_batch.assert_called_once_with("batch_abc123")

    @pytest.mark.parametrize(
        ("method", "suffix"), [("GET", ""), ("GET", "/results"), ("POST", "/cancel")]
    )
    def test_another_caller_gets_404_and_reaches_no_provider(
        self, two_callers: tuple[TestClient, TestClient], method: str, suffix: str
    ) -> None:
        alice, bob = two_callers
        batch_id: str = self._submitted(alice)
        fake = MagicMock()
        with _pooled(fake):
            response = bob.request(
                method, f"/v1/batches/{batch_id}{suffix}?engine=claude"
            )
        assert response.status_code == 404
        assert response.json()["error"] == "not_found"
        assert not fake.method_calls

    @pytest.mark.parametrize(
        "presented",
        [
            "batch_abc123",  # the library's bare id, as issued before 3.0.0
            "msgbatch_xyz",  # the provider's id
            "batch_abc123~forged",
            "~",
        ],
    )
    def test_an_id_without_this_callers_stamp_is_404(
        self, two_callers: tuple[TestClient, TestClient], presented: str
    ) -> None:
        alice, _ = two_callers
        fake = MagicMock()
        with _pooled(fake):
            response = alice.get(f"/v1/batches/{presented}?engine=claude")
        assert response.status_code == 404
        assert not fake.method_calls

    def test_the_stamp_names_the_engine(
        self, two_callers: tuple[TestClient, TestClient]
    ) -> None:
        alice, _ = two_callers
        batch_id: str = self._submitted(alice)
        with _pooled(MagicMock()):
            assert alice.get(f"/v1/batches/{batch_id}?engine=openai").status_code == 404

    def test_an_id_stamped_under_a_retired_key_still_works(
        self,
        two_callers: tuple[TestClient, TestClient],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Rotation puts the new secret first and keeps the old one after it.
        alice, _ = two_callers
        batch_id: str = self._submitted(alice)
        monkeypatch.setenv(
            USER_TOKEN_SECRETS_ENV, f"new-secret-0123456789abcdef0123456789,{SECRET}"
        )
        fake = MagicMock()
        fake.get_batch = MagicMock(return_value=_job())
        with _pooled(fake):
            response = alice.get(f"/v1/batches/{batch_id}?engine=claude")
        assert response.status_code == 200
        # Re-issued under the new key.
        assert response.json()["batch_id"] != batch_id


class TestWithoutTheSecret:
    """Without the secret the service cannot stamp or check, so batches are off."""

    @pytest.fixture
    def unstamped(self, monkeypatch: pytest.MonkeyPatch) -> TestClient:
        monkeypatch.setenv(AUTH_DISABLED_ENV, "1")
        monkeypatch.delenv(USER_TOKEN_SECRETS_ENV, raising=False)
        return TestClient(create_app())

    def test_submit_is_503_before_anything_is_submitted(
        self, unstamped: TestClient
    ) -> None:
        fake = MagicMock()
        with _pooled(fake):
            response = unstamped.post("/v1/batches", json=BODY)
        assert response.status_code == 503
        assert USER_TOKEN_SECRETS_ENV in response.json()["detail"]
        assert "openssl rand -hex 32" in response.json()["detail"]
        assert not fake.method_calls

    def test_status_is_503(self, unstamped: TestClient) -> None:
        with _pooled(MagicMock()):
            response = unstamped.get("/v1/batches/batch_abc123~x?engine=claude")
        assert response.status_code == 503


def test_a_failed_items_message_never_carries_a_key(client: TestClient) -> None:
    fake = MagicMock()
    fake.get_batch_results = MagicMock(
        return_value=[
            SimpleNamespace(
                custom_id="a",
                status=SimpleNamespace(value="errored"),
                text=None,
                error_message="Incorrect API key provided: sk-proj-****abcd1234",
                provider_prompt_tokens=None,
                provider_completion_tokens=None,
                provider_metadata={},
            )
        ]
    )
    with _pooled(fake):
        item = client.get(f"/v1/batches/{_stamped()}/results?engine=claude").json()[
            "results"
        ][0]
    assert "sk-proj" not in item["error_message"]
    assert "[redacted]" in item["error_message"]


class TestProviderFailures:
    """A Claude batch failure maps like any provider failure (library 4.20.4).

    Before 4.20.4 the Anthropic SDK's own error reached the catch-all as a
    500. The library now raises AiProviderRequestError with the provider's
    status, which the service maps.
    """

    @pytest.mark.parametrize(
        ("provider_status", "status", "code"),
        [
            (401, 502, "provider_auth_failed"),
            (429, 429, "provider_rate_limited"),
            (404, 400, "provider_rejected_request"),
            (500, 502, "provider_error"),
        ],
    )
    def test_a_failed_status_call_maps_the_providers_status(
        self, client: TestClient, provider_status: int, status: int, code: str
    ) -> None:
        fake = MagicMock()
        fake.get_batch = MagicMock(
            side_effect=AiProviderRequestError(
                "anthropic said no",
                status_code=provider_status,
                provider_engine="claude",
            )
        )
        with _pooled(fake):
            response = client.get(f"/v1/batches/{_stamped()}?engine=claude")
        assert response.status_code == status, response.text
        assert response.json()["error"] == code


class TestWhatABatchCost:
    """From 3.7.0 the results say what the batch cost (library 4.28.0).

    The library's own Claude engine reads the results, with only the
    Anthropic client replaced, so the record is the one it writes.
    """

    MODEL: str = "claude-haiku-4-5"
    LIBRARY_ID: str = "claude:msgbatch_1"

    def _row(self, custom_id: str, **message: Any) -> SimpleNamespace:
        fields: dict[str, Any] = {
            "id": "msg_1",
            "model": f"{self.MODEL}-20251001",
            "stop_reason": "end_turn",
            "stop_details": None,
            "content": [SimpleNamespace(type="text", text="hi", citations=None)],
            "usage": SimpleNamespace(
                input_tokens=1000,
                output_tokens=100,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
                cache_creation=None,
                server_tool_use=None,
            ),
            **message,
        }
        return SimpleNamespace(
            custom_id=custom_id,
            result=SimpleNamespace(type="succeeded", message=SimpleNamespace(**fields)),
        )

    def _fetch(
        self,
        client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        *rows: SimpleNamespace,
    ) -> tuple[str, dict[str, Any]]:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-placeholder-not-a-key")
        engine = AiAnthropicCompletions(model=self.MODEL)
        engine.client = MagicMock()
        engine.client.messages.batches.results.return_value = iter(rows)
        presented: str = _stamped(self.LIBRARY_ID)
        with _pooled(engine):
            response = client.get(
                f"/v1/batches/{presented}/results",
                params={"engine": "claude"},
                headers={"X-Request-Id": "collect-1"},
            )
        assert response.status_code == 200, response.text
        return presented, response.json()

    def _declined(self) -> SimpleNamespace:
        return self._row(
            "declined",
            stop_reason="refusal",
            stop_details=SimpleNamespace(category="cyber"),
            content=[],
        )

    def test_the_answer_has_the_batchs_record_at_half_price(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        presented, body = self._fetch(
            client, monkeypatch, self._row("a"), self._row("b"), self._declined()
        )
        # Two billed requests of 1,000 in and 100 out, at $1 and $5 per
        # million, halved. The declined one is not billed.
        assert Decimal(body["usd_cost"]) == Decimal("0.0015")
        assert Decimal(body["usd_total"]) == Decimal("0.0015")
        assert body["request_id"] == "collect-1"
        assert body["request_operation"] == "get_batch_results"
        [call] = body["calls"]
        # The id the caller holds, never the library's own.
        assert call["batch_id"] == body["batch_id"] == presented
        assert (call["input_tokens"], call["billed"]) == (2000, True)
        assert call["unpriced_requests"] is None

    def test_each_item_says_which_model_answered_and_whether_it_is_billed(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        searched = self._row("a")
        searched.result.message.usage.server_tool_use = SimpleNamespace(
            web_search_requests=2, web_fetch_requests=0
        )
        _, body = self._fetch(client, monkeypatch, searched, self._declined())
        items = {item["custom_id"]: item for item in body["results"]}
        assert items["a"]["provider_reported_model"] == f"{self.MODEL}-20251001"
        assert items["a"]["builtin_tool_uses"] == {"web_search": 2}
        assert items["a"]["uncharged"] is False
        assert items["declined"]["uncharged"] is True
        # Still counted by the provider, which is why the flag matters.
        assert items["declined"]["usage"]["input_tokens"] == 1000

    def test_a_request_with_no_known_price_makes_the_cost_unknown(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, body = self._fetch(
            client, monkeypatch, self._row("a"), self._row("b", model="claude-future-9")
        )
        [call] = body["calls"]
        assert call["unpriced_requests"] == 1
        assert body["unpriced_calls"] == 1
        assert body["usd_total"] is None

    def test_a_batch_nobody_bills_cost_zero(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, body = self._fetch(client, monkeypatch, self._declined())
        assert Decimal(body["usd_cost"]) == 0
        assert Decimal(body["usd_total"]) == 0
        assert body["calls"][0]["billed"] is False
