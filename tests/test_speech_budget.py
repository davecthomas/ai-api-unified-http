# tests/test_speech_budget.py

"""
The worker's speech character budget.

A Realtime model's clip is held in memory several times over, so one request
at the text limit adds about 240 MB on a 512 MiB instance. The budget lets a
worker synthesize at most that much text at once; these tests cover how it
admits, orders and releases requests, and that the speech route holds it for
the whole synthesis and lets it go on a failure.
"""

import asyncio
from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from test_voice import KEY, _client, _pooled

from ai_api_unified_http import artifacts, clients, rate_limit, routes_v1, speech_budget
from ai_api_unified_http.app import create_app
from ai_api_unified_http.auth import API_KEYS_ENV
from ai_api_unified_http.speech_budget import (
    SPEECH_BUDGET,
    BudgetWaitTimeout,
    CallerLeft,
    CharBudget,
)


@pytest.fixture(autouse=True)
def quick_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(speech_budget, "POLL_SECONDS", 0.001)


async def _admitted(
    budget: CharBudget,
    name: str,
    chars: int,
    order: list[str],
    release: asyncio.Event,
) -> None:
    async with budget.hold(chars):
        order.append(name)
        await release.wait()


async def _settle() -> None:
    """Long enough for every waiter to poll a few times."""
    await asyncio.sleep(0.02)


class TestTheBudget:
    def test_requests_that_fit_run_together(self) -> None:
        async def scenario() -> list[str]:
            budget: CharBudget = CharBudget(10)
            order: list[str] = []
            release: asyncio.Event = asyncio.Event()
            tasks: list[asyncio.Task[None]] = [
                asyncio.create_task(_admitted(budget, name, 5, order, release))
                for name in ("a", "b")
            ]
            await _settle()
            assert budget.in_use == 10
            release.set()
            await asyncio.gather(*tasks)
            assert budget.in_use == 0
            return order

        assert asyncio.run(scenario()) == ["a", "b"]

    def test_one_that_would_go_over_waits_for_room(self) -> None:
        async def scenario() -> None:
            budget: CharBudget = CharBudget(10)
            order: list[str] = []
            first: asyncio.Event = asyncio.Event()
            second: asyncio.Event = asyncio.Event()
            a = asyncio.create_task(_admitted(budget, "a", 8, order, first))
            await _settle()
            b = asyncio.create_task(_admitted(budget, "b", 5, order, second))
            await _settle()
            assert order == ["a"]
            first.set()
            await a
            await _settle()
            assert order == ["a", "b"]
            second.set()
            await b

        asyncio.run(scenario())

    def test_a_long_text_is_not_passed_over_by_short_ones(self) -> None:
        async def scenario() -> list[str]:
            budget: CharBudget = CharBudget(10)
            order: list[str] = []
            gates: dict[str, asyncio.Event] = {n: asyncio.Event() for n in "abc"}
            a = asyncio.create_task(_admitted(budget, "a", 6, order, gates["a"]))
            await _settle()
            # b does not fit beside a; c would, but arrived after b.
            b = asyncio.create_task(_admitted(budget, "b", 8, order, gates["b"]))
            await _settle()
            c = asyncio.create_task(_admitted(budget, "c", 2, order, gates["c"]))
            await _settle()
            assert order == ["a"]
            gates["a"].set()
            await a
            await _settle()
            gates["b"].set()
            gates["c"].set()
            await asyncio.gather(b, c)
            return order

        assert asyncio.run(scenario()) == ["a", "b", "c"]

    def test_a_cancelled_waiter_leaves_the_line(self) -> None:
        async def scenario() -> None:
            budget: CharBudget = CharBudget(10)
            order: list[str] = []
            gates: dict[str, asyncio.Event] = {n: asyncio.Event() for n in "abc"}
            a = asyncio.create_task(_admitted(budget, "a", 10, order, gates["a"]))
            await _settle()
            b = asyncio.create_task(_admitted(budget, "b", 10, order, gates["b"]))
            await _settle()
            b.cancel()
            with pytest.raises(asyncio.CancelledError):
                await b
            gates["a"].set()
            await a
            gates["c"].set()
            await _admitted(budget, "c", 10, order, gates["c"])
            assert order == ["a", "c"]
            assert budget.in_use == 0

        asyncio.run(scenario())

    def test_a_text_over_the_budget_runs_alone_rather_than_never(self) -> None:
        async def scenario() -> None:
            budget: CharBudget = CharBudget(10)
            async with budget.hold(25):
                assert budget.in_use == 10
            assert budget.in_use == 0

        asyncio.run(scenario())

    def test_a_wait_that_runs_out_leaves_the_line(self) -> None:
        async def scenario() -> None:
            budget: CharBudget = CharBudget(10)
            async with budget.hold(10):
                with pytest.raises(BudgetWaitTimeout):
                    async with budget.hold(5, max_wait=0.01):
                        pytest.fail("admitted while the budget was full")
            async with budget.hold(10, max_wait=0.01):
                assert budget.in_use == 10
            assert budget.in_use == 0

        asyncio.run(scenario())

    def test_a_caller_who_left_leaves_the_line(self) -> None:
        async def scenario() -> None:
            budget: CharBudget = CharBudget(10)
            asked: list[bool] = []

            async def left() -> bool:
                asked.append(True)
                return len(asked) >= 3

            async with budget.hold(10):
                with pytest.raises(CallerLeft):
                    async with budget.hold(5, left=left):
                        pytest.fail("admitted while the budget was full")
            assert len(asked) == 3
            async with budget.hold(10):
                assert budget.in_use == 10

        asyncio.run(scenario())

    def test_a_request_that_fits_starts_without_asking(self) -> None:
        async def scenario() -> None:
            budget: CharBudget = CharBudget(10)

            async def left() -> bool:
                raise AssertionError("asked while there was room")

            async with budget.hold(10, left=left, max_wait=0.0):
                assert budget.in_use == 10

        asyncio.run(scenario())

    def test_the_worker_budget_is_one_request_at_the_limit(self) -> None:
        assert SPEECH_BUDGET.capacity == speech_budget.MAX_SPEECH_CHARS


class TestTheRoute:
    @pytest.fixture
    def http(self, monkeypatch: pytest.MonkeyPatch, tmp_path) -> Iterator[TestClient]:
        monkeypatch.setenv(artifacts.ARTIFACT_DIR_ENV, str(tmp_path))
        monkeypatch.setenv(API_KEYS_ENV, f"voice:{KEY}")
        rate_limit.reset_counter()
        clients.reset_pools()
        yield TestClient(create_app(), headers={"Authorization": f"Bearer {KEY}"})
        rate_limit.reset_counter()
        clients.reset_pools()

    def test_synthesis_holds_the_texts_characters(self, http: TestClient) -> None:
        fake: MagicMock = _client()
        held: list[int] = []

        def _speak(**kwargs: object) -> bytes:
            held.append(SPEECH_BUDGET.in_use)
            return b"audio" * 100

        fake.text_to_voice.side_effect = _speak
        with _pooled(fake):
            response = http.post("/v1/speech", json={"text": "x" * 1234})
        assert response.status_code == 200, response.text
        assert held == [1234]
        assert SPEECH_BUDGET.in_use == 0

    def test_a_failed_synthesis_gives_the_budget_back(self, http: TestClient) -> None:
        fake: MagicMock = _client()
        fake.text_to_voice.side_effect = RuntimeError("provider failed")
        with _pooled(fake):
            response = http.post("/v1/speech", json={"text": "x" * 500})
        assert response.status_code >= 500
        assert SPEECH_BUDGET.in_use == 0

    @pytest.mark.parametrize("text", ["", "   ", "\n\t "])
    def test_blank_text_is_a_400_before_synthesis(
        self, http: TestClient, text: str
    ) -> None:
        fake: MagicMock = _client()
        with _pooled(fake):
            response = http.post("/v1/speech", json={"text": text})
        assert response.status_code == 400, response.text
        assert "blank" in response.text
        fake.text_to_voice.assert_not_called()

    def test_a_request_whose_turn_does_not_come_is_a_503_to_retry(
        self, http: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(routes_v1, "MAX_WAIT_SECONDS", 0.01)
        monkeypatch.setattr(SPEECH_BUDGET, "in_use", SPEECH_BUDGET.capacity)
        fake: MagicMock = _client()
        with _pooled(fake):
            response = http.post("/v1/speech", json={"text": "hello"})
        assert response.status_code == 503, response.text
        assert response.headers["Retry-After"] == str(speech_budget.RETRY_AFTER_SECONDS)
        fake.text_to_voice.assert_not_called()
