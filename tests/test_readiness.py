# tests/test_readiness.py

"""
/readyz: whether an instance can take traffic.

It answers without a key, so a probe can reach it, and it says which check
failed without saying why, since anyone can read it.
"""

from unittest.mock import MagicMock

import fakeredis
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from ai_api_unified_http.app import create_app
from ai_api_unified_http.run_grants import RunGrantStore


def test_ready_after_startup_without_redis() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "checks": {"startup": "ok", "redis": "not_configured"},
    }


def test_not_ready_before_startup_finishes() -> None:
    # Without the context manager the lifespan never runs, as before startup.
    response = TestClient(create_app()).get("/readyz")
    assert response.status_code == 503
    assert response.json()["checks"]["startup"] == "failed"


def test_ready_with_a_reachable_redis() -> None:
    app = create_app()
    app.state.run_grant_store = RunGrantStore(
        fakeredis.FakeAsyncRedis(decode_responses=True), "test:"
    )
    with TestClient(app) as client:
        response = client.get("/readyz")
    assert response.status_code == 200
    assert response.json()["checks"]["redis"] == "ok"


def test_not_ready_when_redis_is_unreachable() -> None:
    broken = MagicMock()

    async def down() -> None:
        raise RedisConnectionError("connection refused to 10.0.0.5:6379")

    broken.ping = down
    app = create_app()
    app.state.run_grant_store = RunGrantStore(broken, "test:")
    with TestClient(app) as client:
        response = client.get("/readyz")
    assert response.status_code == 503
    assert response.json()["checks"]["redis"] == "failed"
    # The address in the error stays out of a public response.
    assert "10.0.0.5" not in response.text


def test_readyz_needs_no_key_and_is_not_rate_limited(monkeypatch) -> None:
    monkeypatch.setenv("HTTP_RATE_LIMIT", "1")
    with TestClient(create_app()) as client:
        statuses = [client.get("/readyz").status_code for _ in range(3)]
    assert statuses == [200, 200, 200]
