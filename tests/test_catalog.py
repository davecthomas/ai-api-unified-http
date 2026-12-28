# tests/test_catalog.py

"""
GET /v1/catalog and the command that prints the same document offline.

The library tests the catalog's own data. These tests hold what the service
adds: it serves all of it, unchanged, to a caller with an API key, and the
command prints it with no keys, no network and no provider SDK.
"""

import json
import os
import subprocess
import sys
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import MagicMock, patch

import pytest
from ai_api_unified import AIModelCatalog, get_model_catalog
from ai_api_unified.__version__ import __version__ as library_version
from ai_api_unified.ai_provider_registry import DICT_TUPLE_AI_PROVIDER_REGISTRY
from ai_api_unified.pricing import DICT_MODEL_INFO, pricing_registry
from fastapi.testclient import TestClient

from ai_api_unified_http import catalog
from ai_api_unified_http.__version__ import __version__ as service_version
from ai_api_unified_http.app import create_app
from ai_api_unified_http.openai_compat import LISTED_MODEL_ENGINES
from ai_api_unified_http.user_tokens import USER_TOKEN_SECRETS_ENV

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
CATALOG: str = "/v1/catalog"
# The registry prices OpenAI's Decisions API under its own model names.
DECISIONS_PREFIX: str = "decisions/"


@pytest.fixture
def body(client: TestClient) -> dict[str, Any]:
    response = client.get(CATALOG)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    return response.json()


def _models(body: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(m["provider"], m["model"]): m for m in body["models"]}


class TestAccess:
    def test_it_needs_a_key(self, anonymous_client: TestClient) -> None:
        assert anonymous_client.get(CATALOG).status_code == 401

    def test_a_user_token_does_not_open_it(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(USER_TOKEN_SECRETS_ENV, "a" * 64)
        minted = client.post("/v1/user-tokens", json={"user_id": "user-42"})
        assert minted.status_code == 200, minted.text
        bearer: dict[str, str] = {"Authorization": f"Bearer {minted.json()['token']}"}
        assert TestClient(create_app(), headers=bearer).get(CATALOG).status_code == 403

    def test_it_builds_no_client(self, client: TestClient) -> None:
        with patch("ai_api_unified_http.clients.AIFactory") as factory:
            assert client.get(CATALOG).status_code == 200
        assert factory.mock_calls == []


class TestCompleteness:
    def test_it_is_the_librarys_catalog_and_the_service_version(
        self, body: dict[str, Any]
    ) -> None:
        assert body.pop("service_version") == service_version
        assert body["library_version"] == library_version
        assert body == json.loads(get_model_catalog().model_dump_json())
        assert AIModelCatalog.model_validate(body) == get_model_catalog()

    def test_every_registered_engine_is_listed(self, body: dict[str, Any]) -> None:
        # Voyage among them, though the image does not install its extra.
        served: set[tuple[str, str]] = {
            (e["capability"], e["engine"]) for e in body["engines"]
        }
        registered: set[tuple[str, str]] = {
            ("text_to_speech" if capability == "voice" else capability, engine)
            for capability, engine in DICT_TUPLE_AI_PROVIDER_REGISTRY
        }
        assert ("embeddings", "voyage") in registered
        assert registered <= served

    def test_every_priced_model_is_listed(self, body: dict[str, Any]) -> None:
        priced: set[tuple[str, str]] = {
            (provider, model.removeprefix(DECISIONS_PREFIX))
            for provider, model in DICT_MODEL_INFO
        }
        assert priced <= set(_models(body))

    def test_it_covers_what_this_service_ships_with(self, body: dict[str, Any]) -> None:
        """Every model config/models.json names is in the catalog, on the
        engine it is named for, and not retired."""
        config: dict[str, Any] = json.loads(
            (REPO_ROOT / "config" / "models.json").read_text(encoding="utf-8")
        )
        engines: dict[tuple[str, str], dict[str, Any]] = {
            (e["capability"], e["engine"]): e for e in body["engines"]
        }
        named: int = 0
        for section in ("embeddings", "images", "videos", "speech_to_speech"):
            engine: dict[str, Any] = engines[(section, config[section]["engine"])]
            model: str = config[section]["model"]
            entry: dict[str, Any] = _models(body)[(engine["provider"], model)]
            assert entry["status"] != "retired", model
            assert section in entry["capabilities"], model
            named += 1
        assert named == 4


def test_every_text_to_speech_use_says_what_its_routes_can_do(
    body: dict[str, Any],
) -> None:
    # What a caller reads to choose a model for /v1/speech/stream or
    # /v1/speech/dialogue, before it holds a voice list.
    uses: list[tuple[str, dict[str, Any]]] = [
        (model["model"], use) for model in body["models"] for use in model["uses"]
    ]
    for model, use in uses:
        assert (use["speech"] is not None) == (
            use["capability"] == "text_to_speech"
        ), model
    speech: dict[str, dict[str, Any]] = {
        model: use["speech"] for model, use in uses if use["speech"] is not None
    }
    assert speech["gemini-3.8-flash-tts"] == {
        "supports_audio_chunks": True,
        "max_speakers": 2,
        "supports_multi_speaker": True,
    }
    assert speech["gpt-realtime-2.1-mini"]["supports_audio_chunks"] is False


def test_the_engines_the_openai_model_list_reads_are_in_the_catalog() -> None:
    # Imported at the top: conftest empties the module's own copy.
    assert LISTED_MODEL_ENGINES
    completions: set[str] = {
        e.engine
        for e in get_model_catalog().engines
        if e.capability.value == "completions"
    }
    assert set(LISTED_MODEL_ENGINES) <= completions


class TestLifecycle:
    def test_each_model_carries_its_registry_lifecycle(
        self, body: dict[str, Any]
    ) -> None:
        models: dict[tuple[str, str], dict[str, Any]] = _models(body)
        checked: int = 0
        for key, info in DICT_MODEL_INFO.items():
            if key not in models:
                continue
            sunset: str | None = (
                info.sunset_date.isoformat() if info.sunset_date else None
            )
            assert (
                models[key]["status"],
                models[key]["sunset_date"],
                models[key]["recommended_replacement"],
            ) == (info.status.value, sunset, info.recommended_replacement), key
            checked += 1
        assert checked > 100
        assert {m["status"] for m in body["models"]} == {
            "active",
            "deprecated",
            "retired",
        }

    def test_retired_models_are_served_though_engines_drop_them(
        self, body: dict[str, Any]
    ) -> None:
        retired: set[tuple[str, str]] = {
            key for key, m in _models(body).items() if m["status"] == "retired"
        }
        assert retired == {
            key for key, info in DICT_MODEL_INFO.items() if info.status == "retired"
        }
        listed: set[tuple[str, str]] = {
            (e["provider"], model) for e in body["engines"] for model in e["models"]
        }
        # What makes the top-level list the one to read for lifecycle.
        assert retired - listed

    def test_a_replacement_is_a_model_in_the_catalog(
        self, body: dict[str, Any]
    ) -> None:
        models: dict[tuple[str, str], dict[str, Any]] = _models(body)
        replaced: list[tuple[str, str]] = [
            (provider, m["recommended_replacement"])
            for (provider, _), m in models.items()
            if m["recommended_replacement"]
        ]
        assert replaced
        assert [key for key in replaced if key not in models] == []


class TestDescriptions:
    """Library 4.24.0 describes each model; the service serves the text as
    it is. The wording is the library's to change, so only its shape is held
    here."""

    def test_every_model_has_a_description_and_says_who_wrote_it(
        self, body: dict[str, Any]
    ) -> None:
        sources: set[str] = set()
        for model in body["models"]:
            name: str = model["model"]
            assert model["description"].strip(), name
            source: str = model["description_source"]
            if source == "published":
                assert model["description_url"].startswith("https://"), name
            else:
                assert source == "library", name
                assert model["description_url"] is None, name
            sources.add(source)
        assert sources == {"published", "library"}

    def test_a_library_description_is_the_purpose_of_one_of_its_uses(
        self, body: dict[str, Any]
    ) -> None:
        described: list[dict[str, Any]] = [
            m for m in body["models"] if m["description_source"] == "library"
        ]
        assert described
        for model in described:
            purposes: set[str] = {use["purpose"] for use in model["uses"]}
            assert model["description"] in purposes, model["model"]

    def test_every_use_has_its_capabilitys_purpose(self, body: dict[str, Any]) -> None:
        by_capability: dict[str, set[str]] = {}
        for model in body["models"]:
            for use in model["uses"]:
                by_capability.setdefault(use["capability"], set()).add(use["purpose"])
        assert by_capability
        for capability, purposes in by_capability.items():
            # One sentence a capability, the same on every model.
            assert len(purposes) == 1, capability
            assert next(iter(purposes)).strip(), capability

    def test_it_says_when_the_descriptions_were_checked(
        self, body: dict[str, Any]
    ) -> None:
        checked_on: date = date.fromisoformat(body["descriptions_checked_on"])
        assert checked_on == get_model_catalog().descriptions_checked_on

    def test_the_schema_documents_the_description_fields(
        self, client: TestClient
    ) -> None:
        schemas: dict[str, Any] = client.get("/openapi.json").json()["components"][
            "schemas"
        ]
        assert "descriptions_checked_on" in schemas["CatalogResponse"]["properties"]
        assert schemas["AIDescriptionSource"]["enum"] == ["published", "library"]
        model: dict[str, Any] = schemas["AICatalogModel"]["properties"]
        assert {"description", "description_source", "description_url"} <= set(model)
        assert "purpose" in schemas["AICatalogModelUse"]["properties"]


class TestPricing:
    def test_prices_are_the_librarys_as_exact_strings(
        self, body: dict[str, Any]
    ) -> None:
        """The library picks which rate a use shows; the service must not
        round it, drop it, or turn it into a number."""
        models: dict[tuple[str, str], dict[str, Any]] = _models(body)
        priced: int = 0
        for model in get_model_catalog().models:
            served: list[dict[str, Any]] = models[(model.provider, model.model)]["uses"]
            for use, sent in zip(model.uses, served, strict=True):
                rates: Any = use.pricing.token_rates if use.pricing else None
                pairs: list[tuple[Any, Any]] = [
                    (sent["input_usd_per_1m_tokens"], use.input_usd_per_1m_tokens),
                    (sent["output_usd_per_1m_tokens"], use.output_usd_per_1m_tokens),
                ]
                if rates is not None:
                    full: dict[str, Any] = sent["pricing"]["token_rates"]
                    pairs.append((full["input_per_1m"], rates.input_per_1m))
                    pairs.append((full["output_per_1m"], rates.output_per_1m))
                    priced += 1
                for got, rate in pairs:
                    assert got == (None if rate is None else str(rate)), model.model
        assert priced > 100

    def test_a_model_that_prices_audio_apart_says_so(
        self, body: dict[str, Any]
    ) -> None:
        """Library 4.30.0: audio input costs more than text on some models."""
        rates: list[dict[str, Any]] = [
            use["pricing"]["token_rates"]
            for m in body["models"]
            for use in m["uses"]
            if use["pricing"] and use["pricing"]["token_rates"]
        ]
        assert all(
            {"audio_input_per_1m", "cached_audio_input_per_1m"} <= set(rate)
            for rate in rates
        )
        assert any(rate["audio_input_per_1m"] is not None for rate in rates)
        assert any(rate["audio_input_per_1m"] is None for rate in rates)

    def test_a_price_that_is_not_per_token_is_only_in_pricing(
        self, body: dict[str, Any]
    ) -> None:
        other: list[dict[str, Any]] = [
            use
            for m in body["models"]
            for use in m["uses"]
            if use["pricing"] and use["pricing"]["unit"] != "token"
        ]
        assert other
        for use in other:
            assert use["input_usd_per_1m_tokens"] is None
            assert use["output_usd_per_1m_tokens"] is None

    def test_one_capability_can_have_two_prices(self, body: dict[str, Any]) -> None:
        uses: list[dict[str, Any]] = [
            use
            for use in _models(body)[("openai", "gpt-6-luna")]["uses"]
            if use["capability"] == "classification"
        ]
        decisions, chat = sorted(uses, key=lambda use: "openai" in use["engines"])
        assert decisions["engines"] == ["openai-decisions"]
        assert {"openai", "openai-responses"} <= set(chat["engines"])
        assert Decimal(decisions["output_usd_per_1m_tokens"]) != Decimal(
            chat["output_usd_per_1m_tokens"]
        )


# Runs the command with every provider SDK missing and sockets refused.
OFFLINE_SCRIPT: str = """
import importlib.abc, runpy, socket, sys

BLOCKED = (
    "openai", "anthropic", "boto3", "botocore", "google", "voyageai", "azure",
    "elevenlabs", "aws_sdk_bedrock_runtime", "fastapi", "redis",
)

class Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None

def refuse(*args, **kwargs):
    raise AssertionError("the catalog command used the network")

sys.meta_path.insert(0, Blocker())
socket.socket.connect = refuse
socket.getaddrinfo = refuse
runpy.run_module("ai_api_unified_http.catalog", run_name="__main__")
"""


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(["-m", "ai_api_unified_http.catalog"], id="as documented"),
        pytest.param(["-c", OFFLINE_SCRIPT], id="no SDK and no network"),
    ],
)
def test_the_command_prints_what_the_route_serves(
    client: TestClient, tmp_path: Path, arguments: list[str]
) -> None:
    """With an empty environment: no key, no models.json, no auth setting."""
    completed = subprocess.run(
        [sys.executable, *arguments],
        capture_output=True,
        check=False,
        cwd=tmp_path,
        env={"PYTHONPATH": os.pathsep.join([str(REPO_ROOT / "src"), *sys.path])},
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr.decode()
    # Only the document is on stdout, byte for byte the route's.
    assert completed.stdout == client.get(CATALOG).content + b"\n"
    assert completed.stderr == b""


class TestAPriceThatChangesWhileTheServiceRuns:
    MODEL: ClassVar[tuple[str, str]] = ("google", "gemini-3.8-flash-tts")

    def _price_on(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch, day: date
    ) -> dict[str, Any]:
        clock = MagicMock(wraps=datetime)
        clock.now.side_effect = lambda tz=None: datetime(
            day.year, day.month, day.day, 12, tzinfo=UTC
        )
        monkeypatch.setattr(pricing_registry, "datetime", clock)
        monkeypatch.setattr(catalog, "datetime", clock)
        body = client.get(CATALOG).json()
        [use] = _models(body)[self.MODEL]["uses"]
        return use["pricing"]

    def test_the_catalog_is_not_yesterdays(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The catalog is kept between requests. Google's announced price
        # starts on its day, on a service that was started before it.
        before = self._price_on(client, monkeypatch, date(2026, 12, 31))
        after = self._price_on(client, monkeypatch, date(2027, 1, 1))
        assert before["upcoming"]["effective_date"] == "2027-01-01"
        assert after["token_rates"] == before["upcoming"]["token_rates"]
        assert after["token_rates"] != before["token_rates"]
        assert after["upcoming"] is None

    def test_it_is_built_once_a_day(self) -> None:
        assert catalog.catalog_json() is catalog.catalog_json()
