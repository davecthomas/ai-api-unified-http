# tests/test_model_capabilities.py

"""
What a model can do, as the library describes it, and the one embedding that
takes media.
"""

import base64
from datetime import date
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from ai_api_unified import (
    AICompletionsCapabilitiesBase,
    AIEmbeddingsCapabilitiesBase,
    AIThinkingCapabilities,
    AIThinkingLevel,
    SupportedDataType,
)
from ai_api_unified.embeddings.ai_google_gemini_embeddings import (
    GoogleGeminiEmbeddings,
)
from fastapi.testclient import TestClient

from ai_api_unified_http.app import create_app
from ai_api_unified_http.auth import AUTH_DISABLED_ENV
from ai_api_unified_http.schemas import ModelCapabilities

MULTIMODAL: str = "/v1/embeddings/multimodal"
CLIENT: str = "ai_api_unified_http.routes_v1.get_embeddings_client"
# Library fields with no field of their own: how a program calls the library,
# prices (in the catalog entries), and the tools (`builtin_tool_specs`).
NOT_SERVED: set[str] = {
    "supports_async",
    "pricing",
    "builtin_tools",
    "supports_native_builtin_tools",
    "thinking",
}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv(AUTH_DISABLED_ENV, "true")
    return TestClient(create_app())


class _Embeddings(GoogleGeminiEmbeddings):
    """The library's engine, with its limits given and its call replaced."""

    model_name = "test-multimodal"
    described = AIEmbeddingsCapabilitiesBase(
        supported_data_types=[SupportedDataType.TEXT, SupportedDataType.IMAGE],
        default_dimensions=3072,
        recommended_dimensions=[768, 1536, 3072],
        max_images_per_request=1,
    )

    def __init__(self) -> None:
        # Not the engine's own: that one builds a Google client.
        self.seen: list[Any] = []

    @property
    def capabilities(self) -> AIEmbeddingsCapabilitiesBase:
        return self.described

    def _generate_embeddings_multimodal_provider(self, params: Any) -> dict[str, Any]:
        self.seen.append(params)
        return {"embedding": [0.1, 0.2, 0.3]}


def _image(mime_type: str = "image/png") -> dict[str, str]:
    return {"mime_type": mime_type, "data": base64.b64encode(b"pixels").decode()}


class TestModelCapabilities:
    def test_no_field_of_the_librarys_is_dropped(self) -> None:
        described: set[str] = set(AICompletionsCapabilitiesBase.model_fields)
        assert described - NOT_SERVED <= set(ModelCapabilities.model_fields)

    def test_the_models_route_describes_one_model(self, client: TestClient) -> None:
        fake = MagicMock()
        fake.model_name = "claude-opus-5-6"
        fake.capabilities = AICompletionsCapabilitiesBase(
            context_window_length=1_000_000,
            knowledge_cutoff_date=date(2026, 6, 1),
            reasoning=True,
            supported_data_types=[SupportedDataType.TEXT, SupportedDataType.IMAGE],
            supports_tool_use=True,
            thinking=AIThinkingCapabilities(
                levels=[AIThinkingLevel.LOW, AIThinkingLevel.HIGH]
            ),
        )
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
            response = client.get("/v1/models", params={"engine": "claude"})
        assert response.status_code == 200, response.text
        body: dict[str, Any] = response.json()["capabilities"]
        assert body["context_window_length"] == 1_000_000
        assert body["knowledge_cutoff_date"] == "2026-06-01"
        assert body["thinking_levels"] == ["low", "high"]
        assert body["supported_data_types"] == ["text", "image"]
        assert (body["reasoning"], body["supports_tool_use"]) == (True, True)


class TestEmbeddings:
    def test_a_model_says_what_it_reads(self, client: TestClient) -> None:
        with patch(CLIENT, return_value=_Embeddings()):
            response = client.get(
                "/v1/embeddings/capabilities", params={"engine": "google-gemini"}
            )
        assert response.status_code == 200, response.text
        body: dict[str, Any] = response.json()
        assert body["supported_data_types"] == ["text", "image"]
        assert body["default_dimensions"] == 3072
        assert body["max_images_per_request"] == 1

    def test_text_and_an_image_give_one_vector(self, client: TestClient) -> None:
        engine = _Embeddings()
        with patch(CLIENT, return_value=engine):
            response = client.post(
                MULTIMODAL,
                json={
                    "engine": "google-gemini",
                    "text": "a red bicycle",
                    "attachments": [_image()],
                },
            )
        assert response.status_code == 200, response.text
        body: dict[str, Any] = response.json()
        assert body["vectors"] == [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]
        assert body["request_id"]
        [params] = engine.seen
        assert params.text == "a red bicycle"
        assert params.included_data == [b"pixels"]
        assert params.included_types == [SupportedDataType.IMAGE]

    @pytest.mark.parametrize(
        ("fields", "reason"),
        [
            ({}, "requires text, media"),
            ({"attachments": [_image("application/zip")]}, "cannot be embedded"),
            ({"attachments": [_image("video/mp4")]}, "video"),
            ({"attachments": [_image(), _image()]}, "at most 1 images"),
        ],
    )
    def test_what_the_model_cannot_read_is_refused(
        self, client: TestClient, fields: dict[str, Any], reason: str
    ) -> None:
        engine = _Embeddings()
        with patch(CLIENT, return_value=engine):
            response = client.post(
                MULTIMODAL, json={"engine": "google-gemini", **fields}
            )
        assert response.status_code == 400, response.text
        assert reason in response.json()["detail"]
        assert "pixels" not in response.text
        assert engine.seen == []
