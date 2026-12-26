# tests/test_media_options.py

"""
The settings one image or video engine has and the others do not.

The engines are the library's own Gemini classes with the provider call
replaced, so its properties classes decide what is accepted.
"""

import base64
import time
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import pytest
from ai_api_unified import AIBaseVideoProperties
from ai_api_unified.images.ai_google_gemini_images import (
    AIGoogleGeminiImageProperties,
    AIGoogleGeminiImages,
)
from ai_api_unified.images.ai_openai_images import AIOpenAIImages
from ai_api_unified.videos.ai_google_gemini_videos import (
    AIGoogleGeminiVideoProperties,
    AIGoogleGeminiVideos,
)
from fastapi.testclient import TestClient

from ai_api_unified_http import artifacts
from ai_api_unified_http.app import create_app
from ai_api_unified_http.auth import AUTH_DISABLED_ENV
from ai_api_unified_http.media_options import video_properties
from ai_api_unified_http.schemas import VideoRequest

IMAGES: str = "/v1/images"
VIDEOS: str = "/v1/videos"
PNG: bytes = b"\x89PNG\r\n\x1a\n-not-a-whole-image"
CALLER: str = "anonymous"


def _inline(data: bytes = PNG, mime_type: str = "image/png") -> dict[str, str]:
    return {"mime_type": mime_type, "data": base64.b64encode(data).decode()}


def _engine(parent: type) -> Any:
    """An engine of the library's class that builds no provider client."""
    return object.__new__(type(f"Test{parent.__name__}", (parent,), {}))


def _job(submitted: list[Any]) -> Any:
    """The one job handed over; it starts on a worker thread."""
    deadline: float = time.monotonic() + 5
    while not submitted and time.monotonic() < deadline:
        time.sleep(0.01)
    [given] = submitted
    return given


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> TestClient:
    monkeypatch.setenv(AUTH_DISABLED_ENV, "true")
    monkeypatch.setenv(artifacts.ARTIFACT_DIR_ENV, str(tmp_path))
    return TestClient(create_app())


@pytest.fixture
def submitted() -> Iterator[list[Any]]:
    """The properties each accepted video job was given."""
    jobs: list[Any] = []

    def run(caller: str, record: Any, engine: Any, prompt: str, given: Any) -> None:
        jobs.append(given)

    with (
        patch(
            "ai_api_unified_http.routes_v1.get_video_client",
            return_value=_engine(AIGoogleGeminiVideos),
        ),
        patch("ai_api_unified_http.routes_v1.run_video_job", side_effect=run),
    ):
        yield jobs


class TestVideo:
    def test_the_engines_own_settings_reach_it(
        self, client: TestClient, submitted: list[Any]
    ) -> None:
        response = client.post(
            VIDEOS,
            json={
                "prompt": "a sunset",
                "num_videos": 2,
                "image": _inline(b"first"),
                "last_frame_image": _inline(b"last"),
                "reference_images": [_inline(b"one"), _inline(b"two")],
                "negative_prompt": "rain",
                "person_generation": "dont_allow",
                "generate_audio": False,
                "enhance_prompt": True,
                "compression_quality": "lossless",
            },
        )
        assert response.status_code == 200, response.text
        given = _job(submitted)
        assert isinstance(given, AIGoogleGeminiVideoProperties)
        assert given.num_videos == 2
        assert given.image.bytes_data == b"first"
        assert given.last_frame_image.bytes_data == b"last"
        assert [one.bytes_data for one in given.reference_images] == [b"one", b"two"]
        assert (given.negative_prompt, given.person_generation) == (
            "rain",
            "dont_allow",
        )
        assert (given.generate_audio, given.enhance_prompt) == (False, True)
        assert given.compression_quality == "LOSSLESS"
        assert given.download_outputs is True

    def test_a_setting_left_out_leaves_the_deployments_default(
        self, client: TestClient, submitted: list[Any]
    ) -> None:
        # The library applies a configured default only to a field not set.
        client.post(VIDEOS, json={"prompt": "a sunset"})
        given = _job(submitted)
        assert given.model_fields_set == {"output_format", "download_outputs"}

    def test_an_image_made_here_is_sent_by_its_id(
        self, client: TestClient, submitted: list[Any]
    ) -> None:
        with patch("ai_api_unified_http.routes_v1._caller_of", return_value=CALLER):
            stored = artifacts.store_artifact(CALLER, b"made", mime_type="image/png")
            response = client.post(
                VIDEOS,
                json={
                    "prompt": "it moves",
                    "image": {"artifact_id": stored.artifact_id},
                },
            )
        assert response.status_code == 200, response.text
        assert _job(submitted).image.bytes_data == b"made"

    def test_another_callers_image_is_not_found(
        self, client: TestClient, submitted: list[Any]
    ) -> None:
        stored = artifacts.store_artifact("someone-else", b"x", mime_type="image/png")
        response = client.post(
            VIDEOS,
            json={"prompt": "it moves", "image": {"artifact_id": stored.artifact_id}},
        )
        assert response.status_code == 404, response.text
        assert submitted == []

    @pytest.mark.parametrize(
        ("fields", "reason"),
        [
            ({"aspect_ratio": "4:3"}, "aspect_ratio"),
            ({"fps": 24}, "fps"),
            ({"person_generation": "everyone"}, "person_generation"),
            ({"image": _inline(b"x", "text/plain")}, "where an image is needed"),
        ],
    )
    def test_what_the_engine_refuses_is_refused_at_once(
        self,
        client: TestClient,
        submitted: list[Any],
        fields: dict[str, Any],
        reason: str,
    ) -> None:
        response = client.post(VIDEOS, json={"prompt": "a sunset", **fields})
        assert response.status_code == 400, response.text
        assert reason in response.json()["detail"]
        assert submitted == []

    def test_a_refusal_does_not_quote_the_image(
        self, client: TestClient, submitted: list[Any]
    ) -> None:
        response = client.post(
            VIDEOS,
            json={"prompt": "x", "fps": 24, "image": _inline(b"SECRET-PIXELS")},
        )
        assert response.status_code == 400
        assert "SECRET" not in response.text

    @pytest.mark.parametrize("name", ["file_path", "remote_uri", "url"])
    def test_an_image_is_never_a_server_file_or_an_address(
        self, client: TestClient, submitted: list[Any], name: str
    ) -> None:
        response = client.post(
            VIDEOS, json={"prompt": "x", "image": {name: "/etc/passwd"}}
        )
        assert response.status_code in (400, 422), response.text
        assert submitted == []

    def test_no_field_names_a_bucket(self) -> None:
        # Google would open either with this service's cloud identity.
        assert not {"output_gcs_uri", "source_video"} & set(VideoRequest.model_fields)

    def test_an_engine_without_a_class_of_its_own_takes_the_common_ones(self) -> None:
        given = video_properties(object(), {"num_videos": 1, "fps": None})
        assert type(given) is AIBaseVideoProperties

    def test_the_videos_own_facts_come_back(self, client: TestClient) -> None:
        with patch("ai_api_unified_http.routes_v1._caller_of", return_value=CALLER):
            stored = artifacts.store_artifact(
                CALLER,
                b"v",
                mime_type="video/mp4",
                kind="video",
                facts={"width": 1280, "height": 720, "has_audio": True},
            )
            job = artifacts.JobRecord(
                job_id=artifacts.new_id(),
                status="ready",
                artifact_ids=[stored.artifact_id],
            )
            artifacts.write_job(CALLER, job)
            body: dict[str, Any] = client.get(f"{VIDEOS}/{job.job_id}").json()
        [ref] = body["artifacts"]
        assert (ref["width"], ref["height"], ref["has_audio"]) == (1280, 720, True)
        assert ref["fps"] is None


class TestImages:
    @pytest.fixture
    def drawn(self) -> Iterator[list[Any]]:
        seen: list[Any] = []

        def draw(self: Any, prompt: str, given: Any) -> list[bytes]:
            seen.append(given)
            return [PNG]

        with (
            patch.object(AIGoogleGeminiImages, "generate_images", draw),
            patch(
                "ai_api_unified_http.routes_v1.get_images_client",
                return_value=_engine(AIGoogleGeminiImages),
            ),
        ):
            yield seen

    def test_geminis_own_settings_reach_it(
        self, client: TestClient, drawn: list[Any]
    ) -> None:
        response = client.post(
            IMAGES,
            json={
                "prompt": "a fox",
                "aspect_ratio": "9:16",
                "person_generation": "dont_allow",
            },
        )
        assert response.status_code == 200, response.text
        [given] = drawn
        assert isinstance(given, AIGoogleGeminiImageProperties)
        assert (given.aspect_ratio, given.person_generation) == ("9:16", "dont_allow")

    def test_without_them_the_request_is_as_it_was(
        self, client: TestClient, drawn: list[Any]
    ) -> None:
        client.post(IMAGES, json={"prompt": "a fox"})
        [given] = drawn
        assert not isinstance(given, AIGoogleGeminiImageProperties)
        assert (given.width, given.height) == (None, None)

    def test_an_engine_without_the_setting_refuses_it(self, client: TestClient) -> None:
        with patch(
            "ai_api_unified_http.routes_v1.get_images_client",
            return_value=_engine(AIOpenAIImages),
        ):
            response = client.post(
                IMAGES, json={"prompt": "a fox", "aspect_ratio": "9:16"}
            )
        assert response.status_code == 400, response.text
        assert "does not take aspect_ratio" in response.json()["detail"]
