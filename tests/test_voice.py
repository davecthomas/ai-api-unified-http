# tests/test_voice.py

"""
The voice catalogue, and the guards in front of synthesis.

Engines differ more here than anywhere else in the API. One has no emotion
control; another has emotion control and speech to text, and streams on some of
its models; one publishes nine voices and another publishes several thousand. A
caller cannot assume any of it, which is why the catalogue exists and why these
tests care that it reports the engine's own answers rather than a table.

The synthesis call itself is covered as far as a mocked client can take it —
that the right provider method is reached with the right arguments. Whether the
provider then produces audio is not something this suite can decide.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from ai_api_unified.voice.ai_voice_base import AIVoiceCapabilities
from ai_api_unified.voice.ai_voice_google import AIVoiceGoogle
from ai_api_unified.voice.audio_models import AudioFormat
from fastapi.testclient import TestClient

from ai_api_unified_http import artifacts, clients, rate_limit
from ai_api_unified_http.app import create_app
from ai_api_unified_http.auth import API_KEYS_ENV
from ai_api_unified_http.schemas import MAX_VOICES_RETURNED

KEY: str = "voice-caller-key"
AUDIO: bytes = b"ID3\x04\x00" + b"audio" * 200


def _voice(voice_id: str, locale: str = "en-US") -> SimpleNamespace:
    return SimpleNamespace(
        voice_id=voice_id,
        voice_name=voice_id.title(),
        language="en",
        accent="american",
        locale=locale,
        gender="female",
    )


def _format(key: str, extension: str) -> SimpleNamespace:
    return SimpleNamespace(
        key=key, description=key, file_extension=extension, sample_rate_hz=24000
    )


def _capabilities(**overrides) -> SimpleNamespace:
    base = {
        "supports_ssml": False,
        "supports_streaming": True,
        "supports_speech_to_text": False,
        "supports_emotion_control": False,
        "supports_word_timestamps": False,
        "min_speaking_rate": 0.25,
        "max_speaking_rate": 4.0,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _model(name: str, is_default: bool = False, **overrides) -> SimpleNamespace:
    """A library speech model, with its own capabilities (library 4.13.0)."""
    return SimpleNamespace(
        name=name,
        display_name=name.upper(),
        description=f"{name} speech",
        is_default=is_default,
        capabilities=_capabilities(**overrides),
    )


def _client(voices=None, model: str = "tts-1-hd", **capability_overrides) -> MagicMock:
    fake = MagicMock()
    fake.engine = "openai"
    fake.list_available_voices = voices or [_voice("alloy"), _voice("nova")]
    fake.list_output_formats = [
        _format("mp3_24000", ".mp3"),
        _format("flac_24000", ".flac"),
    ]
    fake.common_vendor_capabilities = _capabilities(**capability_overrides)
    fake.selected_model = _model(
        model, is_default=model == "tts-1-hd", **capability_overrides
    )
    fake.list_models_capabilities = [
        fake.selected_model if model == "tts-1-hd" else _model("tts-1-hd", True),
        (
            fake.selected_model
            if model == "gpt-4o-mini-tts"
            else _model("gpt-4o-mini-tts", supports_emotion_control=True)
        ),
    ]
    fake.selected_voice = fake.list_available_voices[0]
    fake.default_audio_format = fake.list_output_formats[0]
    fake.text_to_voice = MagicMock(return_value=AUDIO)
    fake.text_to_voice_with_emotion_prompt = MagicMock(return_value=AUDIO)
    fake.get_audio_duration = MagicMock(return_value=1.5)
    fake.get_voices_by_locale = MagicMock(return_value=[_voice("alloy")])
    return fake


@pytest.fixture(autouse=True)
def clean() -> None:
    rate_limit.reset_counter()
    clients.reset_pools()
    yield
    rate_limit.reset_counter()
    clients.reset_pools()


@pytest.fixture
def store(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(artifacts.ARTIFACT_DIR_ENV, str(tmp_path))
    return tmp_path


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, store) -> TestClient:
    monkeypatch.setenv(API_KEYS_ENV, f"voice:{KEY}")
    return TestClient(create_app())


def _auth() -> dict:
    return {"Authorization": f"Bearer {KEY}"}


def _pooled(fake: MagicMock):
    return patch("ai_api_unified_http.routes_v1.get_voice_client", return_value=fake)


class TestCatalogue:
    def test_it_reports_the_engines_own_answers(self, client: TestClient) -> None:
        fake = _client()
        with _pooled(fake):
            body = client.get("/v1/voices", headers=_auth()).json()

        assert body["engine"] == "openai"
        assert [v["voice_id"] for v in body["voices"]] == ["alloy", "nova"]
        assert [f["key"] for f in body["audio_formats"]] == ["mp3_24000", "flac_24000"]
        assert body["default_voice_id"] == "alloy"
        assert body["default_audio_format"] == "mp3_24000"

    def test_capabilities_come_from_the_engine_not_a_table(
        self, client: TestClient
    ) -> None:
        # The whole point of publishing these: two engines disagree, and a
        # caller reads the answer rather than guessing from the engine name.
        fake = _client(supports_emotion_control=True, supports_streaming=False)
        with _pooled(fake):
            caps = client.get("/v1/voices", headers=_auth()).json()["capabilities"]
        assert caps["supports_emotion_control"] is True
        assert caps["supports_streaming"] is False
        assert caps["max_speaking_rate"] == 4.0

    def test_every_capability_the_library_describes_is_returned(
        self, client: TestClient
    ) -> None:
        # The library's own descriptor, so a field it has and this route
        # drops shows up here.
        described = AIVoiceCapabilities(
            supported_languages=["en", "fr"],
            supported_locales=["en-US"],
            supported_audio_formats=[
                AudioFormat(
                    key="mp3_24000",
                    description="MP3",
                    file_extension=".mp3",
                    sample_rate_hz=24000,
                )
            ],
            supports_custom_voice=True,
            supports_viseme_events=True,
        )
        fake = _client()
        fake.selected_model.capabilities = described
        with _pooled(fake):
            caps = client.get("/v1/voices", headers=_auth()).json()["capabilities"]
        # Worked out by the library, but fields all the same to a caller.
        assert set(caps) == {
            *type(described).model_fields,
            *type(described).model_computed_fields,
        }
        assert caps["supported_languages"] == ["en", "fr"]
        assert caps["supported_locales"] == ["en-US"]
        [audio_format] = caps["supported_audio_formats"]
        assert audio_format["key"] == "mp3_24000"
        assert audio_format["sample_rate_hz"] == 24000
        assert caps["supports_custom_voice"] is True
        assert caps["supports_viseme_events"] is True
        assert caps["supports_batch_synthesis"] is False

    def test_a_large_catalogue_is_paged_and_the_total_is_honest(
        self, client: TestClient
    ) -> None:
        # One engine publishes thousands of voices. Returning them all would be
        # a payload rather than a menu, and truncating without saying so would
        # be a lie about what the engine offers.
        many = [_voice(f"v{n}") for n in range(MAX_VOICES_RETURNED + 250)]
        fake = _client(voices=many)
        with _pooled(fake):
            body = client.get("/v1/voices", headers=_auth()).json()

        assert len(body["voices"]) == MAX_VOICES_RETURNED
        assert body["total_voices"] == MAX_VOICES_RETURNED + 250

    def test_every_entry_is_reachable_page_by_page(self, client: TestClient) -> None:
        many = [_voice(f"v{n}") for n in range(MAX_VOICES_RETURNED * 2 + 50)]
        seen: list[str] = []
        offsets: list[int | None] = [0]
        with _pooled(_client(voices=many)):
            while offsets[-1] is not None:
                body = client.get(
                    "/v1/voices", params={"offset": offsets[-1]}, headers=_auth()
                ).json()
                seen += [voice["voice_id"] for voice in body["voices"]]
                offsets.append(body["next_offset"])

        assert offsets == [0, MAX_VOICES_RETURNED, MAX_VOICES_RETURNED * 2, None]
        assert seen == [voice.voice_id for voice in many]

    def test_a_list_that_fits_exactly_has_no_next_page(
        self, client: TestClient
    ) -> None:
        many = [_voice(f"v{n}") for n in range(MAX_VOICES_RETURNED)]
        with _pooled(_client(voices=many)):
            body = client.get("/v1/voices", headers=_auth()).json()
        assert len(body["voices"]) == MAX_VOICES_RETURNED
        assert body["next_offset"] is None

    def test_an_offset_past_the_end_is_an_empty_page(self, client: TestClient) -> None:
        with _pooled(_client(voices=[_voice("a")])):
            body = client.get("/v1/voices?offset=500", headers=_auth()).json()
        assert (body["voices"], body["next_offset"]) == ([], None)
        assert body["total_voices"] == 1

    def test_a_negative_offset_is_refused(self, client: TestClient) -> None:
        response = client.get("/v1/voices?offset=-1", headers=_auth())
        assert response.status_code == 422

    def test_every_google_voice_is_on_the_first_page(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The library's own list: each voice once per locale, one voice's
        # locales together. The first 200 held three voices of thirty.
        monkeypatch.setattr(
            AIVoiceGoogle, "_create_tts_client", lambda self: MagicMock()
        )
        google = AIVoiceGoogle(engine="google", model_name="gemini-3.8-flash-tts")
        library = google.list_available_voices
        names: set[str] = {voice.voice_id for voice in library}
        assert len(library) > MAX_VOICES_RETURNED > len(names)

        with _pooled(_client(voices=library)):
            body = client.get("/v1/voices", headers=_auth()).json()

        first = body["voices"][: len(names)]
        assert {voice["voice_id"] for voice in first} == names
        assert {voice["locale"] for voice in first} == {library[0].locale}
        assert body["total_voices"] == len(library)

    def test_a_locale_narrows_the_list(self, client: TestClient) -> None:
        fake = _client()
        with _pooled(fake):
            body = client.get("/v1/voices?locale=en-GB", headers=_auth()).json()
        fake.get_voices_by_locale.assert_called_once_with("en-GB")
        assert body["total_voices"] == 1

    def test_the_catalogue_needs_a_key(self, client: TestClient) -> None:
        assert client.get("/v1/voices").status_code == 401


class TestSynthesisGuards:
    """Refusing here beats synthesizing something the engine cannot honour."""

    def test_emotion_is_refused_when_the_engine_reports_none(
        self, client: TestClient
    ) -> None:
        # Sending it anyway would be billed and the direction silently dropped.
        fake = _client(supports_emotion_control=False)
        with _pooled(fake):
            response = client.post(
                "/v1/speech",
                json={"text": "hello", "emotion_prompt": "sound cheerful"},
                headers=_auth(),
            )
        assert response.status_code == 400
        assert "emotion" in response.json()["detail"].lower()
        fake.text_to_voice_with_emotion_prompt.assert_not_called()

    def test_emotion_is_allowed_when_the_engine_reports_it(
        self, client: TestClient, store
    ) -> None:
        fake = _client(supports_emotion_control=True)
        with _pooled(fake):
            response = client.post(
                "/v1/speech",
                json={"text": "hello", "emotion_prompt": "sound cheerful"},
                headers=_auth(),
            )
        assert response.status_code == 200
        kwargs = fake.text_to_voice_with_emotion_prompt.call_args.kwargs
        assert kwargs["emotion_prompt"] == "sound cheerful"
        fake.text_to_voice.assert_not_called()

    def test_ssml_is_refused_when_the_engine_reports_none(
        self, client: TestClient
    ) -> None:
        fake = _client(supports_ssml=False)
        with _pooled(fake):
            response = client.post(
                "/v1/speech",
                json={"text": "<speak>hi</speak>", "use_ssml": True},
                headers=_auth(),
            )
        assert response.status_code == 400
        fake.text_to_voice.assert_not_called()

    def test_an_unknown_voice_is_refused_before_the_provider_is_called(
        self, client: TestClient
    ) -> None:
        fake = _client()
        with _pooled(fake):
            response = client.post(
                "/v1/speech", json={"text": "hi", "voice_id": "nope"}, headers=_auth()
            )
        assert response.status_code == 400
        assert "/v1/voices" in response.json()["detail"]
        fake.text_to_voice.assert_not_called()

    def test_an_unknown_format_is_refused(self, client: TestClient) -> None:
        fake = _client()
        with _pooled(fake):
            response = client.post(
                "/v1/speech",
                json={"text": "hi", "audio_format": "wav_96000"},
                headers=_auth(),
            )
        assert response.status_code == 400
        fake.text_to_voice.assert_not_called()

    def test_an_unknown_voice_names_the_model_that_lacks_it(
        self, client: TestClient
    ) -> None:
        # From library 4.14.0 the openai models offer different voices, so
        # "not offered by this engine" would be wrong for a voice another
        # model of the same engine has.
        fake = _client(model="gpt-realtime-2.1-mini")
        with _pooled(fake):
            response = client.post(
                "/v1/speech", json={"text": "hi", "voice_id": "onyx"}, headers=_auth()
            )
        assert response.status_code == 400
        assert "the openai speech model gpt-realtime-2.1-mini" in (
            response.json()["detail"]
        )

    @pytest.mark.parametrize("rate", [0.2, 1.6])
    def test_a_rate_outside_the_models_range_is_refused(
        self, client: TestClient, rate: float
    ) -> None:
        # Library 4.14.0's Realtime models take 0.25 to 1.5 and refuse the rest
        # with a ValueError, which would otherwise be a 500.
        fake = _client(model="gpt-realtime-2.1-mini", max_speaking_rate=1.5)
        with _pooled(fake):
            response = client.post(
                "/v1/speech",
                json={"text": "hi", "speaking_rate": rate},
                headers=_auth(),
            )
        assert response.status_code == 400, response.text
        assert "from 0.25 to 1.5" in response.json()["detail"]
        fake.text_to_voice.assert_not_called()

    def test_a_rate_at_the_models_limit_is_sent(self, client: TestClient) -> None:
        fake = _client(model="gpt-realtime-2.1-mini", max_speaking_rate=1.5)
        with _pooled(fake):
            response = client.post(
                "/v1/speech", json={"text": "hi", "speaking_rate": 1.5}, headers=_auth()
            )
        assert response.status_code == 200, response.text
        assert fake.text_to_voice.call_args.kwargs["speaking_rate"] == 1.5

    def test_a_model_that_reports_no_range_is_not_checked(
        self, client: TestClient
    ) -> None:
        fake = _client(min_speaking_rate=None, max_speaking_rate=None)
        with _pooled(fake):
            response = client.post(
                "/v1/speech", json={"text": "hi", "speaking_rate": 3.5}, headers=_auth()
            )
        assert response.status_code == 200, response.text

    def test_an_engine_with_no_defaults_is_503_not_a_type_error(
        self, client: TestClient
    ) -> None:
        # The base class defaults voice and format to None; every concrete
        # provider makes them required keyword arguments. Passing None through
        # would be a TypeError from inside the provider.
        fake = _client()
        fake.selected_voice = None
        fake.default_audio_format = None
        with _pooled(fake):
            response = client.post("/v1/speech", json={"text": "hi"}, headers=_auth())
        assert response.status_code == 503
        fake.text_to_voice.assert_not_called()

    def test_an_empty_result_is_502_not_an_empty_artifact(
        self, client: TestClient, store
    ) -> None:
        fake = _client()
        fake.text_to_voice = MagicMock(return_value=b"")
        with _pooled(fake):
            response = client.post("/v1/speech", json={"text": "hi"}, headers=_auth())
        assert response.status_code == 502

    def test_speech_needs_a_key(self, client: TestClient) -> None:
        assert client.post("/v1/speech", json={"text": "hi"}).status_code == 401


class TestSynthesisCallShape:
    """As far as a mocked client can go: the right call, the right arguments."""

    def test_the_provider_is_called_with_keywords_only(
        self, client: TestClient, store
    ) -> None:
        # The concrete providers narrow the base signature and accept nothing
        # positionally. This is the bug that a live call found and a mocked
        # test would otherwise have missed.
        fake = _client()
        with _pooled(fake):
            client.post(
                "/v1/speech",
                json={"text": "hello there", "speaking_rate": 1.25},
                headers=_auth(),
            )
        call = fake.text_to_voice.call_args
        assert call.args == ()
        assert call.kwargs["text_to_convert"] == "hello there"
        assert call.kwargs["speaking_rate"] == 1.25

    def test_defaults_are_resolved_to_real_objects(
        self, client: TestClient, store
    ) -> None:
        fake = _client()
        with _pooled(fake):
            client.post("/v1/speech", json={"text": "hi"}, headers=_auth())
        kwargs = fake.text_to_voice.call_args.kwargs
        assert kwargs["voice"] is fake.selected_voice
        assert kwargs["audio_format"] is fake.default_audio_format


class TestStoredClip:
    def test_the_clip_is_stored_and_returned_as_a_reference(
        self, client: TestClient, store
    ) -> None:
        fake = _client()
        with _pooled(fake):
            body = client.post(
                "/v1/speech",
                json={"text": "hi", "audio_format": "mp3_24000"},
                headers=_auth(),
            ).json()

        assert body["artifact"]["size_bytes"] == len(AUDIO)
        assert body["artifact"]["mime_type"] == "audio/mpeg"
        assert body["artifact"]["url_path"].startswith("/v1/artifacts/")
        assert body["duration_seconds"] == 1.5

    def test_the_clip_fetches_back_byte_for_byte(
        self, client: TestClient, store
    ) -> None:
        fake = _client()
        with _pooled(fake):
            body = client.post(
                "/v1/speech", json={"text": "hi"}, headers=_auth()
            ).json()
        fetched = client.get(body["artifact"]["url_path"], headers=_auth())
        assert fetched.content == AUDIO
        assert fetched.headers["content-length"] == str(len(AUDIO))

    def test_the_format_extension_decides_the_served_type(
        self, client: TestClient, store
    ) -> None:
        fake = _client()
        with _pooled(fake):
            body = client.post(
                "/v1/speech",
                json={"text": "hi", "audio_format": "flac_24000"},
                headers=_auth(),
            ).json()
        assert body["artifact"]["mime_type"] == "audio/flac"

    def test_a_missing_duration_does_not_fail_a_paid_call(
        self, client: TestClient, store
    ) -> None:
        # The clip exists and has been billed by then; its length is a
        # convenience, not the result.
        fake = _client()
        fake.get_audio_duration = MagicMock(side_effect=RuntimeError("no decoder"))
        with _pooled(fake):
            response = client.post("/v1/speech", json={"text": "hi"}, headers=_auth())
        assert response.status_code == 200
        assert response.json()["duration_seconds"] is None


class TestUnconfiguredEngine:
    def test_no_engine_configured_is_503(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The voice engine has no default, and the library says so. Since
        # 3.2.0 it names the models.json field, `voice.engine`, rather than
        # the deprecated AI_VOICE_ENGINE key. It reaches the caller as a 503
        # naming the setting, not a 500. This test once appeared to show 2.24
        # defaulting the engine; what it actually showed was the library
        # reading the developer's .env from the working directory, which the
        # conftest now prevents. The shipped config/models.json sets an
        # engine, so the file is turned off here (blank is the library's off).
        monkeypatch.delenv("AI_VOICE_ENGINE", raising=False)
        monkeypatch.setenv("AI_MODELS_CONFIG", "")
        response = client.get("/v1/voices", headers=_auth())
        assert response.status_code == 503
        assert "voice.engine" in response.json()["detail"]

    def test_an_unloadable_engine_is_503_not_500(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AI_VOICE_ENGINE", "not-a-real-engine")
        response = client.get("/v1/voices", headers=_auth())
        assert response.status_code == 503


class TestSurface:
    def test_both_paths_are_published(self, client: TestClient) -> None:
        paths = client.get("/openapi.json").json()["paths"]
        assert "/v1/voices" in paths
        assert "/v1/speech" in paths

    def test_speech_to_text_has_its_own_paths(self, client: TestClient) -> None:
        # Transcription lives on /v1/transcriptions (1.41.0), across engines,
        # not on the single configured voice engine.
        paths = client.get("/openapi.json").json()["paths"]
        assert "/v1/transcriptions" in paths
        assert "/v1/transcriptions/engines" in paths


class TestModelChoice:
    """From 1.46.0 a speech request chooses its model (library 4.13.0)."""

    @staticmethod
    def _by_model(**clients: MagicMock):
        """Patch the pool to hand out one fake per model; None is the default."""

        def pick(model: str | None = None, *, engine=None, scope=None) -> MagicMock:
            return clients[model or "default"]

        return patch("ai_api_unified_http.routes_v1.get_voice_client", side_effect=pick)

    def test_the_catalogue_lists_each_model_with_its_own_capabilities(
        self, client: TestClient
    ) -> None:
        with self._by_model(default=_client()):
            body = client.get("/v1/voices", headers=_auth()).json()
        assert body["model"] == "tts-1-hd"
        assert body["default_model"] == "tts-1-hd"
        assert body["model_selectable"] is True
        by_name = {m["name"]: m for m in body["models"]}
        assert list(by_name) == ["tts-1-hd", "gpt-4o-mini-tts"]
        assert by_name["tts-1-hd"]["is_default"] is True
        assert by_name["tts-1-hd"]["capabilities"]["supports_emotion_control"] is False
        assert by_name["gpt-4o-mini-tts"]["capabilities"]["supports_emotion_control"]
        assert by_name["gpt-4o-mini-tts"]["display_name"] == "GPT-4O-MINI-TTS"

    def test_a_named_model_is_described_and_the_default_still_named(
        self, client: TestClient
    ) -> None:
        mini = _client(model="gpt-4o-mini-tts", supports_emotion_control=True)
        with self._by_model(default=_client(), **{"gpt-4o-mini-tts": mini}) as pool:
            body = client.get(
                "/v1/voices?model=gpt-4o-mini-tts", headers=_auth()
            ).json()
        assert pool.call_args_list[0].args == ("gpt-4o-mini-tts",)
        assert body["model"] == "gpt-4o-mini-tts"
        assert body["default_model"] == "tts-1-hd"
        assert body["capabilities"]["supports_emotion_control"] is True

    def test_speech_speaks_with_the_named_model(self, client: TestClient) -> None:
        mini = _client(model="gpt-4o-mini-tts", supports_emotion_control=True)
        with self._by_model(default=_client(), **{"gpt-4o-mini-tts": mini}):
            response = client.post(
                "/v1/speech",
                json={
                    "text": "hi",
                    "model": "gpt-4o-mini-tts",
                    "emotion_prompt": "sound cheerful",
                },
                headers=_auth(),
            )
        assert response.status_code == 200, response.text
        assert response.json()["model"] == "gpt-4o-mini-tts"
        mini.text_to_voice_with_emotion_prompt.assert_called_once()

    def test_a_model_without_emotion_control_refuses_a_prompt(
        self, client: TestClient
    ) -> None:
        # The engine as a whole has a model that takes prompts; this one does
        # not, and it is this one that would speak.
        with self._by_model(default=_client()):
            response = client.post(
                "/v1/speech",
                json={"text": "hi", "emotion_prompt": "sound cheerful"},
                headers=_auth(),
            )
        assert response.status_code == 400
        assert "speech model tts-1-hd" in response.json()["detail"]

    def test_a_response_without_a_model_still_names_the_default(
        self, client: TestClient
    ) -> None:
        with self._by_model(default=_client()):
            response = client.post("/v1/speech", json={"text": "hi"}, headers=_auth())
        assert response.status_code == 200, response.text
        assert response.json()["model"] == "tts-1-hd"

    def test_an_engine_that_picks_its_own_model_says_so(
        self, client: TestClient
    ) -> None:
        # Azure lists its models but takes the model from the voice.
        azure = _client()
        azure.engine = "azure"
        with self._by_model(default=azure):
            body = client.get("/v1/voices", headers=_auth()).json()
        assert body["models"]
        assert body["model_selectable"] is False

    def test_a_voice_denied_when_it_is_used_is_a_403(self, client: TestClient) -> None:
        # Library 4.13.0 checks the allow/deny lists on every call too; on
        # azure a rule like azure:neural_hd refuses that family's voices.
        from ai_api_unified import AiModelDeniedError

        fake = _client()
        fake.text_to_voice.side_effect = AiModelDeniedError(
            "The voice model azure:neural_hd is denied by policy pattern "
            "'azure:neural_hd' (models.json allow/deny).",
            engine="azure",
            model="neural_hd",
            reason="denied",
        )
        with self._by_model(default=fake):
            response = client.post("/v1/speech", json={"text": "hi"}, headers=_auth())
        assert response.status_code == 403, response.text
        body = response.json()
        assert body["error"] == "model_denied"
        assert body["engine"] == "azure"
        assert "neural_hd" in body["detail"]
