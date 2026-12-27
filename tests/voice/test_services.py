from typing import Literal

import pytest

pytest.importorskip("pipecat")

from aiohttp import web
from aiohttp.test_utils import TestServer
from pipecat.frames.frames import (
    ErrorFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.services.deepseek.llm import DeepSeekLLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.tests.utils import run_test
from pipecat.transcriptions.language import Language
from pydantic import SecretStr

from interax_voice.live import OpenAILiveLLMService
from interax_voice.services import (
    NO_AUTH_API_KEY,
    DeepSeekLLMConfig,
    OpenAIASRConfig,
    OpenAILiveLLMConfig,
    OpenAILLMConfig,
    OpenAITTSConfig,
    Qwen3TTSConfig,
    QwenRealtimeASRConfig,
)
from interax_voice.stt import QwenRealtimeSTTService
from interax_voice.tts import OpenAICompatibleTTSService, QwenTTSService

KEY_ENV = "INTERAX_VOICE_TEST_SERVICE_KEY"


@pytest.fixture(autouse=True)
def service_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY_ENV, "test-key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-key")


def test_default_qwen_realtime_asr_uses_language_detection() -> None:
    config = QwenRealtimeASRConfig()
    assert config.health_url == "http://127.0.0.1:8000/health"
    service = config.build()
    assert isinstance(service, QwenRealtimeSTTService)
    assert service._url == "http://127.0.0.1:8000/v1/realtime/sessions"
    assert service._settings.language is None


@pytest.mark.parametrize(("page_language", "expected"), [("en", "English"), ("zh", "Chinese")])
def test_qwen_realtime_asr_uses_page_language(
    page_language: Literal["en", "zh"], expected: str
) -> None:
    service = QwenRealtimeASRConfig(language="Auto").build(page_language)

    assert isinstance(service, QwenRealtimeSTTService)
    assert service._settings.language == expected


async def test_openai_auto_asr_omits_language_on_the_wire() -> None:
    fields = []

    async def transcribe(request: web.Request) -> web.Response:
        fields.append(await request.post())
        return web.json_response({"text": "Hello 世界"})

    app = web.Application()
    app.router.add_post("/v1/audio/transcriptions", transcribe)
    async with TestServer(app) as server:
        service = OpenAIASRConfig(base_url=str(server.make_url("/v1")), model="asr").build()
        frames = [frame async for frame in service.run_stt(b"audio")]
    assert len(fields) == 1 and "language" not in fields[0]
    assert [frame.text for frame in frames if isinstance(frame, TranscriptionFrame)] == [
        "Hello 世界"
    ]


def test_openai_asr_builds_segmented_transcription_service() -> None:
    config = OpenAIASRConfig(
        base_url="http://127.0.0.1:8000/v1",
        model="qwen3-asr",
        language=Language.EN,
        api_key_env=KEY_ENV,
    )
    service = config.build()
    assert isinstance(service, OpenAISTTService)
    assert str(service._client.base_url) == "http://127.0.0.1:8000/v1/"
    assert service._client.api_key == "test-key"
    assert service._settings.model == "qwen3-asr"
    assert service._settings.language == Language.EN


def test_default_qwen3_tts_is_customvoice_with_builtin_vivian() -> None:
    service = Qwen3TTSConfig().build()
    assert isinstance(service, QwenTTSService)
    assert service._speech_url == "http://127.0.0.1:8006/v1/audio/speech"
    assert service._settings.model == "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    assert service._settings.voice == "Vivian"
    assert service._settings.language == "Auto"
    assert service._seed is None
    assert service._instructions == Qwen3TTSConfig().instructions
    assert service._instructions
    assert service._max_new_tokens == 600
    assert service._server_sample_rate == 24000
    assert service._max_pause_s == 0.25


def test_qwen3_tts_passes_server_sample_rate() -> None:
    service = Qwen3TTSConfig(sample_rate=16000, seed=7).build()
    assert isinstance(service, QwenTTSService)
    assert service._server_sample_rate == 16000
    assert service._seed == 7


def test_openai_tts_builds_service_for_any_voice() -> None:
    config = OpenAITTSConfig(
        base_url="http://127.0.0.1:8006/v1", model="qwen3-tts", voice="vivian", api_key_env=KEY_ENV
    )
    service = config.build()
    assert isinstance(service, OpenAICompatibleTTSService)
    assert str(service._client.base_url) == "http://127.0.0.1:8006/v1/"
    assert service._client.api_key == "test-key"
    assert service._settings.model == "qwen3-tts"
    assert service._settings.voice == "vivian"


def test_default_deepseek_llm_is_the_official_endpoint() -> None:
    service = DeepSeekLLMConfig().build("system prompt")
    assert isinstance(service, DeepSeekLLMService)
    assert str(service._client.base_url) == "https://api.deepseek.com"
    assert service._client.api_key == "deepseek-key"
    assert service._settings.model == "deepseek-flash"
    assert service._settings.system_instruction == "system prompt"
    assert isinstance(service._settings, DeepSeekLLMService.Settings)
    assert service._settings.thinking == DeepSeekLLMService.ThinkingConfig(type="disabled")


def test_openai_llm_builds_chat_service() -> None:
    config = OpenAILLMConfig(base_url="http://127.0.0.1:9000/v1", model="gpt", api_key_env=KEY_ENV)
    service = config.build("system prompt")
    assert type(service) is OpenAILLMService
    assert str(service._client.base_url) == "http://127.0.0.1:9000/v1/"
    assert service._client.api_key == "test-key"
    assert service._settings.model == "gpt"
    assert service._settings.system_instruction == "system prompt"


def test_openai_live_builds_responses_delegation_service() -> None:
    config = OpenAILiveLLMConfig(api_key_env=KEY_ENV, backend_agent="diagram")
    service = config.build("voice prompt")

    assert isinstance(service, OpenAILiveLLMService)
    assert service.api_key == "test-key"
    assert service._settings.model == "gpt-live-1.1"
    assert service.backend_agent == "diagram"
    assert service.backend_skill is None
    assert service.delegation_model == "gpt-6-luna"
    assert service.use_external_asr is True


def test_openai_providers_build_without_api_key() -> None:
    asr = OpenAIASRConfig(base_url="http://127.0.0.1:8000/v1", model="asr").build()
    tts = OpenAITTSConfig(base_url="http://127.0.0.1:8006/v1", model="tts", voice="v").build()
    llm = OpenAILLMConfig(base_url="http://127.0.0.1:9000/v1", model="llm").build("prompt")
    assert isinstance(asr, OpenAISTTService) and asr._client.api_key == NO_AUTH_API_KEY
    assert isinstance(tts, OpenAICompatibleTTSService) and tts._client.api_key == NO_AUTH_API_KEY
    assert isinstance(llm, OpenAILLMService) and llm._client.api_key == NO_AUTH_API_KEY


def test_missing_api_key_names_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(KEY_ENV)
    config = OpenAITTSConfig(base_url="http://h/v1", model="tts", voice="v", api_key_env=KEY_ENV)
    with pytest.raises(ValueError, match=f"api_key in interax.toml or {KEY_ENV}"):
        config.resolve_api_key()


def test_api_key_in_the_file_wins_over_the_variable_and_stays_hidden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(KEY_ENV, "env-key")
    config = OpenAILLMConfig(
        base_url="http://h/v1", model="m", api_key=SecretStr("file-key"), api_key_env=KEY_ENV
    )
    assert config.resolve_api_key() == "file-key"
    service = config.build("")
    assert isinstance(service, OpenAILLMService) and service._client.api_key == "file-key"
    assert "file-key" not in repr(config) and "file-key" not in str(config.model_dump())
    # An empty file key, as the example leaves it, falls back to the variable.
    empty = OpenAILLMConfig(
        base_url="http://h/v1", model="m", api_key=SecretStr(""), api_key_env=KEY_ENV
    )
    assert empty.resolve_api_key() == "env-key"


async def test_openai_tts_streams_pcm_for_a_non_openai_voice() -> None:
    pcm = b"\x10\x00\xf0\xff" * 6000  # half a second at 24 kHz
    bodies = []

    async def speech(request: web.Request) -> web.StreamResponse:
        bodies.append(await request.json())
        response = web.StreamResponse(headers={"Content-Type": "audio/pcm"})
        await response.prepare(request)
        await response.write(pcm)
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/audio/speech", speech)
    async with TestServer(app) as server:
        config = OpenAITTSConfig(
            base_url=str(server.make_url("/v1")), model="qwen3-tts", voice="vivian"
        )
        down, up = await run_test(
            config.build(),
            frames_to_send=[TTSSpeakFrame(text="你好")],
            pipeline_params=PipelineParams(audio_out_sample_rate=24000),
        )

    assert bodies == [
        {
            "input": "你好",
            "model": "qwen3-tts",
            "voice": "vivian",
            "response_format": "pcm",
            "speed": 1.0,
        }
    ]
    audio = [frame for frame in down if isinstance(frame, TTSAudioRawFrame)]
    assert audio and all(frame.sample_rate == 24000 for frame in audio)
    assert b"".join(frame.audio for frame in audio) == pcm
    assert not [frame for frame in up if isinstance(frame, ErrorFrame)]


async def test_openai_tts_yields_first_40ms_before_server_finishes() -> None:
    import asyncio
    from unittest.mock import AsyncMock

    from interax_voice.tts import OpenAICompatibleTTSService

    release = asyncio.Event()
    first = b"\x10\x00" * 960
    bodies = []

    async def speech(request: web.Request) -> web.StreamResponse:
        bodies.append(await request.json())
        response = web.StreamResponse(headers={"Content-Type": "audio/pcm"})
        await response.prepare(request)
        await response.write(first)
        await release.wait()
        await response.write(first)
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/audio/speech", speech)
    async with TestServer(app) as server:
        service = OpenAITTSConfig(
            base_url=str(server.make_url("/v1")), model="test", voice="default", speed=1.2
        ).build()
        assert isinstance(service, OpenAICompatibleTTSService)
        service._sample_rate = 24000
        service.start_tts_usage_metrics = AsyncMock()
        service.stop_ttfb_metrics = AsyncMock()
        stream = service.run_tts("Short reply.", "test-context")
        try:
            frame = await asyncio.wait_for(anext(stream), timeout=1)
            assert isinstance(frame, TTSAudioRawFrame) and frame.audio == first
            assert bodies[0]["speed"] == 1.2
        finally:
            release.set()
        rest = [frame async for frame in stream]
        assert (
            b"".join(frame.audio for frame in rest if isinstance(frame, TTSAudioRawFrame)) == first
        )
        await service._client.close()


@pytest.mark.parametrize("instructions", [None, "Speak calmly."])
def test_qwen3_tts_passes_style_instructions(instructions: str | None) -> None:
    service = Qwen3TTSConfig(instructions=instructions).build()
    assert isinstance(service, QwenTTSService)
    assert service._instructions == instructions
