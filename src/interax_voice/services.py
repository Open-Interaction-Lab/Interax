"""Selectable ASR, TTS and LLM providers: one config class per provider, each building its service.

To add a provider, define a config class with a unique ``provider`` literal and a ``build()``
method, then add it, tagged with that name, to the union of its category.
"""

from __future__ import annotations

import os
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pipecat.services.deepseek.llm import DeepSeekLLMService
from pipecat.services.llm_service import LLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language
from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    SecretStr,
    Tag,
    field_validator,
    model_validator,
)

from interax_voice.bailian import BailianSTTService, BailianTTSService, SpeechProtocol
from interax_voice.live import OpenAILiveLLMService
from interax_voice.stt import OpenAICompatibleSTTService, QwenRealtimeSTTService
from interax_voice.tts import OpenAICompatibleTTSService, QwenTTSService

# AsyncOpenAI rejects an empty key; servers without authentication ignore this one.
NO_AUTH_API_KEY = "no-auth"


def provider_discriminator(default: str) -> Discriminator:
    """Select a union member by ``provider``, falling back to ``default`` when it is omitted."""

    def provider(value: Any) -> str | None:
        if isinstance(value, dict):
            return value.get("provider", default)
        return value.provider

    return Discriminator(provider)


class ApiKeyConfig(BaseModel):
    """A service keyed by ``api_key`` from the config file, else the ``api_key_env`` variable."""

    model_config = ConfigDict(extra="forbid")
    # Written in the git-ignored interax.toml; empty means read api_key_env instead.
    api_key: SecretStr | None = None
    # None (with no api_key) means the server needs no key.
    api_key_env: str | None = None

    def resolve_api_key(self) -> str:
        """Return the key; raise ``ValueError`` naming both sources when neither has one."""
        if self.api_key is not None and self.api_key.get_secret_value().strip():
            return self.api_key.get_secret_value()
        if self.api_key_env is None:
            return NO_AUTH_API_KEY
        key = os.environ.get(self.api_key_env)
        if not key or not key.strip():
            raise ValueError(
                f"API key is missing: set api_key in interax.toml or {self.api_key_env}"
            )
        return key


class QwenRealtimeASRConfig(BaseModel):
    """Qwen3-ASR over SGLang-Omni realtime transcription, with interim results."""

    model_config = ConfigDict(extra="forbid")
    provider: Literal["qwen_realtime"] = "qwen_realtime"
    url: str = "http://127.0.0.1:8000/v1/realtime/sessions"
    health_url: str | None = "http://127.0.0.1:8000/health"
    language: str | None = None

    @field_validator("language")
    @classmethod
    def normalize_language(cls, language: str | None) -> str | None:
        return None if language is None or language.strip().lower() in ("", "auto") else language

    def build(self, page_language: Literal["en", "zh"] | None = None) -> STTService:
        language = self.language
        if page_language:
            language = {"en": "English", "zh": "Chinese"}[page_language]
        return QwenRealtimeSTTService(url=self.url, language=language)


class OpenAIASRConfig(ApiKeyConfig):
    """``/v1/audio/transcriptions``; one request per VAD segment, so no interim results."""

    provider: Literal["openai"] = "openai"
    base_url: str
    model: str
    language: Language | None = None
    health_url: str | None = None

    def build(self, page_language: Literal["en", "zh"] | None = None) -> STTService:
        language = Language(page_language) if page_language else self.language
        return OpenAICompatibleSTTService(
            api_key=self.resolve_api_key(),
            base_url=self.base_url,
            settings=OpenAICompatibleSTTService.Settings(model=self.model, language=language),
        )


class Qwen3TTSConfig(BaseModel):
    """Qwen3-TTS over SGLang-Omni ``/v1/audio/speech``, streamed as PCM."""

    model_config = ConfigDict(extra="forbid")
    provider: Literal["qwen3_tts"] = "qwen3_tts"
    base_url: str = "http://127.0.0.1:8006"
    model: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    voice: str = "Vivian"
    instructions: str | None = (
        "Speak like a calm, natural personal assistant in a neutral conversational tone, "
        "with a steady pace, consistent pitch and volume, and gentle natural pauses. "
        "Keep the same delivery across sentences. Avoid dramatic or exaggerated emotion."
    )
    language: str = "Auto"
    # A fixed seed makes an occasional bad sample (runaway preamble) repeat on every request.
    seed: int | None = None
    # Qwen3-TTS emits 12 codec tokens per second of audio; 600 caps one request near 50 s.
    max_new_tokens: int = 600
    # Rate of the PCM the server streams; the service resamples it to the pipeline rate.
    sample_rate: int = 24000
    # Longest pause kept inside one utterance; Qwen3-TTS pauses 0.4-1.3 s at commas.
    max_pause_s: float | None = 0.25
    # Silence kept before the first word of a sentence, within max_pause_s.
    max_leading_pause_s: float | None = 0.1
    # Unset means ``<base_url>/health``.
    health_url: str | None = None

    @model_validator(mode="after")
    def default_health_url(self) -> Qwen3TTSConfig:
        if "health_url" not in self.model_fields_set:
            self.health_url = f"{self.base_url.rstrip('/')}/health"
        return self

    def build(self) -> TTSService:
        return QwenTTSService(
            base_url=self.base_url,
            model=self.model,
            voice=self.voice,
            language=self.language,
            instructions=self.instructions,
            seed=self.seed,
            max_new_tokens=self.max_new_tokens,
            server_sample_rate=self.sample_rate,
            max_pause_s=self.max_pause_s,
            max_leading_pause_s=self.max_leading_pause_s,
        )


class OpenAITTSConfig(ApiKeyConfig):
    """``/v1/audio/speech`` returning 24 kHz PCM, the pipeline output rate."""

    provider: Literal["openai"] = "openai"
    base_url: str
    model: str
    voice: str
    health_url: str | None = None
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    stream_chunk_ms: int = Field(default=40, ge=10, le=500)

    def build(self) -> TTSService:
        return OpenAICompatibleTTSService(
            api_key=self.resolve_api_key(),
            base_url=self.base_url,
            settings=OpenAITTSService.Settings(
                model=self.model, voice=self.voice, speed=self.speed
            ),
            stream_chunk_ms=self.stream_chunk_ms,
        )


class BailianSpeechConfig(ApiKeyConfig):
    """Server-side credentials and transport settings for streaming speech."""

    provider: Literal["bailian"] = "bailian"
    api_key_env: str | None = "DASHSCOPE_API_KEY"
    protocol: SpeechProtocol = "realtime"
    url: str = ""
    model: str = Field(min_length=1)
    timeout: float = Field(default=30, gt=0, le=300)
    health_url: str | None = None

    def resolve_api_key(self) -> str:
        # Unlike a local OpenAI-compatible server, Bailian always requires authentication.
        if not self.api_key_env and not (self.api_key and self.api_key.get_secret_value().strip()):
            raise ValueError("Bailian requires api_key or api_key_env")
        return super().resolve_api_key()

    @model_validator(mode="after")
    def validate_transport(self) -> BailianSpeechConfig:
        if not self.url:
            self.url = f"wss://dashscope.aliyuncs.com/api-ws/v1/{self.protocol}"
        endpoint = urlsplit(self.url)
        if endpoint.scheme not in {"ws", "wss"} or not endpoint.hostname:
            raise ValueError("Bailian url must be a WebSocket endpoint")
        if endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
            raise ValueError("Bailian url must omit credentials, query and fragment")
        if endpoint.scheme == "ws" and endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Bailian remote endpoints require wss")
        return self


class BailianASRConfig(BailianSpeechConfig):
    """Streaming Qwen Realtime and DashScope ASR task protocols."""

    model: str = "qwen3-asr-flash-realtime"
    language: Language | None = None
    sample_rate: Literal[8000, 16000] = 16000

    @model_validator(mode="after")
    def validate_audio(self) -> BailianASRConfig:
        if self.protocol == "realtime" and self.sample_rate != 16000:
            raise ValueError("Realtime ASR requires 16000 Hz PCM")
        if self.protocol == "realtime" and "realtime" not in self.model:
            raise ValueError("Choose a realtime ASR model for the realtime protocol")
        return self

    def build(self, page_language: Literal["en", "zh"] | None = None) -> BailianSTTService:
        language = Language(page_language) if page_language else self.language
        return BailianSTTService(
            url=self.url,
            api_key=self.resolve_api_key(),
            protocol=self.protocol,
            model=self.model,
            language=language,
            sample_rate=self.sample_rate,
            timeout=self.timeout,
        )


class BailianTTSConfig(BailianSpeechConfig):
    """Streaming Qwen Realtime, CosyVoice, Qwen Audio and Sambert synthesis."""

    model: str = "qwen3-tts-flash-realtime"
    voice: str = "Cherry"
    language: str = "Auto"
    sample_rate: Literal[8000, 16000, 22050, 24000, 44100, 48000] = 24000

    @model_validator(mode="after")
    def validate_audio(self) -> BailianTTSConfig:
        if not self.model.startswith("sambert-") and not self.voice.strip():
            raise ValueError("Bailian TTS requires a voice supported by the model")
        if self.protocol == "realtime" and "realtime" not in self.model:
            raise ValueError("Choose a realtime TTS model for the realtime protocol")
        return self

    def build(self) -> BailianTTSService:
        return BailianTTSService(
            url=self.url,
            api_key=self.resolve_api_key(),
            protocol=self.protocol,
            model=self.model,
            voice=self.voice,
            language=self.language,
            sample_rate=self.sample_rate,
            timeout=self.timeout,
        )


class DeepSeekLLMConfig(ApiKeyConfig):
    """DeepSeek chat completions with thinking disabled; developer messages become user ones."""

    provider: Literal["deepseek"] = "deepseek"
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-flash"
    api_key_env: str | None = "DEEPSEEK_API_KEY"
    health_url: str | None = None

    def build(self, system_instruction: str) -> LLMService[Any]:
        return DeepSeekLLMService(
            api_key=self.resolve_api_key(),
            base_url=self.base_url,
            settings=DeepSeekLLMService.Settings(
                model=self.model,
                system_instruction=system_instruction,
                thinking=DeepSeekLLMService.ThinkingConfig(type="disabled"),
            ),
        )


class OpenAILLMConfig(ApiKeyConfig):
    """Any OpenAI-compatible chat completions endpoint; it must support function calling."""

    provider: Literal["openai"] = "openai"
    base_url: str
    model: str
    health_url: str | None = None

    def build(self, system_instruction: str) -> LLMService[Any]:
        return OpenAILLMService(
            api_key=self.resolve_api_key(),
            base_url=self.base_url,
            settings=OpenAILLMService.Settings(
                model=self.model, system_instruction=system_instruction
            ),
        )


class AudioDuplexLLMConfig(ApiKeyConfig):
    """Shared marker for providers that consume and generate audio in one model session."""

    model: str
    health_url: str | None = None


class OpenAILiveLLMConfig(AudioDuplexLLMConfig):
    """OpenAI GPT-Live speech-to-speech with structured Responses delegation."""

    provider: Literal["openai_live"] = "openai_live"
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-live-1.1"
    voice: str = "marin"
    backend_agent: str = ""
    backend_skill: str | None = None
    delegation_model: str = "gpt-6-luna"
    use_external_asr: bool = True
    api_key_env: str | None = "OPENAI_API_KEY"

    def build(self, system_instruction: str) -> LLMService[Any]:
        return OpenAILiveLLMService(
            api_key=self.resolve_api_key(),
            base_url=self.base_url,
            model=self.model,
            voice=self.voice,
            backend_agent=self.backend_agent,
            backend_skill=self.backend_skill,
            delegation_model=self.delegation_model,
            use_external_asr=self.use_external_asr,
            system_instruction=system_instruction,
        )


ASRConfig = Annotated[
    Annotated[QwenRealtimeASRConfig, Tag("qwen_realtime")]
    | Annotated[OpenAIASRConfig, Tag("openai")]
    | Annotated[BailianASRConfig, Tag("bailian")],
    provider_discriminator("qwen_realtime"),
]
TTSConfig = Annotated[
    Annotated[Qwen3TTSConfig, Tag("qwen3_tts")]
    | Annotated[OpenAITTSConfig, Tag("openai")]
    | Annotated[BailianTTSConfig, Tag("bailian")],
    provider_discriminator("qwen3_tts"),
]
LLMConfig = Annotated[
    Annotated[DeepSeekLLMConfig, Tag("deepseek")]
    | Annotated[OpenAILLMConfig, Tag("openai")]
    | Annotated[OpenAILiveLLMConfig, Tag("openai_live")],
    provider_discriminator("deepseek"),
]
