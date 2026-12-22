"""The voice memory's settings and the trace it reports into; independent of the frontend."""

from __future__ import annotations

import os
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, SecretStr

# The memory's audio layer a session uses, as (emotion, voiceprint).
MemoryAudio = Literal["off", "emotion", "voiceprint", "both"]
MEMORY_AUDIO: dict[MemoryAudio, tuple[bool, bool]] = {
    "off": (False, False),
    "emotion": (True, False),
    "voiceprint": (False, True),
    "both": (True, True),
}
# Sent as the key when ``api_key_env`` is None, for gateways that need none.
NO_AUTH_API_KEY = "no-auth"


class MemoryConfig(BaseModel):
    """Long-term voice memory (VoiceMem); off by default since it needs the ``voice-mem`` extra."""

    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    # Relative to the working directory of the process; spaces live under ``<dir>/spaces``.
    dir: str = "data/voice_mem"
    space: str = "default"
    # The LLM that extracts facts when a turn is written; recall runs locally.
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-flash"
    # That LLM's key, written in the git-ignored interax.toml; empty means read api_key_env.
    api_key: SecretStr | None = None
    # Environment variable holding the key otherwise; None means the server needs no key.
    api_key_env: str | None = "DEEPSEEK_API_KEY"
    # Added to every extraction request; the default turns DeepSeek's thinking off, which
    # otherwise spends the small token budgets of VoiceMem's requests. {} sends nothing extra.
    llm_extra_body: dict[str, Any] = Field(
        default_factory=lambda: {"thinking": {"type": "disabled"}}
    )
    # A recall that takes longer is dropped and the turn is answered without memory.
    recall_timeout_s: float = 0.3
    top_k: int = 5
    # Audio layer (``voice-mem-audio`` extra): SenseVoice emotion and 3D-Speaker identity from
    # each written turn's audio. Either one also saves that audio in the space. These are the
    # default of a session's ``memory_audio`` choice; the models load once a session needs them.
    emotion: bool = False
    voiceprint: bool = False
    # False: a session can only turn off what ``emotion`` and ``voiceprint`` turn on.
    allow_client_audio: bool = True
    # Cosine similarity from which a turn's voice counts as an enrolled speaker.
    voiceprint_threshold: float = 0.5
    # ONNX Runtime provider of both audio models; "cuda" needs a CUDA build of sherpa-onnx.
    audio_device: Literal["cpu", "cuda"] = "cpu"

    @property
    def memory_audio(self) -> MemoryAudio:
        """``emotion`` and ``voiceprint`` as one :data:`MEMORY_AUDIO` choice."""
        return next(k for k, v in MEMORY_AUDIO.items() if v == (self.emotion, self.voiceprint))

    def resolve_api_key(self) -> str:
        """Return the key; raise ``ValueError`` naming both sources when neither has one."""
        if self.api_key is not None and self.api_key.get_secret_value():
            return self.api_key.get_secret_value()
        if self.api_key_env is None:
            return NO_AUTH_API_KEY
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ValueError(
                f"API key is missing: set api_key in interax.toml or {self.api_key_env}"
            )
        return key


class Trace(Protocol):
    """Where the memory reports its recalls and writes; the frontend's ``SessionTrace`` is one."""

    @property
    def turn(self) -> int | None: ...

    def record(
        self,
        track: str,
        kind: str,
        start: float | None = None,
        end: float | None = None,
        *,
        turn: int | None = ...,
        content: dict[str, Any] | None = None,
        **attrs: Any,
    ) -> object: ...


class NoTrace:
    """A trace that drops every event, for callers that keep none."""

    turn: int | None = None

    def record(self, track: str, kind: str, *args: Any, **kwargs: Any) -> None:
        pass
