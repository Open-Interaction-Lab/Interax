from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from interax_voice.backend.config import A2AConfig, AgentConfig  # noqa: F401
from interax_voice.search import SearchConfig
from interax_voice.services import (
    ASRConfig,
    DeepSeekLLMConfig,
    LLMConfig,
    OpenAILiveLLMConfig,
    Qwen3TTSConfig,
    QwenRealtimeASRConfig,
    TTSConfig,
)
from voice_intent.config import IntentConfig
from voice_mem.config import MemoryAudio, MemoryConfig

ENV_PREFIX = "INTERAX_VOICE"
SHARED_SECTIONS = {
    "default_provider",
    "providers",
    "agents",
    "capabilities",
    "server",
    "asr",
    "tts",
    "llm",
    "a2a",
    "turn",
    "log",
    "memory",
    "intent",
    "conversation",
    "recording",
    "search",
    "lecture",
}


class ServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    host: str = "0.0.0.0"
    port: int = 8081


# Turn settings a connection may override with query parameters of the same name.
TURN_TUNABLE: tuple[str, ...] = (
    "eot",
    "barge_in",
    "vad_start_secs",
    "vad_stop_secs",
    "voxturn_eot_threshold",
    "voxturn_recheck_s",
    "voxturn_incomplete_timeout_s",
    "voxturn_barge_interval_s",
    "voxturn_barge_threshold",
    "voxturn_barge_consecutive",
)


class TurnConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Silero VAD: speech this long starts an utterance, silence this long stops it.
    vad_start_secs: Annotated[float, Field(ge=0.05, le=1.0)] = 0.2
    vad_stop_secs: Annotated[float, Field(ge=0.05, le=2.0)] = 0.2
    # Chinese characters an interim transcript needs to interrupt the bot; 0 keeps VAD barge-in.
    interrupt_min_chars: int = 2
    # Longest silence waited out after SmartTurn calls the user's turn incomplete.
    incomplete_timeout_s: float = 1.2
    # Start the reply during that wait; it is kept only if the user does not go on speaking.
    speculative_reply: bool = True
    # SmartTurn probability from which an "incomplete" question (？ or 吗/呢/吧/嘛/呗) ends at
    # once instead of after the 0.7 s lexical hold; above 1 disables it.
    question_min_score: float = 0.3
    # Below this probability an "incomplete" lexically complete turn waits for the
    # incomplete_timeout_s cap instead of the 0.7 s hold; 0 disables it.
    lexical_hold_min_score: float = 0.05
    # End-of-turn scheme: SmartTurn plus the lexical rules above, or VoxTurn alone. VoxTurn's
    # weights are CC BY-NC 4.0 (non-commercial); commercial use needs smartturn / lexicon.
    eot: Literal["smartturn", "voxturn"] = "voxturn"
    # Barge-in gate while the bot speaks: word lists plus the char gate, or VoxTurn.
    barge_in: Literal["lexicon", "voxturn"] = "voxturn"
    # VoxTurn service (src/omni_serving, scripts/model-services/start-voxturn.sh).
    voxturn_url: str = "http://127.0.0.1:8007"
    # One call; a slower or failed call leaves that decision to the scheme's old counterpart.
    voxturn_timeout_s: float = 0.3
    voxturn_eot_threshold: Annotated[float, Field(ge=0.0, le=1.0)] = 0.8
    # Longest silence waited out after VoxTurn calls the turn incomplete.
    voxturn_incomplete_timeout_s: Annotated[float, Field(ge=0.2, le=10.0)] = 1.5
    # Meanwhile VoxTurn is asked again this often while the user stays silent; 0 turns it off.
    voxturn_recheck_s: Annotated[float, Field(ge=0.0, le=2.0)] = 0.1
    # While the bot speaks, the user's utterance is judged this often ...
    voxturn_barge_interval_s: Annotated[float, Field(ge=0.05, le=1.0)] = 0.1
    # ... and interrupts after this many consecutive interrupting answers.
    voxturn_barge_threshold: Annotated[float, Field(ge=0.0, le=1.0)] = 0.7
    voxturn_barge_consecutive: Annotated[int, Field(ge=1, le=10)] = 2

    @model_validator(mode="after")
    def check_barge_in_fallback(self) -> TurnConfig:
        if self.barge_in == "voxturn" and self.interrupt_min_chars < 1:
            raise ValueError(
                "barge_in = 'voxturn' falls back to the char gate, "
                "so interrupt_min_chars must be at least 1"
            )
        return self


class LogConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Relative to the working directory of the process.
    dir: str = "logs/interax_voice"
    level: Literal["TRACE", "DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class RecordingConfig(BaseModel):
    """Session recordings for review (``interax_voice.recording``): text, events and audio."""

    model_config = ConfigDict(extra="forbid")
    # The default of each session's ``record`` choice.
    enabled: bool = True
    # False: a session can opt out of recording but not opt in when ``enabled`` is false.
    allow_client_override: bool = True
    # Relative to the working directory of the process; one directory per day.
    dir: str = "data/recordings"
    # Day directories older than this are deleted at startup and then daily.
    retention_days: Annotated[int, Field(ge=1, le=3650)] = 31

    @property
    def record(self) -> Literal["on", "off"]:
        """``enabled`` as a session's ``record`` choice."""
        return "on" if self.enabled else "off"


class SessionOptions(BaseModel):
    """Per-connection choices outside ``[turn]``, set by query parameters of the same name."""

    model_config = ConfigDict(extra="forbid")
    memory_audio: MemoryAudio
    record: Literal["on", "off"]
    language: Literal["en", "zh"] = "en"


class ConversationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Relative to the working directory of the process; deleted records go to ``<dir>/trash``.
    dir: str = "data/conversations"
    # Past turns put back into the LLM context when a saved conversation resumes.
    seed_turns: int = 40
    # Each browser is given an identity in a cookie and sees, continues and deletes only the
    # conversations it started. Off: every visitor shares one history, as on a personal machine.
    per_visitor: bool = False


class VoiceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    server: ServerConfig = ServerConfig()
    asr: ASRConfig = QwenRealtimeASRConfig()
    tts: TTSConfig = Qwen3TTSConfig()
    llm: LLMConfig = DeepSeekLLMConfig()
    a2a: A2AConfig = A2AConfig()
    turn: TurnConfig = TurnConfig()
    log: LogConfig = LogConfig()
    memory: MemoryConfig = MemoryConfig()
    intent: IntentConfig = IntentConfig()
    conversation: ConversationConfig = ConversationConfig()
    recording: RecordingConfig = RecordingConfig()
    search: SearchConfig = SearchConfig()

    @model_validator(mode="after")
    def check_backend_agents(self) -> VoiceConfig:
        unknown_guidance = self.intent.agent_guidance.keys() - self.a2a.agents.keys()
        if unknown_guidance:
            raise ValueError(
                f"Intent guidance references unknown agents: {sorted(unknown_guidance)}"
            )
        if (
            isinstance(self.llm, OpenAILiveLLMConfig)
            and self.llm.backend_agent
            and self.llm.backend_agent not in self.a2a.agents
        ):
            raise ValueError(
                f"llm.backend_agent '{self.llm.backend_agent}' is not configured in a2a.agents"
            )
        if (
            isinstance(self.llm, OpenAILiveLLMConfig)
            and not self.llm.backend_agent
            and len(self.a2a.agents) == 1
        ):
            self.llm = self.llm.model_copy(update={"backend_agent": next(iter(self.a2a.agents))})
        return self


def load_config(
    path: Path | None = None,
    environ: dict[str, str] | None = None,
    *,
    config_type: type[VoiceConfig] = VoiceConfig,
) -> VoiceConfig:
    """Load ``interax.toml`` and apply ``INTERAX_VOICE_<SECTION>_<FIELD>`` overrides.

    Any field of the selected provider, and ``provider`` itself, can be overridden; a misspelt
    field is rejected rather than ignored.
    """
    env = os.environ if environ is None else environ
    path = path or Path(env.get(f"{ENV_PREFIX}_CONFIG", env.get("INTERAX_CONFIG", "interax.toml")))
    raw = tomllib.loads(path.read_text()) if path.exists() else {}
    data: dict[str, dict[str, object]] = {
        key: value
        for key, value in raw.items()
        if key in config_type.model_fields or key not in SHARED_SECTIONS
    }
    for key, value in env.items():
        if not key.startswith(f"{ENV_PREFIX}_") or key == f"{ENV_PREFIX}_CONFIG":
            continue
        section, _, name = key.removeprefix(f"{ENV_PREFIX}_").lower().partition("_")
        if section in config_type.model_fields:
            data.setdefault(section, {})[name] = value
    return config_type.model_validate(data)
