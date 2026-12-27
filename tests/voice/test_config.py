from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydantic import SecretStr

pytest.importorskip("pipecat")

from interax_live_lecture.config import VoiceConfig as LectureVoiceConfig

from interax_voice.config import TURN_TUNABLE, TurnConfig, VoiceConfig, load_config
from interax_voice.services import (
    DeepSeekLLMConfig,
    OpenAILiveLLMConfig,
    OpenAILLMConfig,
    OpenAITTSConfig,
    Qwen3TTSConfig,
    QwenRealtimeASRConfig,
)


def test_defaults_without_file(tmp_path: Path) -> None:
    config = load_config(tmp_path / "missing.toml", environ={})
    assert config.server.port == 8081
    assert config.asr == QwenRealtimeASRConfig()
    assert config.tts == Qwen3TTSConfig()
    assert config.llm == DeepSeekLLMConfig()
    assert config.log.dir == "logs/interax_voice"
    assert config.log.level == "INFO"


def test_log_environment_override(tmp_path: Path) -> None:
    environ = {"INTERAX_VOICE_LOG_LEVEL": "DEBUG", "INTERAX_VOICE_LOG_DIR": "/tmp/voice-logs"}
    config = load_config(tmp_path / "missing.toml", environ=environ)
    assert config.log.level == "DEBUG"
    assert config.log.dir == "/tmp/voice-logs"


def test_invalid_log_level_rejected(tmp_path: Path) -> None:
    path = tmp_path / "voice.toml"
    path.write_text('[log]\nlevel = "VERBOSE"\n')
    with pytest.raises(ValueError):
        load_config(path, environ={})


def test_file_then_environment_override(tmp_path: Path) -> None:
    path = tmp_path / "voice.toml"
    path.write_text('[tts]\nvoice = "serena"\nseed = 7\n')
    config = load_config(path, environ={"INTERAX_VOICE_TTS_SEED": "9"})
    assert isinstance(config.tts, Qwen3TTSConfig)
    assert config.tts.voice == "serena"
    assert config.tts.seed == 9


def test_tts_health_url_follows_base_url(tmp_path: Path) -> None:
    path = tmp_path / "voice.toml"
    path.write_text('[tts]\nbase_url = "http://tts.example:9000/"\n')
    assert load_config(path, environ={}).tts.health_url == "http://tts.example:9000/health"
    assert Qwen3TTSConfig().health_url == "http://127.0.0.1:8006/health"
    assert Qwen3TTSConfig(health_url=None).health_url is None


def test_turn_defaults_and_environment_override(tmp_path: Path) -> None:
    defaults = load_config(tmp_path / "missing.toml", environ={}).turn
    assert defaults.incomplete_timeout_s == 1.2
    assert defaults.speculative_reply is True
    assert defaults.question_min_score == 0.3
    assert defaults.lexical_hold_min_score == 0.05

    overridden = load_config(
        tmp_path / "missing.toml",
        environ={
            "INTERAX_VOICE_TURN_INCOMPLETE_TIMEOUT_S": "1.5",
            "INTERAX_VOICE_TURN_SPECULATIVE_REPLY": "false",
            "INTERAX_VOICE_TURN_QUESTION_MIN_SCORE": "1.1",
            "INTERAX_VOICE_TURN_LEXICAL_HOLD_MIN_SCORE": "0",
        },
    ).turn
    assert overridden.incomplete_timeout_s == 1.5
    assert overridden.speculative_reply is False
    assert overridden.question_min_score == 1.1
    assert overridden.lexical_hold_min_score == 0


def test_turn_schemes_default_to_voxturn_and_can_be_overridden(tmp_path: Path) -> None:
    defaults = load_config(tmp_path / "missing.toml", environ={}).turn
    assert (defaults.eot, defaults.barge_in) == ("voxturn", "voxturn")
    assert defaults.voxturn_url == "http://127.0.0.1:8007"
    assert defaults.voxturn_eot_threshold == 0.8
    assert defaults.voxturn_incomplete_timeout_s == 1.5
    assert defaults.voxturn_barge_threshold == 0.7
    assert defaults.voxturn_recheck_s == 0.1
    assert (defaults.vad_start_secs, defaults.vad_stop_secs) == (0.2, 0.2)
    assert defaults.voxturn_barge_consecutive == 2

    path = tmp_path / "voice.toml"
    path.write_text('[turn]\neot = "smartturn"\n')
    config = load_config(
        path,
        environ={
            "INTERAX_VOICE_TURN_BARGE_IN": "lexicon",
            "INTERAX_VOICE_TURN_VOXTURN_EOT_THRESHOLD": "0.6",
        },
    ).turn
    assert (config.eot, config.barge_in) == ("smartturn", "lexicon")
    assert config.voxturn_eot_threshold == 0.6


def test_unknown_turn_scheme_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="eot"):
        load_config(tmp_path / "missing.toml", environ={"INTERAX_VOICE_TURN_EOT": "foo"})


def test_voxturn_barge_in_needs_a_char_gate_to_fall_back_to(tmp_path: Path) -> None:
    environ = {
        "INTERAX_VOICE_TURN_BARGE_IN": "voxturn",
        "INTERAX_VOICE_TURN_INTERRUPT_MIN_CHARS": "0",
    }
    with pytest.raises(ValueError, match="interrupt_min_chars"):
        load_config(tmp_path / "missing.toml", environ=environ)


def test_example_file_is_valid() -> None:
    example = Path(__file__).parents[2] / "interax.example.toml"
    config = load_config(example, environ={}, config_type=LectureVoiceConfig)
    assert config.asr.health_url == "http://127.0.0.1:8000/health"
    assert isinstance(config.tts, Qwen3TTSConfig)
    assert config.tts.base_url == "http://127.0.0.1:8006"
    assert config.tts.model == "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    assert config.tts.voice == "Vivian"
    assert config.turn.voxturn_url == "http://127.0.0.1:8007"
    assert isinstance(config, LectureVoiceConfig)
    assert config.lecture.material_chars == 12000
    assert config.llm.provider == "deepseek"
    assert config.llm.model == "deepseek-flash"
    assert config.llm.api_key_env == "DEEPSEEK_API_KEY"
    assert not config.llm.api_key
    assert config.memory.api_key_env == "DEEPSEEK_API_KEY"
    assert config.turn.incomplete_timeout_s == 1.2
    assert config.turn.speculative_reply is True
    assert config.turn.question_min_score == 0.3
    assert config.turn.lexical_hold_min_score == 0.05
    assert (config.turn.eot, config.turn.barge_in) == ("voxturn", "voxturn")
    assert config.search.enabled is True


def test_unknown_field_rejected(tmp_path: Path) -> None:
    path = tmp_path / "voice.toml"
    path.write_text("[tts]\nvoices = 1\n")
    with pytest.raises(ValueError):
        load_config(path, environ={})


def test_missing_api_key_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    config = load_config(Path("/nonexistent.toml"), environ={})
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        config.llm.resolve_api_key()


def test_keys_written_in_voice_toml_are_used_without_the_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    path = tmp_path / "voice.toml"
    path.write_text(
        '[llm]\napi_key = "llm-file-key"\n\n[memory]\napi_key = "memory-file-key"\n',
        encoding="utf-8",
    )
    config = load_config(path, environ={})
    assert config.llm.resolve_api_key() == "llm-file-key"
    assert config.memory.resolve_api_key() == "memory-file-key"
    assert "file-key" not in repr(config)


def test_sections_without_provider_use_defaults(tmp_path: Path) -> None:
    path = tmp_path / "voice.toml"
    path.write_text('[asr]\nlanguage = "English"\n[tts]\nvoice = "serena"\n[llm]\nmodel = "m"\n')
    config = load_config(path, environ={})
    assert config.asr == QwenRealtimeASRConfig(language="English")
    assert config.tts == Qwen3TTSConfig(voice="serena")
    assert config.llm == DeepSeekLLMConfig(model="m")
    assert VoiceConfig.model_validate({"tts": {"voice": "x"}}).tts == Qwen3TTSConfig(voice="x")


def test_unknown_provider_lists_choices(tmp_path: Path) -> None:
    path = tmp_path / "voice.toml"
    path.write_text('[tts]\nprovider = "qwen_tts"\n')
    with pytest.raises(ValueError) as error:
        load_config(path, environ={})
    message = str(error.value)
    assert "tts" in message and "provider" in message and "qwen_tts" in message
    assert "'qwen3_tts', 'openai'" in message


def test_field_of_another_provider_rejected(tmp_path: Path) -> None:
    path = tmp_path / "voice.toml"
    path.write_text(
        '[tts]\nprovider = "openai"\nbase_url = "http://h/v1"\nmodel = "m"\nvoice = "v"\n'
        "max_pause_s = 0.5\n"
    )
    with pytest.raises(ValueError, match=r"tts\.openai\.max_pause_s\n  Extra inputs"):
        load_config(path, environ={})


def test_missing_required_provider_field_rejected(tmp_path: Path) -> None:
    path = tmp_path / "voice.toml"
    path.write_text('[llm]\nprovider = "openai"\nmodel = "m"\n')
    with pytest.raises(ValueError, match=r"llm\.openai\.base_url\n  Field required"):
        load_config(path, environ={})


def test_environment_switches_provider(tmp_path: Path) -> None:
    environ = {
        "INTERAX_VOICE_LLM_PROVIDER": "openai",
        "INTERAX_VOICE_LLM_BASE_URL": "http://127.0.0.1:9000/v1",
        "INTERAX_VOICE_LLM_MODEL": "gpt",
        "INTERAX_VOICE_LLM_API_KEY_ENV": "OPENAI_API_KEY",
    }
    config = load_config(tmp_path / "missing.toml", environ=environ)
    assert config.llm == OpenAILLMConfig(
        base_url="http://127.0.0.1:9000/v1", model="gpt", api_key_env="OPENAI_API_KEY"
    )
    assert config.tts == Qwen3TTSConfig()


@pytest.mark.parametrize("use_external_asr", [True, False])
def test_openai_live_provider_is_selected_explicitly(
    tmp_path: Path, use_external_asr: bool
) -> None:
    path = tmp_path / "voice.toml"
    path.write_text(
        '[llm]\nprovider = "openai_live"\nmodel = "gpt-live-1.1"\n'
        'api_key = "live-key"\nbackend_agent = "interax"\n'
        f"use_external_asr = {str(use_external_asr).lower()}\n"
        "[a2a.agents.interax]\n"
    )

    config = load_config(path, environ={})

    assert config.llm == OpenAILiveLLMConfig(
        model="gpt-live-1.1",
        api_key=SecretStr("live-key"),
        backend_agent="interax",
        use_external_asr=use_external_asr,
    )


def test_openai_live_requires_a_configured_backend_agent(tmp_path: Path) -> None:
    path = tmp_path / "voice.toml"
    path.write_text(
        '[llm]\nprovider = "openai_live"\nbackend_agent = "missing"\n'
        '[a2a.agents.interax]\nurl = "http://127.0.0.1:8766"\n'
    )

    with pytest.raises(ValueError, match="llm.backend_agent 'missing'"):
        load_config(path, environ={})


def test_openai_live_uses_the_only_configured_agent_as_its_preference(tmp_path: Path) -> None:
    path = tmp_path / "voice.toml"
    path.write_text('[llm]\nprovider = "openai_live"\n[a2a.agents.diagram]\n')

    config = load_config(path, environ={})

    assert isinstance(config.llm, OpenAILiveLLMConfig)
    assert config.llm.backend_agent == "diagram"


def test_environment_overrides_provider_specific_field(tmp_path: Path) -> None:
    config = load_config(tmp_path / "missing.toml", environ={"INTERAX_VOICE_TTS_SEED": "7"})
    assert config.tts == Qwen3TTSConfig(seed=7)
    environ = {
        "INTERAX_VOICE_TTS_PROVIDER": "openai",
        "INTERAX_VOICE_TTS_BASE_URL": "http://127.0.0.1:8006/v1",
        "INTERAX_VOICE_TTS_MODEL": "tts",
        "INTERAX_VOICE_TTS_VOICE": "vivian",
    }
    config = load_config(tmp_path / "missing.toml", environ=environ)
    assert config.tts == OpenAITTSConfig(
        base_url="http://127.0.0.1:8006/v1", model="tts", voice="vivian"
    )


def test_misspelt_environment_field_rejected(tmp_path: Path) -> None:
    environ = {"INTERAX_VOICE_TTS_SEEDS": "7", "INTERAX_VOICE_OTHER_THING": "ignored"}
    with pytest.raises(ValueError, match=r"tts\.qwen3_tts\.seeds"):
        load_config(tmp_path / "missing.toml", environ=environ)


@pytest.mark.parametrize(
    ("filename", "heading"),
    [("README.md", "## Model providers"), ("README.zh-CN.md", "## 模型服务")],
)
def test_readme_provider_examples_load(tmp_path: Path, filename: str, heading: str) -> None:
    readme = (Path(__file__).parents[2] / "src/interax_voice" / filename).read_text()
    section = readme.split(heading, 1)[1].split("\n## ", 1)[0]
    examples = re.findall(r"```toml\n(.*?)```", section, flags=re.DOTALL)
    configs = []
    for index, example in enumerate(examples):
        path = tmp_path / f"example{index}.toml"
        path.write_text(example)
        configs.append(load_config(path, environ={}))

    assert [(c.asr.provider, c.tts.provider, c.llm.provider) for c in configs] == [
        ("qwen_realtime", "qwen3_tts", "openai"),
        ("qwen_realtime", "qwen3_tts", "openai_live"),
        ("qwen_realtime", "qwen3_tts", "deepseek"),
        ("openai", "openai", "deepseek"),
        ("qwen_realtime", "qwen3_tts", "deepseek"),
    ]
    assert configs[1].llm.model == "gpt-live-1.1"
    assert configs[2].asr == QwenRealtimeASRConfig()
    assert configs[2].tts == Qwen3TTSConfig()
    assert configs[4] == load_config(tmp_path / "missing.toml", environ={})


def test_memory_defaults_and_environment_override(tmp_path: Path) -> None:
    defaults = load_config(tmp_path / "missing.toml", environ={}).memory
    assert defaults.enabled is False
    assert defaults.dir == "data/voice_mem"
    assert defaults.space == "default"
    assert defaults.recall_timeout_s == 0.3
    assert (defaults.llm_base_url, defaults.llm_model, defaults.api_key_env) == (
        "https://api.deepseek.com",
        "deepseek-flash",
        "DEEPSEEK_API_KEY",
    )
    assert defaults.llm_extra_body == {"thinking": {"type": "disabled"}}
    path = tmp_path / "voice.toml"
    path.write_text("[memory]\nllm_extra_body = {}\n")
    assert load_config(path, environ={}).memory.llm_extra_body == {}

    overridden = load_config(
        tmp_path / "missing.toml",
        environ={
            "INTERAX_VOICE_MEMORY_ENABLED": "true",
            "INTERAX_VOICE_MEMORY_RECALL_TIMEOUT_S": "0.5",
        },
    ).memory
    assert overridden.enabled is True
    assert overridden.recall_timeout_s == 0.5


def test_unknown_memory_field_rejected(tmp_path: Path) -> None:
    path = tmp_path / "voice.toml"
    path.write_text("[memory]\nenable = true\n")
    with pytest.raises(ValueError, match="enable"):
        load_config(path, environ={})


def test_conversation_defaults_and_environment_override(tmp_path: Path) -> None:
    defaults = load_config(tmp_path / "missing.toml", environ={}).conversation
    assert defaults.dir == "data/conversations"
    assert defaults.seed_turns == 40

    overridden = load_config(
        tmp_path / "missing.toml",
        environ={"INTERAX_VOICE_CONVERSATION_SEED_TURNS": "12"},
    ).conversation
    assert overridden.seed_turns == 12


def test_recording_defaults_and_environment_override(tmp_path: Path) -> None:
    defaults = load_config(tmp_path / "missing.toml", environ={}).recording
    assert (defaults.enabled, defaults.dir, defaults.retention_days) == (
        True,
        "data/recordings",
        31,
    )
    assert defaults.record == "on"

    overridden = load_config(
        tmp_path / "missing.toml",
        environ={"INTERAX_VOICE_RECORDING_ENABLED": "false"},
    ).recording
    assert overridden.record == "off"


def test_search_defaults_and_environment_override(tmp_path: Path) -> None:
    defaults = load_config(tmp_path / "missing.toml", environ={}).search
    assert (defaults.enabled, defaults.base_url, defaults.count, defaults.timeout_s) == (
        True,
        "https://api.deepseek.com",
        5,
        3.0,
    )
    assert (defaults.api_key, defaults.api_key_env) == (None, None)
    overridden = load_config(
        tmp_path / "missing.toml",
        environ={"INTERAX_VOICE_SEARCH_ENABLED": "false", "INTERAX_VOICE_SEARCH_COUNT": "8"},
    ).search
    assert (overridden.enabled, overridden.count) == (False, 8)


@pytest.mark.parametrize(("field", "value"), [("count", "0"), ("count", "11"), ("timeout_s", "0")])
def test_search_settings_out_of_range_are_rejected(tmp_path: Path, field: str, value: str) -> None:
    with pytest.raises(ValueError, match=field):
        load_config(
            tmp_path / "missing.toml", environ={f"INTERAX_VOICE_SEARCH_{field.upper()}": value}
        )


def test_search_uses_the_llm_key_unless_it_has_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("SEARCH_TEST_KEY", "search-env-key")
    path = tmp_path / "voice.toml"
    path.write_text('[llm]\napi_key = "llm-file-key"\n', encoding="utf-8")
    config = load_config(path, environ={})
    assert config.search.resolve_key(config.llm) == "llm-file-key"

    path.write_text(
        '[llm]\napi_key = "llm-file-key"\n\n[search]\napi_key_env = "SEARCH_TEST_KEY"\n',
        encoding="utf-8",
    )
    config = load_config(path, environ={})
    assert config.search.resolve_key(config.llm) == "search-env-key"

    # No key anywhere, or an LLM server that needs none: no search.
    config = load_config(tmp_path / "missing.toml", environ={})
    assert config.search.resolve_key(config.llm) is None
    assert config.search.resolve_key(OpenAILLMConfig(base_url="http://local", model="m")) is None
    # Nor is another provider's key sent to DeepSeek.
    gateway = OpenAILLMConfig(base_url="https://gateway.example.com/v1", model="m", api_key_env="X")
    monkeypatch.setenv("X", "gateway-key")
    assert config.search.resolve_key(gateway) is None


@pytest.mark.parametrize("days", ["0", "3651"])
def test_recording_retention_out_of_range_is_rejected(tmp_path: Path, days: str) -> None:
    with pytest.raises(ValueError, match="retention_days"):
        load_config(
            tmp_path / "missing.toml", environ={"INTERAX_VOICE_RECORDING_RETENTION_DAYS": days}
        )


def test_unknown_conversation_field_rejected(tmp_path: Path) -> None:
    path = tmp_path / "voice.toml"
    path.write_text("[conversation]\nseed_messages = 40\n")
    with pytest.raises(ValueError, match="seed_messages"):
        load_config(path, environ={})


@pytest.mark.parametrize(
    "field, value",
    [
        ("vad_stop_secs", "0"),
        ("vad_start_secs", "5"),
        ("voxturn_eot_threshold", "1.5"),
        ("voxturn_incomplete_timeout_s", "0.1"),
        ("voxturn_barge_consecutive", "0"),
    ],
)
def test_turn_settings_out_of_range_are_rejected(tmp_path: Path, field: str, value: str) -> None:
    with pytest.raises(ValueError, match=field):
        load_config(
            tmp_path / "missing.toml", environ={f"INTERAX_VOICE_TURN_{field.upper()}": value}
        )


def test_page_turn_settings_match_turn_config() -> None:
    source = (Path(__file__).parents[2] / "src/interax_voice/web/src/turn-settings.ts").read_text()
    page = {
        key: (float(low), float(high))
        for key, low, high in re.findall(
            r'\{ key: "(\w+)", label: "[^"]*", min: ([\d.]+), max: ([\d.]+),', source
        )
    }
    schema = TurnConfig.model_json_schema()["properties"]
    assert set(page) == set(TURN_TUNABLE) - {"eot", "barge_in"}
    assert page == {key: (schema[key]["minimum"], schema[key]["maximum"]) for key in page}


def test_removed_native_backend_configuration_is_rejected(tmp_path: Path) -> None:
    from pydantic import ValidationError

    path = tmp_path / "voice.toml"
    path.write_text('[interax]\nbase_url = "http://127.0.0.1:8765"\n')
    with pytest.raises(ValidationError, match="interax"):
        load_config(path, environ={})


def test_example_config_uses_a2a_only() -> None:
    path = Path(__file__).parents[2] / "interax.example.toml"
    config = load_config(path, environ={})
    assert config.a2a.agents["interax"].url == "http://127.0.0.1:8766"
    assert "interax" not in config.model_dump()


@pytest.mark.parametrize("language", ["auto", "AUTO", "", "English", "Chinese"])
def test_qwen_asr_language_hint_can_be_disabled(tmp_path: Path, language: str) -> None:
    path = tmp_path / "voice.toml"
    path.write_text('[asr]\nlanguage = "Chinese"\n')
    config = load_config(path, environ={"INTERAX_VOICE_ASR_LANGUAGE": language})
    assert isinstance(config.asr, QwenRealtimeASRConfig)
    assert config.asr.language == (language if language in ("English", "Chinese") else None)


def test_voice_api_presets_validate_without_local_gpu_or_memory() -> None:
    presets_dir = Path(__file__).parents[2] / "config/presets"

    bailian = load_config(presets_dir / "voice-api-bailian.toml", environ={})
    assert bailian.asr.provider == "bailian"
    assert bailian.tts.provider == "bailian"
    assert bailian.llm.provider == "deepseek"
    assert bailian.turn.eot == "smartturn"
    assert bailian.turn.barge_in == "lexicon"
    assert bailian.memory.enabled is False

    live = load_config(presets_dir / "voice-api-openai-live.toml", environ={})
    assert isinstance(live.llm, OpenAILiveLLMConfig)
    assert live.llm.use_external_asr is False
    assert live.turn.eot == "smartturn"
    assert live.turn.barge_in == "lexicon"
    assert live.memory.enabled is False
