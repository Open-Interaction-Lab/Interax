from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("pipecat")

from interax_live_lecture.config import VoiceConfig as LectureConfig

from interax_voice.config import load_config as load_voice
from scripts import configure

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/configure.py"


@pytest.mark.parametrize("preset", ["cloud-bailian", "openai-live", "local-gpu"])
@pytest.mark.parametrize("lecture", [False, True])
def test_presets_load_with_voice_and_lecture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preset: str, lecture: bool
) -> None:
    output = tmp_path / "settings.toml"
    args = [str(SCRIPT), "--preset", preset, "--output", str(output), "--validate"]
    if lecture:
        args.extend(
            [
                "--live-lecture",
                "--no-recording",
                "--host",
                "0.0.0.0",
                "--deepseek-key-env",
                "WORK_KEY",
                "--bailian-key-env",
                "SPEECH_KEY",
                "--openai-key-env",
                "LIVE_KEY",
            ]
        )
    monkeypatch.setenv("WORK_KEY", "never-serialize-this")
    monkeypatch.setattr(sys, "argv", args)
    configure.main()
    text = output.read_text()
    assert "never-serialize-this" not in text and "api_key =" not in text
    voice = load_voice(output, environ={})
    deepseek = "WORK_KEY" if lecture else "DEEPSEEK_API_KEY"
    assert voice.memory.enabled and voice.memory.api_key_env == deepseek
    assert voice.a2a.agents["interax"].url == "http://127.0.0.1:8766"
    assert voice.server.host == ("0.0.0.0" if lecture else "127.0.0.1")
    assert voice.recording.enabled is not lecture
    assert voice.recording.allow_client_override is not lecture
    if lecture:
        app = load_voice(output, environ={}, config_type=LectureConfig)
        assert isinstance(app, LectureConfig)
        assert app.lecture.narration
        (course,) = app.lecture.courses
        assert (course.id, course.title) == ("cs1501", "C++ Programming")
        assert app.lecture.clips is not None
        assert app.lecture.clips == Path("examples/live-lecture/skills/live-lecture/clips")
        assert (SCRIPT.parents[1] / app.lecture.clips / "index.json").is_file()
    else:
        assert "[lecture]" not in text

    if preset == "openai-live":
        assert voice.llm.provider == "openai_live"
        assert voice.llm.api_key_env == ("LIVE_KEY" if lecture else "OPENAI_API_KEY")
        assert not voice.llm.use_external_asr and voice.llm.backend_agent == "interax"
        assert "[asr]" not in text and "[turn]" not in text
        if lecture:
            assert voice.tts.provider == "openai"
            assert voice.tts.api_key_env == voice.llm.api_key_env
        else:
            assert "[tts]" not in text
        return

    assert voice.llm.provider == "deepseek" and voice.llm.api_key_env == deepseek
    if preset == "cloud-bailian":
        assert voice.asr.provider == "bailian"
        assert voice.tts.provider == "bailian"
        assert voice.asr.model_dump()["language"] is None
        assert voice.tts.language == "Auto"
        assert (
            voice.asr.api_key_env
            == voice.tts.api_key_env
            == ("SPEECH_KEY" if lecture else "DASHSCOPE_API_KEY")
        )
        assert voice.asr.protocol == voice.tts.protocol == "inference"
        assert voice.asr.model == "paraformer-realtime-v2"
        assert (voice.tts.model, voice.tts.voice) == ("cosyvoice-v3-flash", "longanyang")
        assert (voice.turn.eot, voice.turn.barge_in) == ("smartturn", "lexicon")
    else:
        assert voice.asr.provider == "qwen_realtime"
        assert voice.asr.url == "http://127.0.0.1:8000/v1/realtime/sessions"
        assert voice.tts.provider == "qwen3_tts"
        assert voice.tts.base_url == "http://127.0.0.1:8006"
        assert voice.tts.model.endswith("CustomVoice") and voice.tts.voice == "Vivian"
        assert voice.turn.eot == voice.turn.barge_in == "voxturn"
        assert voice.turn.voxturn_url == "http://127.0.0.1:8007"


def test_automatic_validation_and_memory_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "config.toml"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--preset",
            "cloud-bailian",
            "--output",
            str(output),
            "--no-memory",
        ],
    )
    configure.main()
    assert not load_voice(output, environ={}).memory.enabled
    original = output.read_text()
    sys.argv.append("--force")
    invalid = original.replace("[tts]", "[tts]\nunknown = true")
    monkeypatch.setattr(configure, "render", Mock(return_value=invalid))
    with pytest.raises(SystemExit):
        configure.main()
    assert output.read_text() == original
    assert not list(tmp_path.glob("*.bak.*"))
