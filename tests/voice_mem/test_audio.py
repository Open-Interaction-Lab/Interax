import pytest

pytest.importorskip("pipecat")
pytest.importorskip("sentence_transformers")

# First: the vendored store turns mem0 telemetry off before mem0 is imported.
from voice_mem.store import E5_REPO, MemoryStore

pytest.importorskip("mem0")

import asyncio
import sys
import threading
import wave
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from loguru import logger
from pipecat.frames.frames import (
    InputAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from voicemem.utils.common.voice_input import emotion_to_affect

from tests.voice.fakes import closed_port_url
from voice_mem.audio import (
    AFFECT_LABELS,
    BYTES_PER_SECOND,
    EMOTIONS,
    PRE_ROLL_BYTES,
    SENSEVOICE_REPO,
    SPEAKER_MODEL,
    SPEAKER_REPO,
    AudioLayer,
    TurnAudio,
    fact_audio,
)
from voice_mem.config import MemoryConfig

# Test recordings in the models' HF repos: one speaker, and four speakers taking turns.
ONE_SPEAKER = (SENSEVOICE_REPO, "test_wavs/zh.wav")
FOUR_SPEAKERS = (SPEAKER_REPO, "0-four-speakers-zh.wav")


@pytest.fixture
def log_lines() -> Iterator[list[str]]:
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    yield lines
    logger.remove(sink)


def frame(audio: bytes) -> InputAudioRawFrame:
    return InputAudioRawFrame(audio=audio, sample_rate=16000, num_channels=1)


def chunk(value: int, seconds: float) -> bytes:
    return value.to_bytes(2, "little", signed=True) * round(16000 * seconds)


def test_turn_audio_keeps_speech_with_a_pre_roll_and_drops_pauses():
    turn = TurnAudio()
    for audio in (chunk(1, 2.0), chunk(2, 0.5)):
        turn.process(frame(audio))
    turn.start_turn()
    turn.process(VADUserStartedSpeakingFrame())
    turn.process(frame(chunk(3, 1.0)))
    assert turn.current() == chunk(2, 0.5) + chunk(3, 1.0)
    turn.process(VADUserStoppedSpeakingFrame())
    turn.process(frame(chunk(4, 3.0)))
    turn.process(VADUserStartedSpeakingFrame())
    turn.process(frame(chunk(5, 0.8)))
    turn.stop_turn()

    speech = chunk(2, 0.5) + chunk(3, 1.0) + chunk(4, 0.5) + chunk(5, 0.8)
    assert len(chunk(2, 0.5)) == PRE_ROLL_BYTES
    assert turn.current() == speech
    # Speech of the next turn starts a new buffer; the finished turn waits for its write.
    turn.process(frame(chunk(6, 0.2)))
    assert turn.take() == speech
    assert turn.take() == b"" and turn.current() == b""
    turn.start_turn()
    assert turn.current() == chunk(6, 0.2)


def speak(turn: TurnAudio, value: int, seconds: float, *, then_quiet: float) -> None:
    turn.process(VADUserStartedSpeakingFrame())
    turn.process(frame(chunk(value, seconds)))
    turn.process(VADUserStoppedSpeakingFrame())
    turn.process(frame(chunk(0, then_quiet)))


def test_speech_that_opened_no_turn_stays_out_of_the_next_turn():
    # B backchannels during the bot's reply, no turn opens, then A takes the turn.
    turn = TurnAudio()
    speak(turn, 7, 0.6, then_quiet=3.0)
    turn.process(VADUserStartedSpeakingFrame())
    turn.process(frame(chunk(1, 1.0)))
    turn.start_turn()
    turn.process(frame(chunk(1, 1.0)))
    turn.stop_turn()
    assert turn.take() == chunk(0, 0.5) + chunk(1, 2.0)


def test_a_turn_opening_just_after_its_speech_keeps_it():
    # The start strategy waited for the transcript, which came after VAD heard the end.
    turn = TurnAudio()
    speak(turn, 7, 0.6, then_quiet=3.0)
    speak(turn, 1, 1.5, then_quiet=0.5)
    turn.start_turn()
    turn.stop_turn()
    assert turn.take() == chunk(0, 0.5) + chunk(1, 1.5)


def test_a_turn_opening_before_its_vad_start_drops_older_speech():
    # A VAD start strategy opens the turn before the VAD frame reaches the processor.
    turn = TurnAudio()
    speak(turn, 7, 0.6, then_quiet=3.0)
    turn.start_turn()
    speak(turn, 1, 1.5, then_quiet=0.0)
    turn.stop_turn()
    assert turn.take() == chunk(0, 0.5) + chunk(1, 1.5)


def test_fact_audio_reads_the_speaker_and_emotion_voicemem_stored():
    stored = {"metadata": {"speaker_entity_map": {"speaker_2": "speaker_2"}, "affect": "sad"}}
    assert fact_audio(stored) == {"speaker": "speaker_2", "emotion": "悲伤"}
    # A self-introduction binds VoiceMem's text-mode "user" to a person, not to a voice.
    named = {"metadata": {"speaker_entity_map": {"user": "person_1"}}}
    assert fact_audio(named) == {"speaker": None, "emotion": ""}
    assert fact_audio({"role": "user"}) == {"speaker": None, "emotion": ""}


class StubRecognizer:
    """SenseVoice stand-in whose every result carries ``tag``."""

    def __init__(self, tag: str) -> None:
        self.tag = tag

    def create_stream(self) -> SimpleNamespace:
        return SimpleNamespace(
            accept_waveform=lambda rate, samples: None, result=SimpleNamespace(emotion=self.tag)
        )

    def decode_stream(self, stream: SimpleNamespace) -> None:
        pass


class StubEmotionLayer(AudioLayer):
    """AudioLayer with a stub SenseVoice only."""

    def __init__(self, tag: str, space_dir: Path) -> None:
        self.emotion_model = StubRecognizer(tag)
        self.turns_dir = space_dir / "multi_modal" / "turns"


@pytest.mark.parametrize(
    ("tag", "label"),
    [("<|SAD|>", "悲伤"), ("<|HAPPY|>", "开心"), ("<|NEUTRAL|>", ""), ("<|EMO_UNKNOWN|>", "")],
)
def test_sensevoice_emotion_tags_become_labels(tag: str, label: str, tmp_path: Path):
    assert StubEmotionLayer(tag, tmp_path).emotion(chunk(1, 1.0)) == label


def test_every_emotion_label_comes_back_from_voicemem_as_itself():
    # The write passes the label, VoiceMem stores its affect, the panel maps the affect back.
    for label in EMOTIONS.values():
        assert AFFECT_LABELS[emotion_to_affect(label) or ""] == label


class StubExtractor:
    """3D-Speaker stand-in returning the queued voiceprints in turn."""

    def __init__(self, voices: list[list[float]]) -> None:
        self.voices = voices

    def create_stream(self) -> SimpleNamespace:
        return SimpleNamespace(
            accept_waveform=lambda rate, samples: None, input_finished=lambda: None
        )

    def compute(self, stream: SimpleNamespace) -> list[float]:
        return self.voices.pop(0)


class StubSpeakerLayer(AudioLayer):
    """AudioLayer with a stub voiceprint model only."""

    def __init__(self, voices: list[list[float]], space_dir: Path) -> None:
        self.speaker_model = StubExtractor(voices)
        self.threshold = 0.5
        self.speakers_file = space_dir / "speakers.json"
        self.lock = threading.Lock()
        self.speakers = {}
        self.speakers_ok = True


def voice(angle_deg: float) -> list[float]:
    """A unit voiceprint whose cosine with ``voice(0)`` is cos(angle)."""
    angle = np.radians(angle_deg)
    return [float(np.cos(angle)), float(np.sin(angle)), 0.0]


def test_a_voiceprint_needs_a_second_of_voiced_audio(tmp_path: Path):
    layer = StubSpeakerLayer([voice(0)], tmp_path)
    # 1.5 s in the turn, but the pre-roll and VAD's trailing silence are not speech.
    padded = chunk(0, 0.5) + chunk(800, 0.6) + chunk(0, 0.4)
    assert layer.identify(padded, enroll=True) is None
    assert layer.identify(chunk(800, 1.0), enroll=True) == "speaker_1"


def test_a_voice_close_to_an_enrolled_speaker_is_not_enrolled(tmp_path: Path):
    # After 0° and 30° the speaker's mean is at 15°: 80° scores cos 65° = 0.42, too close to
    # enroll, and 100° scores cos 85° = 0.09, a new speaker.
    layer = StubSpeakerLayer([voice(0), voice(30), voice(80), voice(100)], tmp_path)
    speech = chunk(800, 1.5)
    assert layer.identify(speech, enroll=True) == "speaker_1"
    assert layer.identify(speech, enroll=True) == "speaker_1"
    assert layer.identify(speech, enroll=True) is None
    assert layer.identify(speech, enroll=True) == "speaker_2"
    assert sorted(layer.speakers) == ["speaker_1", "speaker_2"]


def test_enrolled_speakers_survive_a_reload_and_a_broken_file_matches_no_one(
    tmp_path: Path, log_lines: list[str]
):
    layer = StubSpeakerLayer([voice(0), voice(90)], tmp_path)
    assert layer.identify(chunk(800, 1.5), enroll=True) == "speaker_1"
    assert [p.name for p in tmp_path.iterdir()] == ["speakers.json"]  # no temp file left
    layer.load_speakers()
    assert list(layer.speakers) == ["speaker_1"]

    layer.speakers_file.write_text('{"speaker_1": {"voiceprint": [1.0')
    layer.load_speakers()
    # Re-enrolling as speaker_1 would give the old speaker_1's memories to a new voice.
    assert layer.identify(chunk(800, 1.5), enroll=True) is None
    assert any("is unreadable" in line and "ERROR" in line for line in log_lines)
    layer.speakers_file.unlink()  # clearing the space moves the file away
    layer.load_speakers()
    assert layer.identify(chunk(800, 1.5), enroll=True) == "speaker_1"


class RecordingVoiceMem:
    def __init__(self) -> None:
        self.ingests: list[dict[str, Any]] = []

    def ingest(self, text: str, **kwargs: Any) -> dict[str, Any]:
        self.ingests.append(kwargs)
        kwargs["on_complete"]({"memory_ids": ["m1"]})
        return {}


def test_the_detected_emotion_reaches_the_write(tmp_path: Path):
    store = MemoryStore(MemoryConfig(enabled=True, dir=str(tmp_path)))
    vm = RecordingVoiceMem()
    store.vm, store.status = vm, "ready"
    store.audio = StubEmotionLayer("<|SAD|>", store.space_dir)
    store.write("唉，我的猫走丢了", "别难过。", "client:1", audio=chunk(1, 2.0), emotion=True)
    store.write_pool.submit(lambda: None).result(timeout=5)

    [kwargs] = vm.ingests
    assert (kwargs["emotion"], kwargs["speaker"]) == ("悲伤", "user")
    assert Path(kwargs["audio"]).is_file()


def cached_file(repo: str, filename: str) -> Path:
    try:
        return Path(hf_hub_download(repo, filename, local_files_only=True))
    except LocalEntryNotFoundError:
        pytest.skip(f"{repo}/{filename} is not in the HF cache")


def read_pcm(path: Path) -> bytes:
    """16-bit PCM of a 16 kHz mono wav; 8-bit files are widened."""
    with wave.open(str(path)) as wav:
        assert wav.getframerate() == 16000 and wav.getnchannels() == 1
        raw = wav.readframes(wav.getnframes())
        width = wav.getsampwidth()
    if width == 2:
        return raw
    return b"".join(((byte - 128) * 256).to_bytes(2, "little", signed=True) for byte in raw)


def seconds(pcm: bytes, start: float, end: float) -> bytes:
    return pcm[round(start * BYTES_PER_SECOND) : round(end * BYTES_PER_SECOND)]


@pytest.fixture
def models() -> tuple[bytes, bytes, bytes, bytes]:
    """The one speaker's recording, and three turns (A, B, A again) of the four speakers."""
    pytest.importorskip("sherpa_onnx")
    for repo, filename in (
        (SENSEVOICE_REPO, "model.int8.onnx"),
        (SENSEVOICE_REPO, "tokens.txt"),
        (SPEAKER_REPO, SPEAKER_MODEL),
    ):
        cached_file(repo, filename)
    one = read_pcm(cached_file(*ONE_SPEAKER))
    four = read_pcm(cached_file(*FOUR_SPEAKERS))
    return one, seconds(four, 0, 6), seconds(four, 27, 36), seconds(four, 21, 27)


def test_audio_layer_tells_speakers_apart_and_keeps_them(
    models: tuple[bytes, bytes, bytes, bytes], tmp_path: Path
):
    one, first_a, b, second_a = models
    config = MemoryConfig(emotion=True, voiceprint=True)
    layer = AudioLayer(config, tmp_path)

    assert layer.emotion(one) == ""  # the recording sounds neutral
    assert layer.identify(first_a, enroll=False) is None
    assert layer.identify(first_a, enroll=True) == "speaker_1"
    assert layer.identify(b, enroll=True) == "speaker_2"
    assert layer.identify(second_a, enroll=False) == "speaker_1"
    assert layer.identify(seconds(b, 0, 0.5), enroll=True) is None

    reopened = AudioLayer(MemoryConfig(voiceprint=True), tmp_path)
    assert reopened.emotion(one) == ""
    assert reopened.identify(b, enroll=False) == "speaker_2"
    assert sorted(reopened.speakers) == ["speaker_1", "speaker_2"]


@pytest.fixture
async def space(
    models: tuple[bytes, bytes, bytes, bytes], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> AsyncIterator[MemoryStore]:
    """A real space with the audio layer; the LLM refuses connections, so turns store verbatim."""
    cached_file(E5_REPO, "config.json")
    monkeypatch.setenv("INTERAX_VOICE_TEST_MEMORY_KEY", "test-key")
    monkeypatch.setattr("voicemem.llm_config.memory_credentials", None)
    written = ("VOICEMEM_CHAT_MODEL", "VOICEMEM_E5_MODEL")
    for name in (*written, "VOICEMEM_CHAT_EXTRA_BODY", "MEM0_DIR"):
        monkeypatch.setenv(name, "unset")
    monkeypatch.setenv("VOICEMEM_INGEST_RAW_FALLBACK", "1")
    config = MemoryConfig(
        enabled=True,
        dir=str(tmp_path / "voice_mem"),
        space="audio",
        api_key_env="INTERAX_VOICE_TEST_MEMORY_KEY",
        llm_base_url=f"{closed_port_url()}/v1",
        emotion=True,
        voiceprint=True,
    )
    memory = MemoryStore(config)
    await memory.open()
    assert memory.status == "ready", memory.error
    assert memory.audio is None
    assert await memory.ensure_audio() is not None, memory.audio_error
    yield memory
    await memory.close()


async def test_speakers_recall_only_their_own_facts(
    space: MemoryStore, models: tuple[bytes, bytes, bytes, bytes]
):
    _, first_a, b, second_a = models
    loop = asyncio.get_running_loop()
    for text, audio in (("我最喜欢喝美式咖啡", first_a), ("我最喜欢喝茉莉花茶", b)):
        space.write(text, "好的，记住了。", "client:1", audio=audio, emotion=True, voiceprint=True)
        await loop.run_in_executor(space.write_pool, space.drain)

    question = "你还记得我最喜欢喝什么吗"
    recall_a = await space.recall(question, second_a, voiceprint=True)
    assert recall_a is not None and recall_a.speaker == "speaker_1"
    assert [hit["text"] for hit in recall_a.left] == ["我最喜欢喝美式咖啡"]
    assert recall_a.left[0]["speaker"] == "speaker_1" and recall_a.right == []
    recall_b = await space.recall(question, b, voiceprint=True)
    assert recall_b is not None and recall_b.speaker == "speaker_2"
    assert [hit["text"] for hit in recall_b.left] == ["我最喜欢喝茉莉花茶"]
    stranger = await space.recall(question, b"", voiceprint=True)
    assert stranger is not None and stranger.speaker is None and stranger.left == []

    listed = await space.list_items(50)
    assert {(f["text"], f["speaker"]) for f in listed["left"]} == {
        ("我最喜欢喝美式咖啡", "speaker_1"),
        ("我最喜欢喝茉莉花茶", "speaker_2"),
    }
    # VoiceMem's own ASR, VAD and acoustic models were never loaded.
    assert "asr" not in space.vm.utils._cache and "vad" not in space.vm.utils._cache
    loaded = [m for m in sys.modules if m.startswith(("funasr", "voicemem.utils.audio.emotion"))]
    assert loaded == [] and "voicemem.utils.audio.voiceprint.speaker_encoder" not in sys.modules

    turns = space.space_dir / "multi_modal" / "turns"
    assert len(list(turns.glob("*.wav"))) == 2
    trash = await space.clear()
    assert len(list((trash / "multi_modal" / "turns").glob("*.wav"))) == 2
    assert not turns.exists() and space.audio is not None and space.audio.speakers == {}
