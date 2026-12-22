"""Audio layer of the voice memory: each user turn's speech, its emotion and its speaker."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
import wave
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)

from voice_mem.config import MemoryConfig

SAMPLE_RATE = 16000
BYTES_PER_SECOND = 2 * SAMPLE_RATE
# Kept from before VAD reports speech, which it does only after start_secs (0.2 s) of it.
PRE_ROLL_BYTES = BYTES_PER_SECOND // 2
# A turn keeps at most its last minute of speech.
MAX_TURN_BYTES = 60 * BYTES_PER_SECOND
# A turn opening this soon after speech ended (its transcript came late) keeps that speech.
LATE_START_BYTES = 2 * BYTES_PER_SECOND
SENSEVOICE_REPO = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
SPEAKER_REPO = "csukuangfj/speaker-embedding-models"
SPEAKER_MODEL = "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
# A space's saved turn wavs, under the space directory.
TURNS_DIR = Path("multi_modal") / "turns"
MODEL_THREADS = 4
# Less voiced audio (20 ms frames at or above VOICED_RMS, as in VoiceMem's voiceprint worker)
# gives no reliable voiceprint; the pre-roll and VAD's trailing silence do not count.
MIN_VOICED_BYTES = BYTES_PER_SECOND
VOICED_RMS = 0.005
FRAME_BYTES = 2 * SAMPLE_RATE // 50
# The last 6 s embed in about 115 ms on 4 threads, well inside the recall timeout (2026-10-31).
SPEAKER_WINDOW_BYTES = 6 * BYTES_PER_SECOND
# Enrolled speaker ids; VoiceMem labels such ids "Speaker 0" when extracting facts.
SPEAKER_PREFIX = "speaker_"
# A voice scoring between this and the match threshold against an enrolled speaker is left
# unattributed rather than enrolled, so one near-threshold person does not split into many.
# Provisional: from one four-speaker recording, not tested on real users.
NEW_SPEAKER_BELOW = 0.35
# SenseVoice emotion tags as VoiceMem's canonical labels; a neutral turn carries none.
EMOTIONS = {
    "HAPPY": "开心",
    "SAD": "悲伤",
    "ANGRY": "委屈",
    "FEARFUL": "焦虑",
    "DISGUSTED": "厌恶",
    "SURPRISED": "惊讶",
}
# VoiceMem stores a fact's emotion as one of these ``affect`` values; shown as EMOTIONS' labels.
AFFECT_LABELS = {
    "excited": "开心",
    "sad": "悲伤",
    "angry": "委屈",
    "anxious": "焦虑",
    "disgusted": "厌恶",
    "curious": "惊讶",
    "satisfied": "满意",
}


def fact_audio(entry: dict[str, Any]) -> dict[str, Any]:
    """``{speaker, emotion}`` of a stored fact, from its mem0 entry or search hit metadata.

    ``speaker`` is ``None`` for a fact no enrolled speaker was attributed to.
    """
    metadata = entry.get("metadata") or {}
    speakers = metadata.get("speaker_entity_map") or {}
    speaker = next((s for s in speakers if s.startswith(SPEAKER_PREFIX)), None)
    return {"speaker": speaker, "emotion": AFFECT_LABELS.get(metadata.get("affect") or "", "")}


class TurnAudio:
    """The user's speech of one turn, as 16 kHz mono 16-bit PCM.

    Only audio while VAD hears speech is kept, plus a short pre-roll, so pauses and the
    bot's turns add nothing. A turn may open after its speech began (the start strategy
    waits for a transcript), so speech is collected before the turn opens; when it opens,
    earlier speech segments that ended without opening a turn (a backchannel, a rejected
    barge-in, a bystander) are dropped.
    """

    def __init__(self) -> None:
        self.speech = bytearray()
        self.pre_roll = bytearray()
        self.speaking = False
        self.turn_open = False
        self.finished = b""
        # Where in ``speech`` the latest segment started, and the silence since it ended.
        self.segment_start = 0
        self.quiet_bytes = 0

    def process(self, frame: Frame) -> None:
        if isinstance(frame, InputAudioRawFrame):
            assert frame.sample_rate == SAMPLE_RATE and frame.num_channels == 1
            if self.speaking:
                self.speech += frame.audio
                excess = max(0, len(self.speech) - MAX_TURN_BYTES)
                del self.speech[:excess]
                self.segment_start = max(0, self.segment_start - excess)
            else:
                self.pre_roll += frame.audio
                del self.pre_roll[: max(0, len(self.pre_roll) - PRE_ROLL_BYTES)]
                self.quiet_bytes += len(frame.audio)
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            self.speaking = True
            if not self.turn_open:
                self.segment_start = len(self.speech)
            self.speech += self.pre_roll
            self.pre_roll.clear()
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self.speaking = False
            self.quiet_bytes = 0

    def start_turn(self) -> None:
        self.turn_open = True
        # The turn's speech is the latest segment if it is still going or just ended;
        # otherwise the turn's VAD start is still on its way and everything before is stale.
        recent = self.speaking or self.quiet_bytes < LATE_START_BYTES
        del self.speech[: self.segment_start if recent else len(self.speech)]
        self.segment_start = 0

    def stop_turn(self) -> None:
        self.finished = bytes(self.speech)
        self.speech.clear()
        self.segment_start = 0
        self.turn_open = False

    def current(self) -> bytes:
        """The open turn's speech so far, or the last finished turn's."""
        return bytes(self.speech) if self.turn_open else self.finished

    def take(self) -> bytes:
        """Hand the finished turn's speech to its write; later calls get nothing."""
        finished, self.finished = self.finished, b""
        return finished


class AudioLayer:
    """SenseVoice emotion and 3D-Speaker identity of user turns, and the space's speakers.

    Both models are loaded, since each session chooses which of them it uses. Speakers are
    enrolled on writing, saved in ``multi_modal/speakers.json`` and matched by cosine
    similarity against the running mean of each speaker's voiceprints.
    """

    def __init__(self, config: MemoryConfig, space_dir: Path) -> None:
        # Both come with the optional extras, so they load only when the audio layer is on;
        # environments without voice-mem-audio (the serving .venv) still type-check.
        import sherpa_onnx  # pyright: ignore[reportMissingImports]
        from huggingface_hub import hf_hub_download

        started = time.monotonic()
        logger.info("Preparing emotion and speaker checkpoints in the Hugging Face cache")
        self.emotion_model: Any = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=hf_hub_download(SENSEVOICE_REPO, "model.int8.onnx"),
            tokens=hf_hub_download(SENSEVOICE_REPO, "tokens.txt"),
            num_threads=MODEL_THREADS,
            provider=config.audio_device,
        )
        self.speaker_model: Any = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=hf_hub_download(SPEAKER_REPO, SPEAKER_MODEL),
                num_threads=MODEL_THREADS,
                provider=config.audio_device,
            )
        )
        self.threshold = config.voiceprint_threshold
        self.turns_dir = space_dir / TURNS_DIR
        self.speakers_file = space_dir / "multi_modal" / "speakers.json"
        self.lock = threading.Lock()
        self.speakers: dict[str, dict[str, Any]] = {}
        self.speakers_ok = True
        self.load_speakers()
        logger.info(
            f"Memory audio layer loaded in {time.monotonic() - started:.1f}s "
            f"on {config.audio_device}, {len(self.speakers)} enrolled speaker(s)"
        )

    def load_speakers(self) -> None:
        """Read the space's enrolled speakers; a new or cleared space has none.

        An unreadable file leaves voices unmatched until the space is cleared: enrolling
        from scratch could hand an old speaker's id, and so their memories, to someone else.
        """
        with self.lock:
            self.speakers_ok = True
            try:
                self.speakers = (
                    json.loads(self.speakers_file.read_text())
                    if self.speakers_file.is_file()
                    else {}
                )
            except json.JSONDecodeError as error:
                logger.error(
                    f"Memory speakers file {self.speakers_file} is unreadable ({error}); "
                    "voices are not matched until the space is cleared"
                )
                self.speakers, self.speakers_ok = {}, False

    def save_turn(self, pcm: bytes) -> Path:
        """Write one turn's speech as a 16 kHz mono wav under ``multi_modal/turns``."""
        self.turns_dir.mkdir(parents=True, exist_ok=True)
        path = self.turns_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(pcm)
        return path

    def emotion(self, pcm: bytes) -> str:
        """The turn's emotion label, or ``""`` when it sounds neutral."""
        stream = self.emotion_model.create_stream()
        stream.accept_waveform(SAMPLE_RATE, np.frombuffer(pcm, np.int16) / 32768.0)
        self.emotion_model.decode_stream(stream)
        return EMOTIONS.get(stream.result.emotion.strip("<|>"), "")

    def identify(self, pcm: bytes, *, enroll: bool) -> str | None:
        """The enrolled speaker of ``pcm``; with ``enroll`` a new voice becomes a new speaker.

        ``None`` when the speakers file is unreadable, under a second of the audio is voiced,
        or the voice is unknown and either ``enroll`` is false or it is too close to an
        enrolled speaker to be a new one.
        """
        if not self.speakers_ok:
            return None
        frames = np.frombuffer(pcm[: len(pcm) // FRAME_BYTES * FRAME_BYTES], np.int16)
        rms = np.sqrt(np.mean((frames.reshape(-1, FRAME_BYTES // 2) / 32768.0) ** 2, axis=1))
        if np.count_nonzero(rms >= VOICED_RMS) * FRAME_BYTES < MIN_VOICED_BYTES:
            return None
        stream = self.speaker_model.create_stream()
        samples = np.frombuffer(pcm[-SPEAKER_WINDOW_BYTES:], np.int16) / 32768.0
        stream.accept_waveform(SAMPLE_RATE, samples)
        stream.input_finished()
        voice = np.array(self.speaker_model.compute(stream))
        voice /= np.linalg.norm(voice)
        with self.lock:
            scores = {
                name: float(voice @ np.array(entry["voiceprint"]))
                for name, entry in self.speakers.items()
            }
            best = max(scores, key=scores.__getitem__, default=None)
            if best is not None and scores[best] >= self.threshold:
                if enroll:
                    entry = self.speakers[best]
                    mean = np.array(entry["voiceprint"]) * entry["count"] + voice
                    entry["voiceprint"] = (mean / np.linalg.norm(mean)).tolist()
                    entry["count"] += 1
                    self.save_speakers()
                return best
            score = max(scores.values(), default=0.0)
            if not enroll:
                return None
            if score >= min(NEW_SPEAKER_BELOW, self.threshold):
                logger.info(
                    f"Memory left a voice unattributed: closest enrolled voice scored {score:.2f}"
                )
                return None
            best = f"{SPEAKER_PREFIX}{len(self.speakers) + 1}"
            self.speakers[best] = {"voiceprint": voice.tolist(), "count": 1}
            self.save_speakers()
        logger.info(f"Memory enrolled {best} (closest enrolled voice scored {score:.2f})")
        return best

    def save_speakers(self) -> None:
        """Replace ``speakers.json`` atomically, so a crash never leaves it half written."""
        self.speakers_file.parent.mkdir(parents=True, exist_ok=True)
        partial = self.speakers_file.with_name(f"{self.speakers_file.name}.tmp")
        partial.write_text(json.dumps(self.speakers))
        os.replace(partial, self.speakers_file)
