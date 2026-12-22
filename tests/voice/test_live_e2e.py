import pytest

pytest.importorskip("pipecat")

import asyncio
import json
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import pipecat.frames.protobufs.frames_pb2 as frame_protos
import pytest_asyncio
import soxr
from pipecat.processors.frameworks.rtvi.models import PROTOCOL_VERSION
from websockets.asyncio.client import ClientConnection, connect

from interax_voice.backend.timeline import TimelineRecords
from tests.voice.live_a2a import (
    TERMINAL_STATES,
    accepted_submission,
    html_pages,
    task_state,
    task_update,
)

# Live acceptance against a running frontend, e.g. INTERAX_VOICE_E2E_URL=http://127.0.0.1:8081.
# INTERAX_VOICE_E2E_FAILING_URL uses an unreachable A2A backend (unconfirmed submission).
# INTERAX_VOICE_E2E_RECORD_DIR, when set, receives every session's event log as JSONL and the
# microphone stream it sent as raw 16 kHz PCM16.
# The simulated user speaks through Qwen3-TTS CustomVoice (scripts/start-tts.sh <gpu>),
# at INTERAX_VOICE_E2E_TTS_URL.
E2E_URL = os.environ.get("INTERAX_VOICE_E2E_URL", "").rstrip("/")
FAILING_URL = os.environ.get("INTERAX_VOICE_E2E_FAILING_URL", "").rstrip("/")
TTS_URL = os.environ.get("INTERAX_VOICE_E2E_TTS_URL", "http://127.0.0.1:8006").rstrip("/")
TTS_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
TTS_SAMPLE_RATE = 24000
RECORD_DIR = os.environ.get("INTERAX_VOICE_E2E_RECORD_DIR")

pytestmark = [
    pytest.mark.voice_live,
    # One event loop for the module: the delegation scenarios share a voice session.
    pytest.mark.asyncio(loop_scope="module"),
    pytest.mark.skipif(not E2E_URL, reason="INTERAX_VOICE_E2E_URL is not set"),
]

SAMPLE_RATE = 16000
FRAME_SECS = 0.02  # the browser recorder sends 20 ms chunks (web/src/media.ts)
FRAME_BYTES = int(SAMPLE_RATE * FRAME_SECS) * 2
USER_VOICE = "Vivian"
# Keep the short filler reproducible across interruption checks.
FILLER_SEED = 6
# Edge samples quieter than this are trimmed, so utterance start/end are the speech itself.
SPEECH_THRESHOLD = 300
# Utterances are scaled to this peak, standing in for the browser's automatic gain control.
SPEECH_PEAK = 20000
# Silence after the bot's last audio frame that ends a reply.
REPLY_QUIET_SECS = 2.5
# A pause in bot audio longer than this ends an interrupted reply.
AUDIO_GAP_SECS = 0.4
BEIJING_SIGHTS = (
    "故宫",
    "长城",
    "八达岭",
    "慕田峪",
    "颐和园",
    "天坛",
    "圆明园",
    "北海",
    "景山",
    "香山",
    "什刹海",
    "南锣鼓巷",
    "天安门",
    "恭王府",
    "雍和宫",
    "798",
    "环球影城",
    "鸟巢",
)
FAILURE_WORDS = ("没能", "没有成功", "失败", "无法", "不能", "出错", "出了点问题", "问题")


@dataclass
class Event:
    """One thing the client received, ``t`` seconds after the session connected.

    Parameters:
        t: Arrival time relative to the connection.
        kind: ``audio``, ``interruption`` or the RTVI message type.
        data: RTVI message data; the byte count for audio.
    """

    t: float
    kind: str
    data: Any


@dataclass
class Utterance:
    """User speech the client sent; times are when its first and last frames went out."""

    text: str
    start: float
    end: float


class VoiceSession:
    """The browser's side of ``/ws-client``: Pipecat protobuf frames over a WebSocket.

    The microphone stream never stops: queued speech is sent in real time as
    20 ms 16 kHz frames and silence fills the gaps. Every received frame and
    RTVI message is recorded with its arrival time.
    """

    def __init__(self, websocket: ClientConnection):
        """Initialize the session.

        Args:
            websocket: Open connection to the frontend's ``/ws-client``.
        """
        self.websocket = websocket
        self.t0 = time.monotonic()
        self.events: list[Event] = []
        self.utterances: list[Utterance] = []
        self.speech: asyncio.Queue[tuple[bytes, asyncio.Future[tuple[float, float]]]] = (
            asyncio.Queue()
        )
        self.microphone = bytearray()

    def now(self) -> float:
        return time.monotonic() - self.t0

    async def send_microphone(self) -> None:
        pending = b""
        done: asyncio.Future[tuple[float, float]] | None = None
        start = 0.0
        next_send = time.monotonic()
        while True:
            if done is None and not self.speech.empty():
                pending, done = self.speech.get_nowait()
                start = self.now()
            chunk, pending = pending[:FRAME_BYTES], pending[FRAME_BYTES:]
            frame = frame_protos.Frame()  # type: ignore[attr-defined]
            frame.audio.audio = chunk.ljust(FRAME_BYTES, b"\0")
            self.microphone += frame.audio.audio
            frame.audio.sample_rate = SAMPLE_RATE
            frame.audio.num_channels = 1
            await self.websocket.send(frame.SerializeToString())
            if done is not None and not pending:
                done.set_result((start, self.now()))
                done = None
            next_send += FRAME_SECS
            await asyncio.sleep(max(0.0, next_send - time.monotonic()))

    async def receive(self) -> None:
        async for message in self.websocket:
            frame = frame_protos.Frame.FromString(message)  # type: ignore[attr-defined]
            kind = frame.WhichOneof("frame")
            if kind == "audio":
                self.events.append(Event(self.now(), "audio", len(frame.audio.audio)))
            elif kind == "message":
                rtvi = json.loads(frame.message.data)
                self.events.append(Event(self.now(), rtvi["type"], rtvi.get("data")))
            else:
                self.events.append(Event(self.now(), str(kind), None))

    async def send_message(self, message_type: str, data: dict[str, Any]) -> None:
        frame = frame_protos.Frame()  # type: ignore[attr-defined]
        frame.message.data = json.dumps(
            {"label": "rtvi-ai", "type": message_type, "id": uuid.uuid4().hex, "data": data}
        )
        await self.websocket.send(frame.SerializeToString())

    async def say(self, text: str, pcm: bytes) -> Utterance:
        """Speak ``pcm`` in real time and return once its last frame is sent."""
        done: asyncio.Future[tuple[float, float]] = asyncio.get_running_loop().create_future()
        await self.speech.put((pcm, done))
        start, end = await done
        utterance = Utterance(text, start, end)
        self.utterances.append(utterance)
        return utterance

    def find(
        self,
        kind: str,
        after: float,
        before: float = float("inf"),
        match: Callable[[Any], bool] = lambda data: True,
    ) -> list[Event]:
        return [
            e for e in self.events if e.kind == kind and after <= e.t < before and match(e.data)
        ]

    async def wait_for(
        self,
        kind: str,
        after: float,
        timeout: float,
        match: Callable[[Any], bool] = lambda data: True,
    ) -> Event:
        deadline = time.monotonic() + timeout
        while not (found := self.find(kind, after, match=match)):
            if time.monotonic() > deadline:
                raise AssertionError(f"no {kind} after t={after:.2f}s within {timeout}s")
            await asyncio.sleep(0.05)
        return found[0]

    async def wait_reply_done(self, after: float, timeout: float = 90.0) -> float:
        """Wait for bot speech after ``after`` and then a quiet bot; return the last audio time."""
        await self.wait_for("bot-started-speaking", after, timeout)
        deadline = time.monotonic() + timeout
        while True:
            started = self.find("bot-started-speaking", after)
            stopped = self.find("bot-stopped-speaking", after)
            audio = self.find("audio", after)
            last_audio = audio[-1].t if audio else after
            if (
                stopped
                and stopped[-1].t >= started[-1].t
                and self.now() - last_audio > REPLY_QUIET_SECS
            ):
                return last_audio
            if time.monotonic() > deadline:
                raise AssertionError(f"bot still speaking {timeout}s after t={after:.2f}s")
            await asyncio.sleep(0.1)

    def bot_text(self, after: float, before: float = float("inf")) -> str:
        """Text of the bot-output segments announced in the window, in order."""
        return "".join(
            e.data["text"]
            for e in self.find(
                "bot-output", after, before, lambda d: d.get("spoken_status") == "new"
            )
        )

    def user_finals(self, after: float, before: float = float("inf")) -> list[str]:
        return [e.data["text"] for e in self.find("user-transcription", after, before, final_only)]

    def timeline(self, after: float = 0.0) -> str:
        """Readable non-audio events, with bot audio collapsed to spans."""
        lines = []
        span_start = span_end = None
        for e in self.events:
            if e.t < after or e.kind in ("metrics", "bot-llm-text", "bot-tts-text"):
                continue
            if e.kind == "audio":
                if span_end is not None and e.t - span_end <= AUDIO_GAP_SECS:
                    span_end = e.t
                    continue
                if span_start is not None:
                    lines.append(f"  {span_start:8.2f}-{span_end:.2f} bot audio")
                span_start = span_end = e.t
                continue
            lines.append(f"  {e.t:8.2f} {e.kind} {json.dumps(e.data, ensure_ascii=False)[:160]}")
        if span_start is not None:
            lines.append(f"  {span_start:8.2f}-{span_end:.2f} bot audio")
        for u in self.utterances:
            lines.append(f"  {u.start:8.2f}-{u.end:.2f} USER SAID {u.text}")
        return "\n".join(sorted(lines, key=lambda line: float(line.split()[0].split("-")[0])))


def final_only(data: Any) -> bool:
    return bool(data["final"])


def interim_only(data: Any) -> bool:
    return not data["final"]


@asynccontextmanager
async def voice_session(url: str, name: str) -> AsyncIterator[VoiceSession]:
    """Connect like the browser client: open the mic stream, send client-ready, await bot-ready."""
    ws_url = url.replace("http://", "ws://", 1).replace("https://", "wss://", 1) + "/ws-client"
    async with connect(ws_url, max_size=None) as websocket:
        session = VoiceSession(websocket)
        tasks = [
            asyncio.create_task(session.receive()),
            asyncio.create_task(session.send_microphone()),
        ]
        try:
            await session.send_message(
                "client-ready",
                {"version": PROTOCOL_VERSION, "about": {"library": "interax-voice-live-e2e"}},
            )
            await session.wait_for("bot-ready", 0.0, timeout=20)
            yield session
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if RECORD_DIR:
                path = Path(RECORD_DIR) / f"{name}.jsonl"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.with_suffix(".mic.pcm").write_bytes(session.microphone)
                with path.open("w") as file:
                    for u in session.utterances:
                        file.write(json.dumps({"utterance": u.__dict__}, ensure_ascii=False) + "\n")
                    for e in session.events:
                        file.write(json.dumps(e.__dict__, ensure_ascii=False) + "\n")


async def synthesize(http: aiohttp.ClientSession, text: str, seed: int | None = None) -> bytes:
    """Synthesize the user's line as 16 kHz PCM16 mono without leading or trailing silence."""
    async with http.post(
        f"{TTS_URL}/v1/audio/speech",
        json={
            "model": TTS_MODEL,
            "input": text,
            "voice": USER_VOICE,
            "language": "Chinese",
            "response_format": "pcm",
            "max_new_tokens": 600,
            "seed": seed,
        },
    ) as response:
        assert response.status == 200, await response.text()
        pcm = await response.read()
    samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype=np.int16)
    samples = soxr.resample(samples, TTS_SAMPLE_RATE, SAMPLE_RATE).astype(np.float32)
    loud = np.flatnonzero(np.abs(samples) > SPEECH_THRESHOLD)
    samples = samples[loud[0] : loud[-1] + 1]
    samples *= SPEECH_PEAK / np.abs(samples).max()
    return samples.astype(np.int16).tobytes()


async def wait_for_task_terminal(session: VoiceSession, submission: Event, after: float) -> Event:
    """Wait for the selected Agent/Task's terminal snapshot on the UI event stream."""
    result = accepted_submission(submission.data)
    assert result is not None

    def terminal(data: Any) -> bool:
        task = task_update(data, result["agent"], result["task_id"])
        return task is not None and task_state(task) in TERMINAL_STATES

    return await session.wait_for("server-message", after, timeout=600, match=terminal)


def announcements(session: VoiceSession, after: float) -> list[Event]:
    """LLM runs after ``after`` that neither a user turn nor a tool result started.

    These runs announce pending backend results while the user is silent.
    """
    runs = []
    prompted = False
    for e in session.events:
        if e.kind in ("user-stopped-speaking", "llm-function-call-stopped"):
            prompted = True
        elif e.kind == "bot-llm-started":
            if not prompted and e.t >= after:
                runs.append(e)
            prompted = False
    return runs


async def wait_for_announcement(session: VoiceSession, after: float, timeout: float) -> Event:
    deadline = time.monotonic() + timeout
    while not (runs := announcements(session, after)):
        assert time.monotonic() < deadline, f"nothing announced after t={after:.2f}s"
        await asyncio.sleep(0.1)
    return runs[0]


def first_audio_after(session: VoiceSession, t: float) -> float | None:
    audio = session.find("audio", t)
    return audio[0].t if audio else None


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def http() -> AsyncIterator[aiohttp.ClientSession]:
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as session:
        yield session


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def delegation_session() -> AsyncIterator[VoiceSession]:
    """One voice session shared by the delegation and follow-up edit scenarios."""
    async with voice_session(E2E_URL, "delegation") as session:
        yield session


async def test_asr_to_synthesized_reply(http: aiohttp.ClientSession) -> None:
    """Real microphone audio produces a final transcript and a spoken reply."""
    async with voice_session(E2E_URL, "asr_to_reply") as session:
        utterance = await session.say(
            "你好，请简单介绍一下你自己", await synthesize(http, "你好，请简单介绍一下你自己")
        )
        reply_end = await session.wait_reply_done(utterance.end)
        assert session.user_finals(utterance.start, reply_end)
        assert session.bot_text(utterance.end, reply_end + 0.1)
        assert first_audio_after(session, utterance.end) is not None
        print("\n" + session.timeline())


async def test_multi_turn_conversation(http: aiohttp.ClientSession):
    """Multi-turn: three Chinese turns; the third needs the place named in the second reply."""
    lines = ("你好，你是谁？", "推荐一个周末去北京的景点", "那里门票多少钱？")
    async with voice_session(E2E_URL, "multi_turn") as session:
        replies = []
        for line in lines:
            utterance = await session.say(line, await synthesize(http, line))
            reply_end = await session.wait_reply_done(utterance.end)
            interims = session.find("user-transcription", utterance.start, match=interim_only)
            replies.append(
                {
                    "said": line,
                    "heard": session.user_finals(utterance.start, reply_end),
                    "first_interim_s": interims[0].t - utterance.start if interims else None,
                    "speech_end_to_bot_audio_s": (first_audio_after(session, utterance.end) or 0)
                    - utterance.end,
                    "bot": session.bot_text(utterance.end, reply_end + 0.1),
                }
            )
        print("\n" + session.timeline())
        for reply in replies:
            print(json.dumps(reply, ensure_ascii=False))

    for reply in replies:
        assert reply["bot"], f"no bot text for {reply['said']}"
        assert reply["speech_end_to_bot_audio_s"] > 0, f"no bot audio for {reply['said']}"
        assert reply["first_interim_s"] is not None, f"no interim for {reply['said']}"
    places = [place for place in BEIJING_SIGHTS if place in replies[1]["bot"]]
    assert places, f"turn 2 named no known Beijing sight: {replies[1]['bot']}"
    assert any(place in replies[2]["bot"] for place in places), (
        f"turn 3 does not mention {places}: {replies[2]['bot']}"
    )


async def test_mid_sentence_pause_gets_one_reply(http: aiohttp.ClientSession):
    """Mid-sentence pause: a 600 ms pause inside one sentence must not produce a second reply."""
    head, tail = "我想要", "订一张明天去上海的高铁票"
    head_pcm = await synthesize(http, head)
    pcm = head_pcm + bytes(int(SAMPLE_RATE * 0.6) * 2) + await synthesize(http, tail)
    async with voice_session(E2E_URL, "mid_sentence_pause") as session:
        utterance = await session.say(f"{head}<600ms>{tail}", pcm)
        reply_end = await session.wait_reply_done(utterance.end)
        # A late second reply would start within a few seconds of the first one.
        await asyncio.sleep(6)
        pause_start = utterance.start + len(head_pcm) / 2 / SAMPLE_RATE
        llm_runs = session.find("bot-llm-started", utterance.start)
        speaking = session.find("bot-started-speaking", utterance.start)
        user_turns = session.find("user-stopped-speaking", utterance.start)
        print("\n" + session.timeline())
        print(
            json.dumps(
                {
                    "pause": [round(pause_start, 2), round(pause_start + 0.6, 2)],
                    "user_turn_stops": [round(e.t, 2) for e in user_turns],
                    "llm_runs": [round(e.t, 2) for e in llm_runs],
                    "bot_started_speaking": [round(e.t, 2) for e in speaking],
                    "heard": session.user_finals(utterance.start),
                    "speech_end_to_bot_audio_s": (first_audio_after(session, utterance.end) or 0)
                    - utterance.end,
                    "bot": session.bot_text(utterance.start, reply_end + 0.1),
                },
                ensure_ascii=False,
            )
        )
    heard = "".join(session.user_finals(utterance.start))
    assert "想要" in heard and "上海" in heard, f"the pause was not exercised, heard {heard!r}"
    assert len(speaking) == 1, f"expected one spoken reply, got {[e.t for e in speaking]}"
    assert len(user_turns) == 1, f"utterance split into turns at {[e.t for e in user_turns]}"
    assert len(llm_runs) == 1, f"expected one reply, got LLM runs at {[e.t for e in llm_runs]}"
    assert all(e.t > utterance.end for e in llm_runs), "reply started before the user finished"


async def test_barge_in_stops_bot_and_answers(http: aiohttp.ClientSession):
    """Barge-in: speaking over a long answer stops its audio, then the new utterance is answered."""
    question, barge = "详细介绍一下长城的历史", "等一下，换个话题"
    barge_pcm = await synthesize(http, barge)
    async with voice_session(E2E_URL, "barge_in") as session:
        asked = await session.say(question, await synthesize(http, question))
        first_audio = await session.wait_for("audio", asked.end, timeout=30)
        await asyncio.sleep(max(0.0, first_audio.t + 1.5 - session.now()))
        interrupt = await session.say(barge, barge_pcm)
        reply_end = await session.wait_reply_done(interrupt.end)
        print("\n" + session.timeline())

        stopped_before_barge = session.find("bot-stopped-speaking", first_audio.t, interrupt.start)
        audio = session.find("audio", interrupt.start)
        last_interrupted = interrupt.start
        for e in audio:
            if e.t - last_interrupted > AUDIO_GAP_SECS:
                break
            last_interrupted = e.t
        interruptions = session.find("interruption", interrupt.start)
        answer_audio = first_audio_after(session, last_interrupted + AUDIO_GAP_SECS)
        answer = session.bot_text(interrupt.end, reply_end + 0.1)
        print(
            json.dumps(
                {
                    "first_bot_audio": round(first_audio.t, 2),
                    "barge_start": round(interrupt.start, 2),
                    "barge_end": round(interrupt.end, 2),
                    "interruption_frames": [round(e.t, 2) for e in interruptions],
                    "barge_start_to_last_audio_s": round(last_interrupted - interrupt.start, 3),
                    "barge_end_to_answer_audio_s": None
                    if answer_audio is None
                    else round(answer_audio - interrupt.end, 3),
                    "heard": session.user_finals(interrupt.start),
                    "interrupted_reply": session.bot_text(asked.end, interrupt.start),
                    "answer": answer,
                },
                ensure_ascii=False,
            )
        )
    assert not stopped_before_barge, "the bot finished before the barge-in started"
    assert interruptions, "no interruption reached the client"
    assert interruptions[0].t < interrupt.end, "interrupted only after the user finished"
    assert answer_audio is not None and answer, "the new utterance was not answered"


async def test_filler_does_not_interrupt(http: aiohttp.ClientSession):
    """Backchannel: a lone "嗯" while the bot speaks is below interrupt_min_chars and is ignored."""
    question = "详细介绍一下长城的历史"
    filler_pcm = await synthesize(http, "嗯", seed=FILLER_SEED)
    async with voice_session(E2E_URL, "filler") as session:
        asked = await session.say(question, await synthesize(http, question))
        first_audio = await session.wait_for("audio", asked.end, timeout=30)
        await asyncio.sleep(max(0.0, first_audio.t + 1.5 - session.now()))
        filler = await session.say("嗯", filler_pcm)
        reply_end = await session.wait_reply_done(asked.end)
        await asyncio.sleep(4)
        print("\n" + session.timeline())
        stopped_before_filler = session.find("bot-stopped-speaking", first_audio.t, filler.end)
        interruptions = session.find("interruption", asked.end)
        llm_runs = session.find("bot-llm-started", asked.end)
        print(
            json.dumps(
                {
                    "filler": [round(filler.start, 2), round(filler.end, 2)],
                    "reply_audio": [round(first_audio.t, 2), round(reply_end, 2)],
                    "interim_after_filler": [
                        e.data["text"]
                        for e in session.find(
                            "user-transcription", filler.start, match=interim_only
                        )
                    ],
                    "final_after_filler": session.user_finals(filler.start),
                    "interruption_frames": [round(e.t, 2) for e in interruptions],
                    "llm_runs": [round(e.t, 2) for e in llm_runs],
                    "reply": session.bot_text(asked.end),
                },
                ensure_ascii=False,
            )
        )
    assert not stopped_before_filler, "the bot finished before the filler ended"
    assert session.find("user-transcription", filler.start), "the filler was never transcribed"
    assert not interruptions, f"filler interrupted the bot at {[e.t for e in interruptions]}"
    assert len(llm_runs) == 1, f"filler started another reply: {[e.t for e in llm_runs]}"


async def exercise_delegation(http: aiohttp.ClientSession, session: VoiceSession) -> Event:
    """Check acceptance, incremental pages, chat during execution and spoken completion."""
    request = "帮我做两页介绍太阳系的幻灯片，用于小学生科普，其他细节你决定，直接开始"
    asked = await session.say(request, await synthesize(http, request))
    submission = await session.wait_for(
        "server-message",
        asked.start,
        timeout=60,
        match=lambda d: accepted_submission(d) is not None,
    )
    result = accepted_submission(submission.data)
    assert result is not None
    agent, task_id = result["agent"], result["task_id"]
    # Confirmation speech precedes dispatch and may finish before acceptance arrives.
    confirmation_end = await session.wait_reply_done(asked.start)
    confirmation = session.bot_text(asked.start, confirmation_end + 0.1)
    assert confirmation and first_audio_after(session, asked.start) is not None
    first_page = await session.wait_for(
        "server-message",
        asked.start,
        timeout=180,
        match=lambda d: bool(html_pages(d, agent, task_id)),
    )
    task_events = session.find(
        "server-message",
        asked.start,
        match=lambda d: task_update(d, agent, task_id) is not None,
    )
    assert task_events, "no Task snapshots reached the UI"
    assert task_state(task_events[-1].data["task"]) not in TERMINAL_STATES, (
        "Task finished before concurrent-chat acceptance could be exercised"
    )
    chat = "一加一等于几"
    chatted = await session.say(chat, await synthesize(http, chat))
    chat_end = await session.wait_reply_done(chatted.end)
    chat_answer = session.bot_text(chatted.end, chat_end + 0.1)
    assert any(ch in chat_answer for ch in ("二", "2", "两")), chat_answer

    completed = await wait_for_task_terminal(session, submission, asked.start)
    task = completed.data["task"]
    assert task_state(task) == "completed", task["status"]
    assert first_page.t < completed.t, "no incremental HTML arrived before Task completion"
    await session.wait_for(
        "server-message",
        asked.start,
        timeout=60,
        match=lambda d: len(html_pages(d, agent, task_id)) == 2,
    )
    timeline = TimelineRecords()
    timeline.update(task)
    replies = [n for n in timeline.notifications.values() if n["level"] == "respond"]
    assert len(replies) == 1, "the first visible content should request one response per Task"

    completion = await wait_for_announcement(session, completed.t - 1.0, timeout=90)
    completion_end = await session.wait_reply_done(completion.t)
    assert session.bot_text(completion.t, completion_end + 0.1)
    print("\n" + session.timeline(asked.start))
    print(
        json.dumps(
            {
                "agent": agent,
                "task_id": task_id,
                "context_id": result["context_id"],
                "confirmation": confirmation,
                "chat_answer": chat_answer,
                "first_page_s": first_page.t - asked.end,
                "completed_s": completed.t - asked.end,
                "completion_text": session.bot_text(completion.t, completion_end + 0.1),
            },
            ensure_ascii=False,
        )
    )
    return submission


async def test_delegation_progress_and_chat(
    http: aiohttp.ClientSession, delegation_session: VoiceSession
):
    await exercise_delegation(http, delegation_session)


async def test_follow_up_edit_same_context(
    http: aiohttp.ClientSession, delegation_session: VoiceSession
):
    """An edit creates a new Task on the same Agent and A2A Context."""
    session = delegation_session
    prior = session.find("server-message", 0.0, match=lambda d: accepted_submission(d) is not None)
    first = prior[0] if prior else await exercise_delegation(http, session)
    original = accepted_submission(first.data)
    assert original is not None
    edit = "把第二页的标题改短一点，其他不变，直接修改"
    asked = await session.say(edit, await synthesize(http, edit))
    submission = await session.wait_for(
        "server-message",
        asked.start,
        timeout=60,
        match=lambda d: accepted_submission(d) is not None,
    )
    result = accepted_submission(submission.data)
    assert result is not None
    assert result["agent"] == original["agent"]
    assert result["context_id"] == original["context_id"]
    assert result["task_id"] != original["task_id"]
    completed = await wait_for_task_terminal(session, submission, asked.start)
    assert task_state(completed.data["task"]) == "completed"
    await session.wait_for(
        "server-message",
        asked.start,
        timeout=60,
        match=lambda d: bool(html_pages(d, result["agent"], result["task_id"])),
    )
    completion = await wait_for_announcement(session, completed.t - 1.0, timeout=90)
    completion_end = await session.wait_reply_done(completion.t)
    assert session.bot_text(completion.t, completion_end + 0.1)
    print("\n" + session.timeline(asked.start))


@pytest.mark.skipif(not FAILING_URL, reason="INTERAX_VOICE_E2E_FAILING_URL is not set")
async def test_submission_failure_is_spoken(http: aiohttp.ClientSession):
    """An unconfirmed A2A submission produces an honest spoken error."""
    request = "帮我做两页介绍太阳系的幻灯片，用于小学生科普，其他细节你决定，直接开始"
    async with voice_session(FAILING_URL, "submission_failure") as session:
        asked = await session.say(request, await synthesize(http, request))
        stopped = await session.wait_for(
            "llm-function-call-stopped",
            asked.start,
            timeout=60,
            match=lambda d: (
                d.get("function_name") == "send_message"
                and d.get("result", {}).get("status") == "error"
            ),
        )
        reply_end = await session.wait_reply_done(stopped.t)
        reply = session.bot_text(stopped.t, reply_end + 0.1)
        print("\n" + session.timeline())
    assert not session.find(
        "server-message", asked.start, match=lambda d: accepted_submission(d) is not None
    )
    assert any(word in reply for word in FAILURE_WORDS), reply
