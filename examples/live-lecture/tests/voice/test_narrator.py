"""A lecture the backend wrote is spoken step by step, in time with its pages."""

import asyncio
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("pipecat")

import time
from collections.abc import AsyncGenerator, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from itertools import chain
from typing import Any, cast
from unittest.mock import Mock

import aiohttp
import httpx
import interax_live_lecture.narrator as narrator_module
from a2a.types import a2a_pb2 as pb
from aiohttp import web
from interax_live_lecture.application import lecture_application
from interax_live_lecture.config import Course, LectureConfig, VoiceConfig
from interax_live_lecture.material import listed
from interax_live_lecture.narration import NARRATION_EXTENSION, Narration, NarrationUpdated
from interax_live_lecture.narrator import (
    BOARD_LINE,
    BRIDGES,
    END_LINE,
    GOTO_LEAD,
    KEEP_PROMISE_PROMPT,
    KEEP_START_PROMPT,
    LEADS,
    LEAVING_OFF,
    MODEL_REPLY_TEXT,
    NOT_CHANGED_LINE,
    NOTHING_ADDED_LINE,
    NOTHING_CHANGED_LINE,
    NUDGE_LINE,
    PAUSE_LINE,
    PROMISE,
    RESUME_QUESTION,
    RETURN_LINE,
    SHOW_LINE,
    SKIP_LEAD,
    STALL_LINE,
    WAIT_LINES,
    LectureNarrator,
    NarrationStepEndFrame,
    spoken_command,
)
from interax_live_lecture.prepared import PREPARATION_REPORT_PREFIX
from openai.types.chat import ChatCompletionToolMessageParam, ChatCompletionUserMessageParam
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EagerEndOfTurnCancelFrame,
    EndFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallFromLLM,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMAssistantPushAggregationFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMAssistantAggregator,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.filters.identity_filter import IdentityFilter
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi import RTVIServerMessageFrame
from pipecat.processors.frameworks.rtvi.frames import (
    RTVIClientMessageFrame,
    RTVIConfigureObserverFrame,
)
from pipecat.services.llm_service import FunctionCallParams, LLMService
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.workers.runner import WorkerRunner

from a2a_adapters import MESSAGE_IDEMPOTENCY_EXTENSION
from interax_voice.application import SessionExtension, VoiceApplication, VoiceSession
from interax_voice.backend.client import A2AConnection
from interax_voice.backend.interface import BackendInterface
from interax_voice.backend.processor import BackendTaskProcessor
from interax_voice.backend.renderable_html import HTML_EXTENSION
from interax_voice.backend.timeline import TIMELINE
from interax_voice.config import A2AConfig, TurnConfig
from interax_voice.conversations import ConversationRecorder, ConversationStore, new_conversation
from interax_voice.live import LLMResponsePendingFrame
from interax_voice.pipeline import (
    FUNCTION_CALL_REPORT_LEVEL,
    create_pipeline,
    create_start_strategies,
)
from tests.voice.test_pipeline import (
    CONNECT_WAIT,
    FRAME_SECS,
    LLM_KEY_ENV,
    PIPELINE_PARAMS,
    FakeASR,
    FakeInterax,
    FakeModels,
    FakeTransport,
    fake_upstreams,
    script_smart_turn,
    search_result,
    silence,
    utterance,
)
from tests.voice.test_search import FakeSearch

ASK = "给我讲讲勾股定理，我初二，直接讲"
LEAD = "好，我来讲。"
DELEGATE = ("send_message", {"agent": "interax", "message": "给初二学生讲勾股定理"})
HTML_ID = "urn:uuid:11111111-1111-1111-1111-111111111111"
# After the request, how long until the first step of page 2 is being said: the model's lead-in
# (two seconds), a breath, the opening (two seconds) and the page turn.
INTO_PAGE_TWO = 5.8


@pytest.fixture(autouse=True)
def session_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(LLM_KEY_ENV, "test-key")
    script_smart_turn(monkeypatch, complete=True)


def step(page: str, index: int, text: str, **more: Any) -> dict[str, Any]:
    return {
        "id": f"{page}:{index}:{abs(hash(text)) % 10**6}",
        "pageId": page,
        "pageTitle": f"第{int(page) + 1}页",
        "step": index,
        "text": text,
        **more,
    }


LECTURE = [step("0", 0, "开场。"), step("1", 1, "第一点。"), step("1", 2, "第二点。")]


class LectureBackend(FakeInterax):
    """A backend whose Task carries pages and their narration, finished after ``done_s``."""

    def __init__(self, steps: list[dict[str, Any]], *, done_s: float = 0.6, ready_s: float = 0.2):
        super().__init__()
        self.steps, self.done_s, self.ready_s = steps, done_s, ready_s
        # The record a page was drawn from, by page id, for the pages that carry one.
        self.sources: dict[str, str] = {}
        self.deleted_pages: list[str] = []
        self.sent_at = 0.0
        self.extensions_seen: list[str] = []
        self.history: list[dict[str, Any]] = []
        self.board_version = 0
        self.board_pages: dict[str, str] = {}

    async def card(self, request: web.Request) -> web.Response:
        response = await super().card(request)
        card = __import__("json").loads(response.body)
        card["capabilities"] = {
            "extensions": [
                {"uri": uri, "required": False}
                for uri in (HTML_EXTENSION, TIMELINE, NARRATION_EXTENSION)
            ]
        }
        card["defaultOutputModes"] = ["text/plain", "application/json", "application/x-ndjson"]
        return web.json_response(card)

    async def rpc(self, request: web.Request) -> web.Response:
        data = await request.json()
        self.extensions_seen.append(request.headers.get("A2A-Extensions", ""))
        if data["method"] == "SendMessage":
            self.sent_at = time.monotonic()
            self.calls.append((data["method"], data["params"]["message"]["parts"][0]["text"]))
        elapsed = time.monotonic() - self.sent_at
        done = data["method"] != "SendMessage" and elapsed >= self.done_s
        pages = list(dict.fromkeys(entry["pageId"] for entry in self.steps))
        titles = {entry["pageId"]: entry["pageTitle"] for entry in self.steps}
        artifacts: list[dict[str, Any]] = []
        if data["method"] != "SendMessage" and elapsed >= self.ready_s:
            # The browser takes the first snapshot at a version, as does narration.
            if titles != self.board_pages or not self.board_version:
                self.board_version += 1
                self.board_pages = titles
            artifacts = [
                {
                    "artifactId": "presentation",
                    "extensions": [HTML_EXTENSION],
                    "parts": [
                        {
                            "mediaType": "application/json",
                            "data": {
                                "htmlId": HTML_ID,
                                "htmlVersion": self.board_version,
                                "pages": [
                                    {
                                        "id": page,
                                        "title": titles[page],
                                        "html": "<p>x</p>",
                                    }
                                    for page in pages
                                ],
                            },
                        }
                    ],
                },
                {
                    "artifactId": "narration",
                    "extensions": [NARRATION_EXTENSION],
                    "parts": [
                        {
                            "mediaType": "application/json",
                            "data": {
                                "narrationId": "urn:uuid:2",
                                "htmlId": HTML_ID,
                                "steps": self.steps,
                                "complete": done,
                                **(
                                    {"deletedPageIds": self.deleted_pages}
                                    if self.deleted_pages
                                    else {}
                                ),
                                "pages": [
                                    {
                                        "pageId": page,
                                        "title": titles[page],
                                        "shows": f"第{int(page) + 1}页上写着的内容",
                                        **(
                                            {"source": self.sources[page]}
                                            if page in self.sources
                                            else {}
                                        ),
                                    }
                                    for page in pages
                                ],
                            },
                        }
                    ],
                },
                {
                    "artifactId": "notifications",
                    "extensions": [TIMELINE],
                    "parts": [
                        {
                            "mediaType": "application/x-ndjson",
                            "text": '{"seq":1,"level":"respond","text":"首份页面成果已可展示。",'
                            '"artifacts":[{"artifactId":"presentation"}]}\n',
                        }
                    ],
                },
            ]
        task = {
            "id": "t1",
            "contextId": "ctx1",
            "status": {"state": "TASK_STATE_" + ("COMPLETED" if done else "WORKING")},
            "artifacts": artifacts,
            "history": self.history,
        }
        result = {"task": task} if data["method"] == "SendMessage" else task
        return web.json_response({"jsonrpc": "2.0", "id": data["id"], "result": result})


class Notes:
    """Stands where a bare narrator sends its notes to the model, and keeps them."""

    def __init__(self) -> None:
        self.frames: list[Any] = []

    async def queue_frame(self, frame: Frame) -> None:
        self.frames.append(frame)


async def told_nothing(message: dict[str, Any]) -> None:
    """Stands where a bare narrator tells the page things no test looks at."""


def taught(models: FakeModels) -> list[str]:
    """What was sent to be spoken, without the line that closes a lecture."""
    return [text for text in models.speech_inputs if text != END_LINE]


def server_messages(transport: FakeTransport, kind: str) -> list[dict[str, Any]]:
    return [
        message["data"]
        for message in transport.output_transport.messages
        if message.get("type") == "server-message" and message["data"].get("type") == kind
    ]


def silence_until_said(models: FakeModels, text: str, *, then: float) -> Iterator[Frame]:
    """Silent microphone audio until ``text`` has been sent to the voice and ``then`` seconds
    more have passed. What follows lands at that point of the lecture however long each
    frame takes to send; counted in frames, a busy machine let the lecture run ahead of it."""
    started = time.monotonic()
    while text not in models.speech_inputs or time.monotonic() < (
        models.speech_times[models.speech_inputs.index(text)] + then
    ):
        assert time.monotonic() - started < 30.0, f"{text!r} was never sent to the voice"
        yield from silence(FRAME_SECS)


async def lecture_session(
    backend: LectureBackend,
    models: FakeModels,
    frames: Iterable[Frame],
    finals: list[str] | None = None,
    *,
    application: VoiceApplication | None = None,
    search: FakeSearch | None = None,
) -> FakeTransport:
    asr = FakeASR(finals=finals or [ASK], interims={})
    transport = FakeTransport()
    async with (
        fake_upstreams(asr, models, backend, search) as config,
        aiohttp.ClientSession() as http,
    ):
        config = VoiceConfig.model_validate(config.model_dump())
        await run_test(
            create_pipeline(
                config,
                transport,
                http,
                "client:1",
                conversation_language="zh",
                application=application or lecture_application(config.lecture),
            ),
            # run_test sends the frames one by one as it iterates over them, so frames made
            # as the session goes can wait for what has happened in it.
            frames_to_send=cast(
                "Sequence[Frame]",
                chain(
                    [
                        RTVIConfigureObserverFrame(
                            function_call_report_level=FUNCTION_CALL_REPORT_LEVEL
                        ),
                        SleepFrame(sleep=CONNECT_WAIT),
                    ],
                    frames,
                ),
            ),
            pipeline_params=PIPELINE_PARAMS,
            enable_rtvi=True,
        )
    return transport


@pytest.mark.parametrize("first_tool", ["lecture_control", "web_search"])
async def test_pausing_the_lecture_does_not_cancel_a_search_in_the_same_turn(
    first_tool: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_returned = asyncio.Event()
    opening_spoken = asyncio.Event()
    search_answer_spoken = asyncio.Event()
    answer = "上海今天多云。"

    class OrderedSearch(FakeSearch):
        async def search(self, request: web.Request) -> web.Response:
            if first_tool == "lecture_control":
                await first_returned.wait()
            return await super().search(request)

    class ObservedModels(FakeModels):
        async def speech(self, request: web.Request) -> web.StreamResponse:
            response = await super().speech(request)
            if self.speech_inputs[-1] == "开场。":
                opening_spoken.set()
            elif self.speech_inputs[-1] == answer:
                search_answer_spoken.set()
            return response

    search = OrderedSearch([search_result(1)])
    models = ObservedModels(
        [
            DELEGATE,
            [("lecture_control", {"action": "pause"}), ("web_search", {"query": "上海天气"})],
            answer,
        ]
    )

    original_control = LectureNarrator.control

    async def control(narrator: LectureNarrator, action: str, **kwargs: Any) -> dict[str, Any]:
        if action == "pause" and first_tool == "web_search":
            await first_returned.wait()
        return await original_control(narrator, action, **kwargs)

    monkeypatch.setattr(LectureNarrator, "control", control)
    application = lecture_application(VoiceConfig().lecture)
    create_session = application.create_session
    completions: list[str] = []

    def capture(session: VoiceSession) -> SessionExtension:
        async def result(model: FrameProcessor, frame: Frame) -> None:
            if isinstance(frame, FunctionCallResultFrame) and frame.function_name in {
                "lecture_control",
                "web_search",
            }:
                completions.append(frame.function_name)
                if frame.function_name == first_tool:
                    first_returned.set()

        session.llm.add_event_handler("on_after_push_frame", result)
        return create_session(session)

    application.create_session = capture
    asr = FakeASR(finals=[ASK, "先暂停，再帮我查上海天气"], interims={})
    transport = FakeTransport()
    async with (
        fake_upstreams(asr, models, LectureBackend(LECTURE), search) as config,
        aiohttp.ClientSession() as http,
    ):
        worker = PipelineWorker(
            create_pipeline(
                VoiceConfig.model_validate(config.model_dump()),
                transport,
                http,
                "client:1",
                conversation_language="zh",
                application=application,
            ),
            params=PIPELINE_PARAMS,
        )

        runner = WorkerRunner()
        await runner.add_workers(worker)
        ready = asyncio.Event()

        @worker.event_handler("on_pipeline_started")
        async def started(*_: Any) -> None:
            ready.set()

        async def drive() -> None:
            await ready.wait()
            for spoken in (opening_spoken, search_answer_spoken):
                for frame in chain(utterance(), silence(1)):
                    if isinstance(frame, SleepFrame):
                        await asyncio.sleep(frame.sleep)
                    else:
                        await worker.queue_frame(frame)
                await spoken.wait()
            await worker.queue_frame(EndFrame())

        running = asyncio.create_task(runner.run())
        try:
            await asyncio.wait_for(drive(), timeout=15)
            await asyncio.wait_for(running, timeout=5)
        finally:
            if not running.done():
                await runner.cancel()
                await running
    assert completions[0] == first_tool
    assert set(completions) == {"lecture_control", "web_search"}
    assert len(search.requests) == 1
    assert [event["outcome"] for event in server_messages(transport, "web-search")] == ["ok"]
    assert "上海天气" in str(models.chat_requests[-1]["messages"])
    assert answer in models.speech_inputs
    assert len(models.chat_requests) == 3
    assert server_messages(transport, "lecture_state")[-1]["state"] == "paused"


@pytest.mark.parametrize("state", ["completed", "working"])
async def test_fast_handoff_speaks_the_prepared_task_without_a_model_reply(state: str) -> None:
    working = state == "working"
    prepared = [*LECTURE[:1], *({**entry, "turn": 1} for entry in LECTURE[1:])]
    backend = LectureBackend(
        prepared[:1] if working else prepared, ready_s=0, done_s=float("inf") if working else 0
    )
    backend.history = [
        {
            "messageId": f"prep-{turn}",
            "role": "ROLE_USER",
            "parts": [{"text": goal}],
            "metadata": {"preparation": True},
        }
        for turn, goal in enumerate(["准备开篇", "预备补充例子"])
    ]
    models = FakeModels(
        replies=[
            ("get_task", {"agent": "interax", "task_id": "t1", "context_id": "ctx1"}),
            "不该复述讲稿。",
        ]
    )
    application = lecture_application(VoiceConfig().lecture)
    create_session = application.create_session
    receipts: dict[str, tuple[str, bool | None, bool]] = {}
    extensions: list[SessionExtension] = []

    def capture_session(session: VoiceSession) -> SessionExtension:
        extension = create_session(session)
        extensions.append(extension)

        async def capture_result(model: FrameProcessor, frame: Frame) -> None:
            if not isinstance(frame, FunctionCallResultFrame) or frame.function_name != "get_task":
                return
            assert extension.task_is_spoken is not None
            receipts[frame.tool_call_id] = (
                frame.result["task_state"],
                frame.properties.run_llm if frame.properties else None,
                extension.task_is_spoken(("interax", "t1")),
            )

        session.llm.add_event_handler("on_before_push_frame", capture_result)
        return extension

    application.create_session = capture_session

    def frames() -> Iterator[Frame]:
        yield from utterance()
        if not working:
            yield from silence_until_said(models, "开场。", then=0.5)
            return
        yield from silence_until_said(models, "开场。", then=0)
        backend.steps = prepared
        yield from silence_until_said(models, "第一点。", then=0.5)

    transport = await lecture_session(backend, models, frames(), application=application)

    assert receipts == {"call-1": (state, False, True)}
    assert extensions[0].flush_task_events is not None
    assert len(models.chat_requests) == 1
    assert backend.calls == []
    assert taught(models)[0] == "开场。"
    if working:
        assert taught(models)[:2] == ["开场。", "第一点。"]
    cues = server_messages(transport, "lecture_cue")
    assert (cues[0]["pageId"], cues[0]["step"]) == ("0", 0)


async def test_clarification_with_blocked_delegation_does_not_announce_a_board() -> None:
    backend = LectureBackend(LECTURE)
    question = "你现在上几年级？"
    models = FakeModels(
        replies=[DELEGATE],
        before_tool_reply=f"<needs_clarification>{question}",
    )

    transport = await lecture_session(backend, models, [*utterance(), *silence(9.0)])

    assert backend.calls == []
    assert len(models.chat_requests) == 1
    assert models.speech_inputs == [question]
    assert not server_messages(transport, "lecture_cue")


async def test_streamed_delegation_instruction_does_not_reach_tts() -> None:
    question = "你现在上几年级？"
    followup = "之前学过条件概率吗？"
    models = FakeModels(
        replies=[
            f"<needs_clarification>{question}\n已经问过学习者，直接开讲，不要再提问。\n{followup}"
        ]
    )
    backend = LectureBackend(LECTURE)

    await lecture_session(backend, models, [*utterance(), *silence(7.0)])

    assert models.speech_inputs == [question, followup]
    assert backend.calls == []


async def test_the_lecture_is_spoken_step_by_step_without_a_model_round():
    backend = LectureBackend(LECTURE)
    models = FakeModels(replies=[DELEGATE, "不该说这句。"], before_tool_reply=LEAD)

    transport = await lecture_session(backend, models, [*utterance(), *silence(14.0)])

    assert NARRATION_EXTENSION in backend.extensions_seen[-1]
    # After the last step the system closes the lecture itself, so the silence is not a question.
    assert models.speech_inputs == [LEAD, "开场。", "第一点。", "第二点。", END_LINE]
    # The pages and the completion are covered by the narration: the model is not asked again.
    assert len(models.chat_requests) == 1
    cues = server_messages(transport, "lecture_cue")
    assert [(cue["pageId"], cue["step"]) for cue in cues] == [("0", 0), ("1", 1), ("1", 2)]
    assert all(cue["htmlId"] == HTML_ID and cue["taskId"] == "t1" for cue in cues)
    states = [message["state"] for message in server_messages(transport, "lecture_state")]
    assert states == ["playing", "ended"]


async def test_the_next_step_of_a_page_is_synthesised_ahead_so_that_it_follows_at_once():
    backend = LectureBackend(LECTURE)
    models = FakeModels(replies=[DELEGATE], before_tool_reply=LEAD)

    await lecture_session(backend, models, [*utterance(), *silence(14.0)])

    asked = dict(zip(models.speech_inputs, models.speech_times, strict=True))
    # A sentence is two seconds of audio. The page turn waits for the opening to be said;
    # the second step of that page is requested while its first step is still being said.
    assert asked["第一点。"] - asked["开场。"] >= 2.0
    assert asked["第二点。"] - asked["第一点。"] < 1.5


async def test_a_wait_is_filled_when_the_model_delegates_without_a_word():
    backend = LectureBackend(LECTURE, done_s=6.0, ready_s=5.0)
    models = FakeModels(replies=[DELEGATE])

    await lecture_session(backend, models, [*utterance(), *silence(16.0)])

    assert models.speech_inputs[0] in WAIT_LINES
    assert taught(models)[1:] == ["开场。", "第一点。", "第二点。"]


async def test_the_learner_interrupts_and_the_lecture_waits_for_permission_to_resume():
    backend = LectureBackend(LECTURE)
    models = FakeModels(replies=[DELEGATE, "因为直角才成立。"], before_tool_reply=LEAD)

    def frames() -> Iterator[Frame]:
        yield from utterance()
        yield from silence(INTO_PAGE_TWO)
        yield from utterance()
        yield from silence(9.0)
        assert taught(models)[-2:] == ["因为直角才成立。", RESUME_QUESTION]
        yield from utterance()
        yield from silence(12.0)

    transport = await lecture_session(
        backend,
        models,
        frames(),
        finals=[ASK, "为什么一定要直角", "额，好的"],
    )

    said = taught(models)
    assert said[:3] == [LEAD, "开场。", "第一点。"]
    # The page is told what the lecture is doing meanwhile: hearing the learner, answering.
    states = [message["state"] for message in server_messages(transport, "lecture_state")]
    assert states == ["playing", "listening", "answering", "paused", "playing", "ended"]
    answered = said.index("因为直角才成立。")
    # The cut step is picked up only after the learner accepts the invitation.
    assert said[answered + 1 :] == [RESUME_QUESTION, LEADS["resume"] + "第一点。", "第二点。"]
    assert len(models.chat_requests) == 2
    # What was narrated is in the conversation the model answers from.
    context = __import__("json").dumps(models.chat_requests[1]["messages"], ensure_ascii=False)
    assert "开场。" in context
    prompt = models.chat_requests[1]["messages"][0]["content"]
    assert "避免把“额”“呃”“那个”当成开场或填充词" in prompt
    assert "自然地用一次“额”" not in prompt


@pytest.mark.parametrize("finish", ["spoken", "silent", "interrupted"])
async def test_resume_invitation_waits_for_reply_at_the_output(finish: str) -> None:
    now = [100.0]
    voice = Notes()
    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, voice),
        user_aggregator=cast(Any, Notes()),
        emit=told_nothing,
        clock=lambda: now[0],
        enable_direct_mode=True,
    )
    data = {"htmlId": HTML_ID, "steps": LECTURE, "complete": True}
    await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 1, data=data))
    await narrator._set_state("playing")
    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    start = LLMFullResponseStartFrame()
    # The model is done, but its response markers are still queued behind synthesis/output.
    await narrator.on_model_frame(narrator, start)
    now[0] += 4.0
    await narrator._advance()
    assert voice.frames == []

    if finish == "interrupted":
        await narrator.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
    else:
        await narrator.process_frame(start, FrameDirection.DOWNSTREAM)
        if finish == "spoken":
            await narrator.process_frame(BotStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await narrator.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
        if finish == "spoken":
            now[0] += 3.0
            await narrator._advance()
            assert voice.frames == []
            await narrator.process_frame(BotStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)

    now[0] += 3.0
    await narrator._advance()
    assert [frame.text for frame in voice.frames if isinstance(frame, TTSSpeakFrame)] == [
        RESUME_QUESTION
    ]


@pytest.mark.parametrize("with_model_hook", [True, False])
async def test_reply_end_releases_only_its_own_turn_and_consent_resumes(
    with_model_hook: bool,
) -> None:
    now = [100.0]
    voice = Notes()
    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, voice),
        user_aggregator=cast(Any, Notes()),
        emit=told_nothing,
        clock=lambda: now[0],
        enable_direct_mode=True,
    )
    await narrator._on_narration(
        NarrationUpdated(
            "a",
            "t1",
            "narration",
            1,
            data={"htmlId": HTML_ID, "steps": LECTURE, "complete": True},
        )
    )
    await narrator._advance()
    assert isinstance(marker := voice.frames[-1], NarrationStepEndFrame)
    await narrator.process_frame(marker, FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)

    first, second = LLMFullResponseStartFrame(), LLMFullResponseStartFrame()
    if with_model_hook:
        await narrator.on_model_frame(narrator, first)
    await narrator.process_frame(first, FrameDirection.DOWNSTREAM)
    if with_model_hook:
        await narrator.on_model_frame(narrator, second)
    else:
        await narrator.process_frame(second, FrameDirection.DOWNSTREAM)
    await narrator.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
    now[0] += 4
    await narrator._advance()
    assert [frame.text for frame in voice.frames if isinstance(frame, TTSSpeakFrame)] == ["开场。"]

    if with_model_hook:
        await narrator.process_frame(second, FrameDirection.DOWNSTREAM)
    await narrator.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
    now[0] += 3
    await narrator._advance()
    assert isinstance(invite := voice.frames[-1], TTSSpeakFrame) and invite.text == RESUME_QUESTION
    assert await narrator.command("额，好的")
    now[0] += 1
    await narrator._advance()
    assert isinstance(next_line := voice.frames[-2], TTSSpeakFrame)
    assert next_line.text == LEADS["resume"] + "第一点。"


async def test_resume_invitation_waits_for_live_first_output() -> None:
    now = [100.0]
    voice = Notes()
    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, voice),
        user_aggregator=cast(Any, Notes()),
        emit=told_nothing,
        clock=lambda: now[0],
        enable_direct_mode=True,
    )
    await narrator._on_narration(
        NarrationUpdated("a", "t1", "narration", 1, data={"htmlId": HTML_ID, "steps": LECTURE})
    )
    await narrator._set_state("playing")
    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.on_model_frame(narrator, LLMResponsePendingFrame(pending=True))
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    now[0] += 5
    await narrator._advance()
    assert voice.frames == []

    start = LLMFullResponseStartFrame()
    await narrator.on_model_frame(narrator, start)
    await narrator.on_model_frame(narrator, LLMResponsePendingFrame(pending=False))
    await narrator.process_frame(start, FrameDirection.DOWNSTREAM)
    await narrator.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
    now[0] += 3
    await narrator._advance()
    assert [frame.text for frame in voice.frames if isinstance(frame, TTSSpeakFrame)] == [
        RESUME_QUESTION
    ]


async def test_slow_first_audio_finishes_before_the_resume_invitation():
    reply = "因为直角才成立。"

    class SlowAnswer(FakeModels):
        async def speech(self, request: web.Request) -> web.StreamResponse:
            if (await request.json())["input"] == reply:
                await asyncio.sleep(4.0)
            return await super().speech(request)

    models = SlowAnswer(replies=[DELEGATE, reply], before_tool_reply=LEAD)
    transport = await lecture_session(
        LectureBackend(LECTURE),
        models,
        [*utterance(), *silence(INTO_PAGE_TWO), *utterance(), *silence(14.0)],
        finals=[ASK, "为什么一定要直角"],
    )

    said = taught(models)
    assert said[-2:] == [reply, RESUME_QUESTION]
    states = [message["state"] for message in server_messages(transport, "lecture_state")]
    assert states[-3:] == ["listening", "answering", "paused"]
    assert models.speech_times[-1] - models.speech_times[-2] >= 2.0


@pytest.mark.parametrize("reply", ["哪一页？", "对。"])
async def test_the_same_words_from_system_and_model_have_distinct_provenance(reply: str) -> None:
    now = [100.0]
    voice, model = Notes(), Notes()

    async def delegate(params: FunctionCallParams) -> None:
        pytest.fail(f"Unexpected delegation: {params.function_name}")

    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, voice),
        user_aggregator=cast(Any, model),
        emit=told_nothing,
        clock=lambda: now[0],
        delegate=delegate,
    )
    context = LLMContext()
    aggregator = LLMAssistantAggregator(context)
    aggregator.add_event_handler("on_before_process_frame", narrator.on_assistant_frame)
    checks: asyncio.Queue[tuple[str, bool]] = asyncio.Queue()

    async def checked(processor: FrameProcessor, message: AssistantTurnStoppedMessage) -> None:
        await narrator.on_assistant_turn_stopped(processor, message)
        if message.content:
            recovery_prompted = any(
                frame.messages[0]["content"] == KEEP_PROMISE_PROMPT for frame in model.frames
            )
            checks.put_nowait((message.content, recovery_prompted))

    aggregator.add_event_handler("on_assistant_turn_stopped", checked)
    await narrator._on_narration(
        NarrationUpdated(
            "a",
            "t1",
            "narration",
            1,
            data={"htmlId": HTML_ID, "steps": LECTURE, "complete": True},
        )
    )
    await narrator._set_state("playing")
    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    if reply == "对。":
        await narrator.process_frame(
            RTVIServerMessageFrame(data={"type": "action_tag", "tag": "<send_requirement>"}),
            FrameDirection.DOWNSTREAM,
        )

    await narrator._speak(reply)
    model_source = IdentityFilter()
    model_source.add_event_handler("on_before_push_frame", narrator.on_model_frame)
    await run_test(
        Pipeline([model_source, aggregator]),
        frames_to_send=[
            TTSStartedFrame(),
            TTSTextFrame(reply, text_type=TextType.SENTENCE),
            LLMAssistantPushAggregationFrame(),
            LLMFullResponseStartFrame(),
            LLMTextFrame(reply),
            LLMFullResponseEndFrame(),
        ],
    )
    assert checks.get_nowait() == (reply, False)
    assert checks.get_nowait() == (reply, reply == "对。")
    assert [
        msg.get("content")
        for msg in context.messages
        if isinstance(msg, dict) and msg.get("role") == "assistant"
    ] == [reply, reply]
    if reply == "对。":
        assert model.frames[-1].messages[0]["content"] == KEEP_PROMISE_PROMPT
    else:
        now[0] += 5
        await narrator._advance()
        assert [frame.text for frame in voice.frames if isinstance(frame, TTSSpeakFrame)] == [reply]


class FixtureSpeechTTS(TTSService):
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        yield TTSAudioRawFrame(b"\x01\x00" * 480, sample_rate=24000, num_channels=1)


@pytest.mark.parametrize(
    ("model_text", "system_text", "invites_resume"),
    [
        ("", RESUME_QUESTION, True),
        ("这是回答。", RESUME_QUESTION, True),
        ("明白了吗？", "这是系统播报。", False),
    ],
)
async def test_only_model_text_can_suppress_resume_inside_a_real_tts_turn(
    model_text: str, system_text: str, invites_resume: bool
) -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    await playback.publish(1, LECTURE)
    await playback.finish_step("开场。")
    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)

    model = IdentityFilter()
    model.add_event_handler("on_before_push_frame", narrator.on_model_frame)
    context = LLMContext()
    aggregator = LLMAssistantAggregator(context)
    aggregator.add_event_handler("on_before_process_frame", narrator.on_assistant_frame)
    aggregator.add_event_handler("on_assistant_turn_stopped", narrator.on_assistant_turn_stopped)
    tts = FixtureSpeechTTS(
        push_start_frame=True,
        push_stop_frames=True,
        settings=TTSSettings(model=None, voice=None, language=None),
    )
    frames: list[Frame] = [LLMFullResponseStartFrame(), TTSSpeakFrame(system_text)]
    if model_text:
        frames.extend(LLMTextFrame(text) for text in (model_text[:2], model_text[2:]))
    frames.append(LLMFullResponseEndFrame())

    async def response_marker(processor: FrameProcessor, frame: Frame) -> None:
        if isinstance(frame, (LLMFullResponseStartFrame, LLMFullResponseEndFrame)):
            await narrator.process_frame(frame, FrameDirection.DOWNSTREAM)

    aggregator.add_event_handler("on_before_process_frame", response_marker)
    await run_test(Pipeline([model, tts, aggregator]), frames_to_send=frames)

    assert any(
        system_text in str(msg.get("content", ""))
        for msg in context.messages
        if isinstance(msg, dict) and msg.get("role") == "assistant"
    )
    await playback.advance(30)
    assert (RESUME_QUESTION in playback.spoken()) is invites_resume


async def test_the_model_is_given_the_courseware_and_where_the_learner_is():
    backend = LectureBackend(LECTURE)
    models = FakeModels(replies=[DELEGATE, "第二页讲的是结论。"], before_tool_reply=LEAD)

    await lecture_session(
        backend,
        models,
        # The question comes while the first step of page 2 is being said.
        [*utterance(), *silence(INTO_PAGE_TWO), *utterance(), *silence(12.0)],
        finals=[ASK, "第二页上有什么"],
    )

    context = __import__("json").dumps(models.chat_requests[1]["messages"], ensure_ascii=False)
    # Every page of the courseware in words, though page 2 has hardly been spoken of yet.
    assert "课件现在一共 2 页" in context
    assert (
        "1.《第1页》：第1页上写着的内容" in context and "2.《第2页》：第2页上写着的内容" in context
    )
    # And what the learner is looking at as they ask.
    assert "学习者现在看到的是课件第 2 页《第2页》（共 2 页）" in context


async def test_the_model_is_given_the_record_a_page_was_drawn_from():
    backend = LectureBackend(LECTURE)
    backend.sources = {"1": "页面记录里的勾三股四弦五"}
    models = FakeModels(replies=[DELEGATE, "第二页写着勾三股四弦五。"], before_tool_reply=LEAD)

    await lecture_session(
        backend,
        models,
        [*utterance(), *silence(INTO_PAGE_TWO), *utterance(), *silence(12.0)],
        finals=[ASK, "第二页上有什么"],
    )

    context = __import__("json").dumps(models.chat_requests[1]["messages"], ensure_ascii=False)
    # A page that carries its record is told as that record, the other in words.
    assert "2.《第2页》：页面记录里的勾三股四弦五" in context
    assert "1.《第1页》：第1页上写着的内容" in context
    assert "第2页上写着的内容" not in context


QUIZ = [
    step("0", 0, "开场。"),
    step(
        "1",
        1,
        "选哪个？",
        choice=[
            {"text": "甲", "right": False, "say": "不是这个。再想想。"},
            {"text": "乙", "right": True, "say": "答对了。"},
        ],
    ),
    step("2", 0, "接着讲。"),
]


def tap(option: int) -> RTVIClientMessageFrame:
    return RTVIClientMessageFrame(
        msg_id=f"m{option}", type="lecture-choice", data={"option": option}
    )


async def test_the_lecture_waits_on_a_question_until_the_right_choice_is_tapped():
    backend = LectureBackend(QUIZ)
    models = FakeModels(replies=[DELEGATE], before_tool_reply=LEAD)

    transport = await lecture_session(
        backend,
        models,
        [
            *utterance(),
            *silence(11.0),  # lead, opening and the question have been said; now it waits
            tap(0),
            *silence(3.5),
            tap(1),
            *silence(7.0),
        ],
    )

    assert taught(models) == [
        LEAD,
        "开场。",
        "选哪个？",
        "不是这个。再想想。",
        "答对了。",
        "接着讲。",
    ]
    states = server_messages(transport, "lecture_state")
    assert [message["state"] for message in states] == ["playing", "waiting", "playing", "ended"]
    assert states[1]["options"] == ["甲", "乙"]
    assert len(models.chat_requests) == 1


async def test_the_learner_answers_aloud_and_the_system_gives_the_verdict():
    backend = LectureBackend(QUIZ)
    models = FakeModels(
        replies=[DELEGATE, ("lecture_answer", {"option": 1})], before_tool_reply=LEAD
    )

    await lecture_session(
        backend,
        models,
        [*utterance(), *silence(11.0), *utterance(), *silence(12.0)],
        finals=[ASK, "我选乙"],
    )

    said = taught(models)
    assert said[:3] == [LEAD, "开场。", "选哪个？"]
    # The model also said something on the round that recorded the answer. The system drops
    # it before it is heard, gives the verdict in the page's own words and goes on.
    assert said[3:] == [LEAD, "答对了。", "接着讲。"]
    times = models.speech_times
    assert times[4] - times[3] < 1.0  # a sentence is two seconds of audio: it was cut short
    # The question and its options were given to the model before the learner answered.
    context = __import__("json").dumps(models.chat_requests[1]["messages"], ensure_ascii=False)
    assert "选择题" in context and "0: 甲" in context and "1: 乙" in context
    # The verdict comes from the system; the tool result asks for no further model round.
    assert len(models.chat_requests) == 2


async def test_the_learner_pauses_and_resumes_the_lecture():
    backend = LectureBackend(LECTURE)
    models = FakeModels(
        replies=[
            DELEGATE,
            ("lecture_control", {"action": "pause"}),
            ("lecture_control", {"action": "resume"}),
        ],
        before_tool_reply=LEAD,
    )

    transport = await lecture_session(
        backend,
        models,
        chain(
            utterance(),
            # Said while the first point is being said.
            silence_until_said(models, "第一点。", then=0.5),
            [*utterance(), *silence(6.0), *utterance(), *silence(12.0)],
        ),
        # Said in words no command list would hold, so the model has to work it out.
        finals=[ASK, "我想歇一会儿再听", "咱们往下进行"],
    )

    said = taught(models)
    paused = said.index(PAUSE_LINE)
    resumed = said.index(LEADS["resume"] + "第一点。")
    # The system confirms the pause itself and says nothing more until asked to go on; then
    # the step that was cut comes back, introduced, and the lecture continues.
    assert paused < resumed
    assert [text for text in said[paused + 1 : resumed] if text != LEAD] == []
    assert said[resumed + 1 :] == ["第二点。"]
    assert models.speech_times[resumed] - models.speech_times[paused] > 4.0
    states = [message["state"] for message in server_messages(transport, "lecture_state")]
    # The learner spoke over a step: the page shows that it is listening until the pause.
    assert states == ["playing", "listening", "paused", "playing", "ended"]


def press(action: str) -> RTVIClientMessageFrame:
    return RTVIClientMessageFrame(
        msg_id=f"c-{action}", type="lecture-control", data={"action": action}
    )


async def test_the_page_buttons_pause_and_resume_without_a_word_from_anyone():
    backend = LectureBackend(LECTURE)
    models = FakeModels(replies=[DELEGATE], before_tool_reply=LEAD)

    transport = await lecture_session(
        backend,
        models,
        # Pressed while the first step of page 2 is being said.
        [
            *utterance(),
            *silence(INTO_PAGE_TWO),
            press("pause"),
            *silence(5.0),
            press("resume"),
            *silence(9.0),
        ],
    )

    said = taught(models)
    assert PAUSE_LINE not in said
    first = said.index("第一点。")
    again = next(i for i in range(first + 1, len(said)) if said[i].endswith("第一点。"))
    # The voice stopped at once and stayed quiet while paused; the step that was cut is said
    # again, introduced, and the lecture goes on to its end.
    assert said[again] in [bridge + "第一点。" for bridge in BRIDGES]
    assert said[again + 1 :] == ["第二点。"]
    assert models.speech_times[again] - models.speech_times[first] > 5.0
    assert len(models.chat_requests) == 1
    states = [message["state"] for message in server_messages(transport, "lecture_state")]
    assert states == ["playing", "paused", "playing", "ended"]


async def test_the_learner_asks_for_the_next_page_and_hears_it_at_once():
    lecture = [step("0", 0, "开场。"), step("0", 1, "开场第二句。"), step("1", 0, "第二页。")]
    backend = LectureBackend(lecture)
    models = FakeModels(
        replies=[DELEGATE, ("lecture_control", {"action": "next"})], before_tool_reply=LEAD
    )

    await lecture_session(
        backend,
        models,
        # Asked for while the opening is being said.
        [*utterance(), *silence(5.0), *utterance(), *silence(9.0)],
        finals=[ASK, "这页不用讲了，我都会"],
    )

    said = taught(models)
    # The rest of the page is left out; the next page opens with the system's own confirmation.
    assert said[-1] == LEADS["next"] + "第二页。"
    assert "开场第二句。" not in said[said.index(LEAD, 1) :]


async def test_asking_for_the_next_page_says_so_when_points_are_left_out():
    lecture = [
        step("0", 0, "开场。"),
        step("1", 0, "第一点。"),
        step("1", 1, "第二点。"),
        step("1", 2, "第三点。"),
        step("2", 0, "第三页。"),
    ]
    backend = LectureBackend(lecture)
    models = FakeModels(replies=[DELEGATE], before_tool_reply=LEAD)

    transport = await lecture_session(
        backend,
        models,
        chain(
            utterance(),
            # Said while the first point of page 2 is being said: two points were never begun.
            silence_until_said(models, "第一点。", then=0.5),
            [*utterance(), *silence(9.0)],
        ),
        finals=[ASK, "下一页。"],
    )

    said = taught(models)
    assert said[-1] == SKIP_LEAD + "第三页。"
    # A point synthesised ahead and dropped was never said: the page was never shown it.
    told = [(cue["pageId"], cue["step"]) for cue in server_messages(transport, "lecture_cue")]
    assert ("1", 0) in told and ("1", 2) not in told and told[-1] == ("2", 0)


class BoardBackend(LectureBackend):
    """A lecture still being made that takes a follow-up into the same Task: the page it adds
    is ready ``extra_s`` after it was asked for and belongs to the Task's second request."""

    def __init__(self, steps: list[dict[str, Any]], extra: list[dict[str, Any]], extra_s: float):
        super().__init__(steps, done_s=3600.0)
        self.base, self.extra, self.extra_s = steps, extra, extra_s
        self.asked_at: float | None = None
        self.context_ids: list[str] = []

    async def rpc(self, request: web.Request) -> web.Response:
        data = await request.json()
        message = data["params"].get("message", {}) if data["method"] == "SendMessage" else {}
        if message.get("contextId"):
            self.asked_at = time.monotonic()
            self.calls.append((data["method"], message["parts"][0]["text"]))
            self.context_ids.append(message["contextId"])
            task = {"id": "t1", "contextId": "ctx1", "status": {"state": "TASK_STATE_WORKING"}}
            return web.json_response({"jsonrpc": "2.0", "id": data["id"], "result": {"task": task}})
        ready = self.asked_at is not None and time.monotonic() - self.asked_at >= self.extra_s
        self.steps = [*self.base, *self.extra] if ready else self.base
        # The Task ends once the page that was asked for has been made.
        self.done_s = 0.0 if ready else 3600.0
        return await super().rpc(request)


async def test_spoken_delete_request_removes_the_slide_and_waits_to_resume() -> None:
    class DeletingBackend(LectureBackend):
        async def rpc(self, request: web.Request) -> web.Response:
            data = await request.json()
            if data["method"] == "SendMessage":
                message = data["params"]["message"]
                if message.get("contextId") == "ctx1":
                    goal = message["parts"][0]["text"]
                    self.calls.append(("SendMessage", goal))
                    assert goal == "删除课件页 ID：1"
                    self.steps = [entry for entry in self.steps if entry["pageId"] != "1"]
                    self.deleted_pages = ["1"]
                    task = {
                        "id": "t1",
                        "contextId": "ctx1",
                        "status": {"state": "TASK_STATE_WORKING"},
                    }
                    return web.json_response(
                        {"jsonrpc": "2.0", "id": data["id"], "result": {"task": task}}
                    )
            return await super().rpc(request)

    backend = DeletingBackend([*LECTURE, step("2", 0, "剩下的一页。")], done_s=17.0)
    models = FakeModels(
        replies=[
            DELEGATE,
            "<needs_clarification>你想删哪一页？",
            ("lecture_delete_pages", {"pages": [2]}),
        ]
    )

    def frames() -> Iterator[Frame]:
        yield from utterance()
        yield from silence(1.8)
        yield from utterance()
        yield from silence(8.0)
        assert taught(models)[-1] == "你想删哪一页？"
        yield from utterance()
        yield from silence(6.0)
        assert taught(models)[-2:] == ["已删除 1 页。", RESUME_QUESTION]
        yield press("resume")
        yield from silence(8.0)

    transport = await lecture_session(
        backend,
        models,
        frames(),
        finals=[ASK, "删掉一页", "把第2页删掉"],
    )
    assert backend.calls[-1] == ("SendMessage", "删除课件页 ID：1")
    assert len(models.chat_requests) == 3
    said = taught(models)
    assert said[said.index("你想删哪一页？") + 1 :][:2] == ["已删除 1 页。", RESUME_QUESTION]
    assert said.count(RESUME_QUESTION) == 1
    cues = [cue["pageId"] for cue in server_messages(transport, "lecture_cue")]
    assert "2" in cues and "1" not in cues
    assert "paused" in [message["state"] for message in server_messages(transport, "lecture_state")]
    displays = server_messages(transport, "renderable_html")
    assert [page["id"] for page in displays[-1]["data"]["pages"]] == ["0", "2"]


EXAMPLE = [step("9", 0, "来看一道例题。", turn=1)]
BOARD = ("lecture_board", {"request": "加一道例题，一步一步算"})


class BoardPlayback:
    def __init__(
        self,
        narration: Narration,
        *,
        delegate=None,
        language: str = "zh",
        courses: Sequence[str] = (),
        llm: LLMService | None = None,
        lectures: Callable[[str], bool] | None = None,
    ) -> None:
        self.now = 100.0
        self.voice = Notes()
        self.states: list[str] = []
        self.cues: list[str] = []
        self.cue_sheets: list[tuple[str, str]] = []
        self.sent: list[FunctionCallParams] = []
        self.metadata: list[Mapping[str, Any] | None] = []
        self.results: list[dict[str, Any]] = []
        self.result_properties: list[FunctionCallResultProperties | None] = []
        self.context_changes: list[tuple[str, bool]] = []
        self.narrator = LectureNarrator(
            conversation_language=language,
            courses=courses,
            narration=narration,
            tts=cast(Any, self.voice),
            user_aggregator=cast(Any, Notes()),
            emit=self.emit,
            clock=lambda: self.now,
            llm=llm,
            lectures=lectures,
            delegate=delegate or self.delegate,
            context_of=lambda _: "ctx1",
            notify_context_state=self.context_changed,
            enable_direct_mode=True,
        )

    async def emit(self, event: dict[str, Any]) -> None:
        if event["type"] == "lecture_state":
            self.states.append(event["state"])
        elif event["type"] == "lecture_cue":
            self.cues.append(event["pageId"])
            self.cue_sheets.append((event["htmlId"], event["pageId"]))

    def context_changed(self, agent: str, context_id: str) -> None:
        self.context_changes.append((context_id, self.narrator.owns_context(agent, context_id)))

    async def delegate(
        self, params: FunctionCallParams, *, metadata: Mapping[str, Any] | None = None
    ) -> None:
        self.sent.append(params)
        self.metadata.append(metadata)

    async def request(self, **arguments: Any) -> None:
        async def settled(
            result: dict[str, Any], *, properties: FunctionCallResultProperties | None = None
        ) -> None:
            self.results.append(result)
            self.result_properties.append(properties)

        await self.narrator.handle_tool(
            FunctionCallParams(
                function_name=BOARD[0],
                tool_call_id="board",
                arguments={**BOARD[1], **arguments},
                llm=cast(Any, None),
                pipeline_worker=cast(Any, None),
                context=LLMContext(),
                result_callback=settled,
            )
        )

    async def accept(self, task_id: str = "t1") -> None:
        await self.sent[-1].result_callback(
            {
                "status": "accepted",
                "agent": "a",
                "task_id": task_id,
                "task_state": "working",
            }
        )

    async def publish(
        self,
        revision: int,
        steps: list[dict[str, Any]],
        *,
        complete: bool = False,
        task_id: str = "t1",
        context_id: str | None = None,
        html_id: str = HTML_ID,
        agent: str = "a",
    ) -> None:
        await self.narrator._on_narration(
            NarrationUpdated(
                agent,
                task_id,
                "narration",
                revision,
                data={
                    "htmlId": html_id,
                    "steps": steps,
                    "complete": complete,
                    "pages": [
                        {"pageId": page["pageId"], "title": page["pageTitle"]} for page in steps
                    ],
                },
                context_id=context_id,
            )
        )

    def spoken(self) -> list[str]:
        return [frame.text for frame in self.voice.frames if isinstance(frame, TTSSpeakFrame)]

    async def advance(self, seconds: float = 1) -> None:
        self.now += seconds
        await self.narrator._advance()

    async def finish_step(self, text: str, *, advance: bool = True) -> None:
        if advance:
            await self.advance()
        spoken, marker = self.voice.frames[-2:]
        assert isinstance(spoken, TTSSpeakFrame) and spoken.text.endswith(text)
        assert isinstance(marker, NarrationStepEndFrame)
        await self.narrator.process_frame(marker, FrameDirection.DOWNSTREAM)


@pytest.mark.parametrize("has_new_call", [False, True], ids=["cancelled", "older-rejection"])
async def test_board_wait_is_settled_per_delegation_call(has_new_call: bool) -> None:
    playback = BoardPlayback(cast(Narration, None))

    def start_call(call_id: str) -> FunctionCallsStartedFrame:
        return FunctionCallsStartedFrame(
            function_calls=[
                FunctionCallFromLLM(
                    function_name="send_message",
                    tool_call_id=call_id,
                    arguments={"agent": "a", "message": "Prepare a board"},
                    context=None,
                )
            ]
        )

    await playback.narrator.process_frame(BotStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await playback.narrator.process_frame(BotStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await playback.narrator.process_frame(start_call("old"), FrameDirection.DOWNSTREAM)
    if has_new_call:
        await playback.narrator.process_frame(start_call("new"), FrameDirection.DOWNSTREAM)
        await playback.narrator.process_frame(
            FunctionCallResultFrame("send_message", "new", {}, {"status": "accepted"}),
            FrameDirection.DOWNSTREAM,
        )
        old_outcome = FunctionCallResultFrame(
            "send_message", "old", {}, {"status": "blocked_by_clarification"}
        )
    else:
        await playback.narrator.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        old_outcome = FunctionCallCancelFrame("send_message", "old", run_llm=False)
    await playback.narrator.process_frame(old_outcome, FrameDirection.DOWNSTREAM)
    await playback.advance(10)

    assert (BOARD_LINE in playback.spoken()) == has_new_call


@pytest.mark.parametrize("accepted_first", ["board", "ordinary"])
@pytest.mark.parametrize("dispatched_first", ["board", "ordinary"])
async def test_board_wait_prefers_board_delegation_in_the_same_batch(
    accepted_first: str, dispatched_first: str
) -> None:
    playback = BoardPlayback(cast(Narration, None), lectures=lambda agent: agent == "board")
    downstream = FrameDirection.DOWNSTREAM

    def start_calls(*agents: str) -> FunctionCallsStartedFrame:
        return FunctionCallsStartedFrame(
            function_calls=[
                FunctionCallFromLLM(
                    function_name="send_message",
                    tool_call_id=agent,
                    arguments={"agent": agent, "message": "Prepare a response"},
                    context=None,
                )
                for agent in agents
            ]
        )

    await playback.narrator.process_frame(BotStartedSpeakingFrame(), downstream)
    await playback.narrator.process_frame(BotStoppedSpeakingFrame(), downstream)
    await playback.narrator.process_frame(start_calls("old"), downstream)
    await playback.advance()
    dispatched_second = "ordinary" if dispatched_first == "board" else "board"
    await playback.narrator.process_frame(
        start_calls(dispatched_first, dispatched_second), downstream
    )
    accepted_second = "ordinary" if accepted_first == "board" else "board"
    for agent in (accepted_first, accepted_second):
        await playback.narrator.process_frame(
            FunctionCallResultFrame("send_message", agent, {}, {"status": "accepted"}), downstream
        )
    await playback.narrator.process_frame(
        FunctionCallCancelFrame("send_message", "old", run_llm=False), downstream
    )
    await playback.advance(10)

    assert playback.spoken() == [BOARD_LINE]


async def receive_formal_task(playback, task_id, context_id, state, method="get_task"):
    await playback.narrator.complete_task_call(
        method,
        f"formal-{task_id}",
        {
            "status": "result" if method == "get_task" else "accepted",
            "agent": "a",
            "task_id": task_id,
            "context_id": context_id,
            "task_state": state,
        },
    )


@pytest.mark.parametrize(
    "state",
    ["failed", "canceled", "rejected", "input_required", "auth_required"],
)
async def test_handoff_waits_for_the_script_but_announces_exceptional_states(state: str) -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        notes = Notes()
        processor = BackendTaskProcessor(
            backend=backend,
            task_is_spoken=playback.narrator.owns,
            completion_ready=playback.narrator.finished,
            user_aggregator=cast(Any, notes),
            context=LLMContext(),
        )
        await receive_formal_task(playback, "t1", "ctx1", "completed")
        await playback.publish(1, LECTURE, complete=True)
        playback.narrator.begin_task_call("send_message", "formal-t2")
        await receive_formal_task(playback, "t2", "ctx1", "working", method="send_message")
        task = {
            "id": "t2",
            "contextId": "ctx1",
            "status": {"state": "working"},
            "artifacts": [{"artifactId": "presentation", "parts": [{"text": "课件"}]}],
        }
        await backend._update_task("a", task)
        await processor.update_task("a", task, [{"seq": 1, "level": "respond", "text": "课件就绪"}])
        await processor.schedule()
        assert playback.narrator.owns(("a", "t2"))
        assert not any(frame.run_llm for frame in notes.frames)

        task = {**task, "status": {"state": state}}
        await backend._update_task("a", task)
        await processor.update_task("a", task)
        await processor.schedule()
        assert not playback.narrator.owns(("a", "t2"))
        assert any(
            frame.run_llm and state in frame.messages[0]["content"] for frame in notes.frames
        )


@pytest.mark.parametrize("can_schedule_before_switch", [False, True])
async def test_handoff_does_not_announce_a_previous_lectures_completion(
    can_schedule_before_switch: bool,
) -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        notes = Notes()
        processor = BackendTaskProcessor(
            backend=backend,
            task_is_spoken=playback.narrator.owns,
            completion_ready=playback.narrator.finished,
            user_aggregator=cast(Any, notes),
            context=LLMContext(),
        )
        await receive_formal_task(playback, "t1", "ctx1", "working")
        await playback.publish(1, LECTURE, complete=True)
        task = {"id": "t1", "contextId": "ctx1", "status": {"state": "completed"}}
        await backend._update_task("a", task)
        await processor.update_task("a", task)
        if can_schedule_before_switch:
            await processor.schedule()
            assert not any(frame.run_llm for frame in notes.frames)

        playback.narrator.begin_task_call("send_message", "formal-t2")
        await receive_formal_task(playback, "t2", "ctx2", "working", method="send_message")
        assert not playback.narrator.owns(("a", "t1"))
        await processor.schedule()
        assert not any(frame.run_llm for frame in notes.frames)


async def test_switched_interlude_does_not_leak_stale_respond_obligation_while_speaking() -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        notes = Notes()
        processor = BackendTaskProcessor(
            backend=backend,
            task_is_spoken=playback.narrator.owns,
            completion_ready=playback.narrator.finished,
            user_aggregator=cast(Any, notes),
            context=LLMContext(),
        )
        # Interlude t2 arrives with a respond notification before playback marks it accepted.
        task = {"id": "t2", "contextId": "ctx2", "status": {"state": "completed"}}
        await backend._update_task("a", task)
        await processor.update_task(
            "a",
            task,
            [{"seq": 1, "level": "respond", "text": "第1页「静还是滑」已有可见内容"}],
        )
        # Interlude is accepted and starts speaking while bot_speaking=True blocks announcements.
        await start_playback_interlude(playback)
        await playback.publish(
            2,
            EXAMPLE,
            task_id="t2",
            context_id="ctx2",
            complete=True,
            html_id=INTERLUDE_HTML,
        )
        await playback.advance()
        processor._bot_speaking = True
        assert playback.narrator.owns(("a", "t2"))
        await processor.schedule()
        # Learner switches back to deck 01; bot stops speaking and schedule runs while quiet.
        await playback.narrator.control("switch", deck_name="1", aloud=True)
        assert not playback.narrator.owns(("a", "t2"))
        processor._bot_speaking = False
        await processor.schedule()
        assert not any(frame.run_llm for frame in notes.frames)


async def test_handoff_completion_without_a_script_remains_available_to_the_model() -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        await receive_formal_task(playback, "t1", "ctx1", "working")
        assert playback.narrator.owns(("a", "t1"))
        await backend._update_task(
            "a",
            {
                "id": "t1",
                "contextId": "ctx1",
                "status": {"state": "completed"},
            },
        )
        assert not playback.narrator.owns(("a", "t1"))


async def test_board_owns_the_accepted_followup_before_its_script() -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        await playback.publish(1, LECTURE, complete=True)
        await playback.finish_step("开场。")
        await playback.request()
        assert not playback.narrator.owns(("a", "t2"))
        await playback.accept("t2")
        assert playback.narrator.owns(("a", "t2"))
        await playback.narrator.control("stop")
        assert not playback.narrator.owns(("a", "t2"))


async def test_interlude_handoff_owns_an_accepted_task_before_its_script() -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        await start_playback_interlude(playback, pending=True)
        assert not playback.narrator.owns(("a", "t2"))
        await playback.sent[-1].result_callback(
            {
                "status": "accepted",
                "agent": "a",
                "task_id": "t2",
                "context_id": "ctx2",
                "task_state": "working",
            }
        )
        assert playback.narrator.owns(("a", "t2"))
        await playback.narrator.control("stop")
        assert not playback.narrator.owns(("a", "t2"))


async def start_playback_interlude(playback, *, pending=False):
    await playback.publish(1, LECTURE, complete=True)
    await playback.finish_step("开场。")
    await playback.request(context_id="ctx2", **({} if pending else {"task_id": "t2"}))
    if not pending:
        await playback.sent[-1].result_callback(
            {
                "status": "result",
                "agent": "a",
                "task_id": "t2",
                "context_id": "ctx2",
                "task_state": "completed",
            }
        )


@pytest.mark.parametrize("stop", [False, True])
async def test_context_only_interlude_only_binds_the_returned_task(stop):
    playback = BoardPlayback(cast(Any, None))
    await start_playback_interlude(playback, pending=True)
    if stop:
        await playback.narrator.control("stop")
    await playback.publish(
        2,
        [step("0", 0, "旧任务。")],
        task_id="old",
        context_id="ctx2",
        html_id=INTERLUDE_HTML,
    )
    await playback.sent[-1].result_callback(
        {
            "status": "accepted",
            "agent": "a",
            "task_id": "t2",
            "context_id": "ctx2",
            "task_state": "working",
        }
    )
    await playback.advance()
    assert playback.spoken() == ["开场。"]
    await playback.publish(
        3,
        EXAMPLE,
        task_id="t2",
        context_id="ctx2",
        complete=True,
        html_id=INTERLUDE_HTML,
    )
    if stop:
        await playback.advance()
        assert playback.states[-1] == "ended"
        assert playback.spoken() == ["开场。"]
    else:
        await playback.finish_step(EXAMPLE[0]["text"])


async def test_interlude_ignores_an_old_task_arriving_after_the_receipt():
    playback = BoardPlayback(cast(Any, None))
    await start_playback_interlude(playback, pending=True)
    await playback.sent[-1].result_callback(
        {
            "status": "accepted",
            "agent": "a",
            "task_id": "new",
            "context_id": "ctx2",
            "task_state": "working",
        }
    )
    await playback.publish(
        2,
        [step("0", 0, "旧任务。")],
        task_id="old",
        context_id="ctx2",
        html_id=INTERLUDE_HTML,
    )
    await playback.advance()
    assert playback.spoken() == ["开场。"]
    assert not playback.narrator.owns(("a", "old"))
    await playback.publish(
        3,
        EXAMPLE,
        task_id="new",
        context_id="ctx2",
        complete=True,
        html_id=INTERLUDE_HTML,
    )
    await playback.finish_step(EXAMPLE[0]["text"])


async def test_interlude_buffers_followup_scripts_until_their_task_is_confirmed():
    async def delegate(
        params: FunctionCallParams,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if metadata is None:
            await playback.delegate(params)
            return
        for revision, task_id, text in [(3, "old", "旧补板。"), (4, "new", "新补板。")]:
            await playback.publish(
                revision,
                [step("11", 0, text)],
                task_id=task_id,
                context_id="ctx2",
                complete=True,
                html_id=INTERLUDE_HTML,
            )
        assert not playback.narrator.owns(("a", "old"))
        assert not playback.narrator.owns(("a", "new"))
        await params.result_callback(
            {
                "status": "accepted",
                "task_id": "new",
                "task_state": "working",
            }
        )

    playback = BoardPlayback(cast(Any, None), delegate=delegate)
    await start_playback_interlude(playback)
    await playback.publish(
        2,
        [*EXAMPLE, step("10", 0, "原插播第二页。")],
        task_id="t2",
        context_id="ctx2",
        complete=True,
        html_id=INTERLUDE_HTML,
    )
    await playback.finish_step(EXAMPLE[0]["text"])
    await playback.request()
    await playback.finish_step("新补板。")
    await playback.finish_step("原插播第二页。")
    assert "旧补板。" not in playback.spoken()


async def test_interlude_ready_lets_the_original_answer_finish():
    playback = BoardPlayback(cast(Any, None))
    await playback.publish(1, QUIZ, complete=True)
    for line in QUIZ[:2]:
        await playback.finish_step(line["text"])
    await playback.request(context_id="ctx2", task_id="t2")
    await playback.sent[-1].result_callback(
        {
            "status": "result",
            "task_id": "t2",
            "context_id": "ctx2",
            "task_state": "completed",
        }
    )
    await playback.publish(
        2,
        EXAMPLE,
        task_id="t2",
        context_id="ctx2",
        complete=True,
        html_id=INTERLUDE_HTML,
    )
    assert (await playback.narrator.answer(1, aloud=True))["right"]
    for _ in range(150):
        await playback.advance()
        if QUIZ[1]["choice"][1]["say"] in playback.spoken():
            break
    assert QUIZ[1]["choice"][1]["say"] in playback.spoken()
    await playback.finish_step(QUIZ[1]["choice"][1]["say"], advance=False)
    await playback.finish_step(EXAMPLE[0]["text"])


async def test_formal_handoff_cuts_an_interlude_before_the_next_task_has_pages():
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        await start_playback_interlude(playback)
        await playback.publish(
            2,
            [*EXAMPLE, step("10", 0, "插播第二页。")],
            task_id="t2",
            context_id="ctx2",
            complete=True,
            html_id=INTERLUDE_HTML,
        )
        await playback.finish_step(EXAMPLE[0]["text"])
        await receive_formal_task(playback, "t3", "ctx3", "working")
        await playback.advance()
        assert playback.spoken() == ["开场。", EXAMPLE[0]["text"]]
        assert not playback.narrator.owns_context("a", "ctx1")
        assert not playback.narrator.owns_context("a", "ctx2")
        await playback.publish(
            3,
            [step("0", 0, "正式新课。")],
            task_id="t3",
            context_id="ctx3",
            html_id="new",
        )
        await playback.finish_step("正式新课。")


async def test_formal_handoff_promotes_the_script_buffered_by_a_pending_interlude():
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        await start_playback_interlude(playback, pending=True)
        await playback.publish(
            2,
            EXAMPLE,
            task_id="t2",
            context_id="ctx2",
            complete=True,
            html_id=INTERLUDE_HTML,
        )
        await receive_formal_task(playback, "t2", "ctx2", "completed")
        await playback.finish_step(EXAMPLE[0]["text"])
        assert not playback.narrator.owns_context("a", "ctx1")


async def test_context_busy_releases_formal_task_completed_without_a_script():
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        await receive_formal_task(playback, "task", "empty", "working")
        assert playback.narrator.owns_context("a", "empty")
        await backend._update_task(
            "a",
            {
                "id": "task",
                "contextId": "empty",
                "status": {"state": "completed"},
            },
        )
        await playback.advance()
        assert not playback.narrator.owns_context("a", "empty")
        assert playback.context_changes == [("empty", True), ("empty", False)]
        assert len(playback.spoken()) == 1 and "没能开讲" in playback.spoken()[0]


async def test_formal_handoff_receipt_started_before_stop_cannot_restart_playback():
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        await playback.publish(1, LECTURE, complete=True)
        await playback.finish_step("开场。")
        playback.narrator.begin_task_call("get_task", "formal-t2")
        await playback.narrator.control("stop")
        await playback.publish(
            2,
            [step("0", 0, "停止后的迟到课。")],
            task_id="t2",
            context_id="ctx2",
            complete=True,
            html_id=INTERLUDE_HTML,
        )
        await receive_formal_task(playback, "t2", "ctx2", "completed")
        await playback.advance(30)
        assert playback.states[-1] == "ended"
        assert playback.spoken() == ["开场。"]
        assert not playback.narrator.owns_context("a", "ctx2")


async def test_older_formal_handoff_receipt_cannot_replace_a_confirmed_newer_handoff():
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        await playback.publish(1, LECTURE, complete=True)
        await playback.finish_step("开场。")
        playback.narrator.begin_task_call("get_task", "formal-older")
        playback.narrator.begin_task_call("get_task", "formal-newer")
        for revision, task_id, text in [(2, "older", "旧选择。"), (3, "newer", "新选择。")]:
            await playback.publish(
                revision,
                [step("0", 0, text)],
                task_id=task_id,
                context_id=task_id,
                complete=True,
                html_id=task_id,
            )
        await receive_formal_task(playback, "newer", "newer", "completed")
        await receive_formal_task(playback, "older", "older", "completed")
        await playback.finish_step("新选择。")
        assert playback.spoken() == ["开场。", "新选择。"]
        assert not playback.narrator.owns(("a", "older"))


@pytest.mark.parametrize("script_first", [False, True])
async def test_formal_send_after_stop_resumes_the_same_context(script_first):
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        await playback.publish(1, LECTURE, complete=True)
        await playback.finish_step("开场。")
        await playback.narrator.control("stop")
        playback.narrator.begin_task_call("send_message", "formal-t2")

        async def publish_new_page():
            await playback.publish(
                2,
                [step("9", 0, "续讲的新页。")],
                task_id="t2",
                context_id="ctx1",
            )

        if script_first:
            await publish_new_page()
            await playback.advance(30)
            assert playback.spoken() == ["开场。"]
        await receive_formal_task(playback, "t2", "ctx1", "working", "send_message")
        if not script_first:
            await publish_new_page()
        assert playback.narrator.owns_context("a", "ctx1")
        await playback.finish_step("续讲的新页。")
        await playback.finish_step("第一点。")
        assert playback.spoken() == ["开场。", "续讲的新页。", RETURN_LINE + "第一点。"]


async def test_formal_handoff_can_reselect_a_left_lecture():
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        await playback.publish(1, LECTURE, complete=True)
        await playback.finish_step("开场。")
        await playback.publish(
            2,
            [step("0", 0, "其他课程。"), step("1", 0, "其他第二页。")],
            task_id="t2",
            context_id="ctx2",
            complete=True,
            html_id=INTERLUDE_HTML,
        )
        await playback.finish_step("其他课程。")
        await receive_formal_task(playback, "t1", "ctx1", "completed")
        await playback.finish_step("第一点。")
        assert not playback.narrator.owns_context("a", "ctx2")


async def test_formal_handoff_reselects_every_delivered_task_of_a_left_lecture():
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        await playback.publish(1, LECTURE, complete=True)
        await playback.finish_step("开场。")
        await playback.publish(
            2,
            EXAMPLE,
            task_id="extra",
            context_id="ctx1",
            complete=True,
        )
        await playback.finish_step(EXAMPLE[0]["text"])
        assert playback.narrator.owns(("a", "extra"))

        await receive_formal_task(playback, "t2", "ctx2", "working")
        await playback.publish(
            3,
            [step("0", 0, "另一堂课。")],
            task_id="t2",
            context_id="ctx2",
            complete=True,
            html_id=INTERLUDE_HTML,
        )
        await playback.finish_step("另一堂课。")
        assert not playback.narrator.owns(("a", "extra"))

        await receive_formal_task(playback, "t1", "ctx1", "completed")
        await playback.finish_step("第一点。")
        assert playback.narrator.owns(("a", "extra"))
        assert sum(line.endswith(EXAMPLE[0]["text"]) for line in playback.spoken()) == 1
        result = await playback.narrator.control("goto", page_id=(HTML_ID, "9"))
        assert result["status"] == "ok"
        await playback.finish_step(EXAMPLE[0]["text"])
        assert playback.cue_sheets[-1] == (HTML_ID, "9")


@pytest.mark.parametrize("state", ["failed", "canceled", "rejected"])
async def test_failed_formal_handoff_does_not_activate_leftover_artifacts(state):
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        await playback.publish(1, LECTURE, complete=True)
        await playback.finish_step("开场。")
        playback.narrator.begin_task_call("get_task", "formal-t3")
        await playback.publish(
            2,
            [step("0", 0, "失败残稿。")],
            task_id="t3",
            context_id="ctx3",
            html_id="failed",
        )
        await receive_formal_task(playback, "t3", "ctx3", state)
        await playback.finish_step("第一点。")
        assert "失败残稿。" not in playback.spoken()


@pytest.mark.parametrize("state", ["failed", "canceled", "rejected"])
async def test_failed_streaming_formal_handoff_releases_playback_with_a_remaining_script(state):
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        await playback.publish(1, LECTURE, complete=True)
        await playback.finish_step("开场。")
        await receive_formal_task(playback, "t2", "ctx2", "working")
        await playback.publish(
            2,
            [step("0", 0, "新课首句。"), step("1", 0, "失败后留下的第二句。")],
            task_id="t2",
            context_id="ctx2",
            html_id=INTERLUDE_HTML,
        )
        await playback.finish_step("新课首句。")

        await backend._update_task(
            "a",
            {
                "id": "t2",
                "contextId": "ctx2",
                "status": {"state": state},
            },
        )
        for _ in range(5):
            await playback.advance(30)
        assert playback.spoken() == ["开场。", "新课首句。"]
        assert not playback.narrator.owns(("a", "t2"))
        assert not playback.narrator.owns_context("a", "ctx2")
        assert playback.context_changes[-1] == ("ctx2", False)


@pytest.mark.parametrize("target", ["ctx1", "ctx2"])
async def test_interlude_routes_followup_tasks_to_the_right_course(target):
    playback = BoardPlayback(cast(Any, None))
    await start_playback_interlude(playback)
    await playback.publish(
        2,
        [*EXAMPLE, step("10", 0, "插播第二页。")],
        task_id="t2",
        context_id="ctx2",
        complete=True,
        html_id=INTERLUDE_HTML,
    )
    await playback.finish_step(EXAMPLE[0]["text"])
    if target == "ctx2":
        await playback.request()
        await playback.sent[-1].result_callback(
            {
                "status": "accepted",
                "task_id": "followup",
                "task_state": "working",
            }
        )
    await playback.publish(
        3,
        [step("11", 0, "补充页。")],
        task_id="followup",
        context_id=target,
        complete=True,
        html_id=HTML_ID if target == "ctx1" else INTERLUDE_HTML,
    )
    if target == "ctx2":
        await playback.finish_step("补充页。")
    await playback.finish_step("插播第二页。")
    if target == "ctx1":
        await playback.finish_step("补充页。")
    await playback.finish_step("第一点。")


@pytest.mark.parametrize("action", ["goto", "show", "browser", "delete"])
async def test_interlude_navigation_uses_the_visible_deck_and_keeps_main_progress(action):
    playback = BoardPlayback(cast(Any, None))
    await start_playback_interlude(playback)
    await playback.publish(
        2,
        [*EXAMPLE, step("10", 0, "插播第二页。")],
        task_id="t2",
        context_id="ctx2",
        complete=True,
        html_id=INTERLUDE_HTML,
    )
    await playback.finish_step(EXAMPLE[0]["text"])
    if action == "delete":
        await playback.narrator.handle_tool(
            replace(
                playback.sent[0],
                function_name="lecture_delete_pages",
                arguments={"pages": [1]},
            )
        )
        assert playback.sent[-1].arguments["message"] == "删除课件页 ID：9"
    elif action == "show":
        result = await playback.narrator.control("show", page_name="1", aloud=True)
        assert result["status"] == "ok"
        assert playback.cue_sheets[-1] == (INTERLUDE_HTML, "9")
    else:
        result = await playback.narrator.control(
            "goto",
            page_name="1" if action == "goto" else None,
            page_id=(INTERLUDE_HTML, "10") if action == "browser" else None,
        )
        assert result["status"] == "ok"
        await playback.finish_step(EXAMPLE[0]["text"] if action == "goto" else "插播第二页。")
    assert playback.narrator.owns_context("a", "ctx1")
    if action == "browser":
        await playback.finish_step("第一点。")


async def test_interlude_accepts_deletions_from_a_confirmed_internal_task():
    async def delegate(
        params: FunctionCallParams,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if params.function_name != "send_message":
            await playback.delegate(params)
            return
        await playback.narrator._on_narration(
            NarrationUpdated(
                "a",
                "delete",
                "narration",
                3,
                context_id="ctx2",
                data={
                    "htmlId": INTERLUDE_HTML,
                    "steps": [],
                    "complete": True,
                    "deletedPageIds": ["10"],
                    "pages": [],
                },
            )
        )
        await params.result_callback(
            {
                "status": "accepted",
                "task_id": "delete",
                "task_state": "working",
            }
        )

    playback = BoardPlayback(cast(Any, None), delegate=delegate)
    await start_playback_interlude(playback)
    await playback.publish(
        2,
        [*EXAMPLE, step("10", 0, "待删第二页。"), step("11", 0, "保留第三页。")],
        task_id="t2",
        context_id="ctx2",
        complete=True,
        html_id=INTERLUDE_HTML,
    )
    await playback.finish_step(EXAMPLE[0]["text"])

    async def deletion_result(result: dict[str, Any], **kwargs: Any) -> None:
        assert result["status"] == "accepted"

    await playback.narrator.handle_tool(
        replace(
            playback.sent[0],
            function_name="lecture_delete_pages",
            arguments={"pages": [2]},
            result_callback=deletion_result,
        )
    )
    await playback.advance(0.3)
    assert playback.spoken()[-1] == "已删除 1 页。"
    await playback.finish_step("保留第三页。")
    assert playback.cue_sheets[-1] == (INTERLUDE_HTML, "11")
    assert "待删第二页。" not in playback.spoken()


async def test_board_rejects_an_unknown_task_in_the_current_context():
    playback = BoardPlayback(cast(Any, None))
    await playback.publish(1, LECTURE)
    await playback.finish_step("开场。")
    await playback.request(context_id="ctx1", task_id="does-not-exist")
    assert not playback.sent
    assert playback.results[-1]["status"] == "error"


async def test_interlude_restores_the_paused_main_question_as_answerable():
    playback = BoardPlayback(cast(Any, None))
    await playback.publish(1, QUIZ, complete=True)
    for line in QUIZ[:2]:
        await playback.finish_step(line["text"])
    await playback.narrator.control("pause")
    await playback.request(context_id="ctx2", task_id="t2")
    await playback.sent[-1].result_callback(
        {
            "status": "result",
            "task_id": "t2",
            "context_id": "ctx2",
            "task_state": "completed",
        }
    )
    await playback.publish(
        2,
        EXAMPLE,
        task_id="t2",
        context_id="ctx2",
        complete=True,
        html_id=INTERLUDE_HTML,
    )
    await playback.finish_step(EXAMPLE[0]["text"])
    await playback.advance()
    assert playback.states[-1] == "paused"
    assert (await playback.narrator.answer(1, page=(HTML_ID, QUIZ[1]["pageId"])))["right"]


@pytest.mark.parametrize("state", ["input_required", "auth_required"])
@pytest.mark.parametrize("arrival", ["receipt", "update"])
async def test_interlude_waiting_for_input_or_auth_releases_original_course(state, arrival):
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        await playback.publish(1, LECTURE, complete=True)
        await playback.finish_step("开场。")
        await playback.request(context_id="ctx2", task_id="t2")
        await playback.sent[-1].result_callback(
            {
                "status": "result",
                "task_id": "t2",
                "context_id": "ctx2",
                "task_state": state if arrival == "receipt" else "working",
            }
        )
        if arrival == "update":
            await backend._update_task(
                "a",
                {
                    "id": "t2",
                    "contextId": "ctx2",
                    "status": {"state": state},
                },
            )
        await playback.advance(150)
        assert not playback.narrator.owns_context("a", "ctx2")
        if arrival == "receipt":
            assert playback.result_properties[-1] is None or (
                playback.result_properties[-1].run_llm is not False
            )


@pytest.mark.parametrize("release", ["stop", "ended", "switch", "answer", "working"])
async def test_context_busy_follows_lecture_playback(release: str) -> None:
    changes: list[tuple[str, str, bool]] = []

    def notify(agent: str, context_id: str) -> None:
        changes.append((agent, context_id, narrator.owns_context(agent, context_id)))

    playback = BoardPlayback(cast(Any, None))
    contexts = {("a", "t1"): "ctx1", ("a", "t2"): "ctx2"}
    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, playback.voice),
        user_aggregator=cast(Any, Notes()),
        emit=playback.emit,
        clock=lambda: playback.now,
        context_of=contexts.get,
        notify_context_state=notify,
        enable_direct_mode=True,
    )
    playback.narrator = narrator
    text = "哪一个是直角？" if release == "answer" else "先看这里。"
    choices = [{"text": "第一个", "right": True, "reply": "对。"}, {"text": "第二个"}]
    first = step("0", 0, text, **({"choice": choices} if release == "answer" else {}))
    await playback.publish(1, [first], complete=release != "working")
    assert changes == [("a", "ctx1", True)]

    await playback.advance()
    assert playback.states[-1] == "playing"
    assert narrator.owns_context("a", "ctx1")
    assert not narrator.owns_context("another-agent", "ctx1")
    if release in {"stop", "switch"}:
        await narrator.control("pause")
        assert playback.states[-1] == "paused"
        assert narrator.owns_context("a", "ctx1")
        if release == "stop":
            await narrator.control("stop")
        else:
            await narrator._on_narration(
                NarrationUpdated(
                    "a",
                    "t2",
                    "narration",
                    2,
                    data={
                        "htmlId": "next-board",
                        "steps": [step("0", 0, "新课。")],
                        "deletedPageIds": ["1"],
                        "complete": True,
                    },
                )
            )
            assert narrator.owns_context("a", "ctx2")
            assert ("a", "ctx2", True) in changes
            await playback.finish_step("新课。")
    else:
        await playback.finish_step(text)
        if release == "answer":
            assert playback.states[-1] == "waiting"
            assert narrator.owns_context("a", "ctx1")
            await narrator.control("next")
        elif release == "working":
            await playback.advance()
            assert narrator.owns_context("a", "ctx1")
            await playback.publish(2, [first], complete=True)
        await playback.advance()
        assert playback.states[-1] == "ended"
    assert not narrator.owns_context("a", "ctx1")
    assert [change for change in changes if change[:2] == ("a", "ctx1")] == [
        ("a", "ctx1", True),
        ("a", "ctx1", False),
    ]


@pytest.mark.parametrize(
    "tool",
    [
        BOARD,
        (BOARD[0], {**BOARD[1], "context_id": "ctx1"}),
        (BOARD[0], {**BOARD[1], "context_id": "ctx1", "task_id": "t1"}),
        ("lecture_delete_pages", {"pages": [2]}),
    ],
)
async def test_intent_same_context_board_tools_mark_narration_incremental(
    tool: tuple[str, dict[str, Any]],
) -> None:
    sent: list[tuple[str, Mapping[str, Any], Mapping[str, Any] | None]] = []

    async def delegate(
        params: FunctionCallParams, *, metadata: Mapping[str, Any] | None = None
    ) -> None:
        sent.append((params.function_name, params.arguments, metadata))
        await params.result_callback({"status": "accepted"})

    async def settled(
        result: Any, *, properties: FunctionCallResultProperties | None = None
    ) -> None:
        assert result["status"] == "accepted"

    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, Notes()),
        user_aggregator=cast(Any, Notes()),
        emit=told_nothing,
        delegate=delegate,
        context_of=lambda _: "ctx1",
    )
    await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 1, data=EXERCISES))
    await narrator.handle_tool(
        FunctionCallParams(
            function_name=tool[0],
            tool_call_id="call-1",
            arguments=tool[1],
            llm=cast(Any, None),
            pipeline_worker=cast(Any, None),
            context=LLMContext(),
            result_callback=settled,
        )
    )

    ((method, args, metadata),) = sent
    assert (method, args["context_id"], metadata) == (
        "send_message",
        "ctx1",
        {"narration_incremental": True},
    )


@pytest.mark.parametrize("argument", ["context_id", "task_id"])
@pytest.mark.parametrize("value", ["", "   ", 42, None])
async def test_board_rejects_invalid_prepared_identifiers(argument: str, value: object) -> None:
    playback = BoardPlayback(cast(Any, None))
    await playback.publish(1, LECTURE)
    await playback.finish_step("开场。")
    arguments = {**BOARD[1], argument: value}
    await playback.narrator.process_frame(
        FunctionCallsStartedFrame(
            function_calls=[
                FunctionCallFromLLM(
                    function_name=BOARD[0],
                    tool_call_id="board",
                    arguments=arguments,
                    context=LLMContext(),
                ),
            ]
        ),
        FrameDirection.DOWNSTREAM,
    )
    await playback.request(**arguments)

    (result,) = playback.results
    assert result["status"] == "error" and argument in result["reason"]
    assert playback.sent == []
    assert playback.narrator.owns_context("a", "ctx1")
    await playback.narrator.process_frame(
        FunctionCallResultFrame(
            function_name=BOARD[0],
            tool_call_id="board",
            arguments=arguments,
            result=result,
        ),
        FrameDirection.DOWNSTREAM,
    )
    await playback.advance(2)
    await playback.finish_step("第一点。", advance=False)


INTERLUDE_HTML = "urn:uuid:22222222-2222-2222-2222-222222222222"


@pytest.mark.parametrize("paused", [False, True])
@pytest.mark.parametrize("include_context", [False, True])
async def test_interlude_fast_handoff_returns_to_the_main_lecture(
    paused: bool,
    include_context: bool,
) -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    await playback.publish(1, LECTURE, complete=True)
    await playback.finish_step("开场。")
    if paused:
        assert (await narrator.control("pause"))["status"] == "ok"

    target = {"context_id": "ctx2"} if include_context else {}
    await playback.request(task_id="t2", **target)
    (sent,) = playback.sent
    assert sent.function_name == "get_task"
    assert sent.arguments == {"agent": "a", "task_id": "t2", **target}
    assert playback.metadata == [None]

    example = [step("0", 0, "预备例题。"), step("1", 0, "例题答案。")]
    await playback.publish(
        2,
        example[:1],
        task_id="t2",
        context_id="ctx2",
        html_id=INTERLUDE_HTML,
    )
    assert narrator.owns_context("a", "ctx1") and narrator.owns_context("a", "ctx2")
    await sent.result_callback(
        {
            "status": "result",
            "agent": "a",
            "task_id": "t2",
            "task_state": "working",
            "context_id": "ctx2",
        }
    )
    await playback.finish_step("预备例题。")
    await playback.advance()
    assert playback.spoken() == ["开场。", "预备例题。"]

    await playback.publish(
        3,
        example,
        complete=True,
        task_id="t2",
        context_id="ctx2",
        html_id=INTERLUDE_HTML,
    )
    await playback.finish_step("例题答案。")
    await playback.advance()
    assert playback.context_changes == [("ctx1", True), ("ctx2", True), ("ctx2", False)]
    if paused:
        assert playback.cue_sheets[-1] == (HTML_ID, "0")
        assert playback.states[-1] == "paused"
        assert playback.spoken() == ["开场。", "预备例题。", "例题答案。"]
        await narrator.control("resume")
        await playback.finish_step("第一点。")
    else:
        assert playback.cue_sheets[-1] == (HTML_ID, "0")
        assert playback.spoken() == ["开场。", "预备例题。", "例题答案。", RETURN_LINE + "第一点。"]
        await playback.finish_step("第一点。", advance=False)
    assert playback.cue_sheets[-1] == (HTML_ID, "1")


@pytest.mark.parametrize("arguments", [{}, {"change": True}, {"change": True, "task_id": "t2"}])
async def test_interlude_sends_prepared_edits_without_incremental_metadata(
    arguments: dict[str, Any],
) -> None:
    playback = BoardPlayback(cast(Any, None))
    await playback.publish(1, LECTURE)
    await playback.finish_step("开场。")
    await playback.request(context_id="ctx2", **arguments)
    (sent,) = playback.sent
    assert sent.function_name == "send_message"
    assert sent.arguments["context_id"] == "ctx2"
    assert sent.arguments.get("task_id") == arguments.get("task_id")
    assert BOARD[1]["request"] in sent.arguments["message"]
    assert playback.metadata == [None]
    await sent.result_callback(
        {
            "status": "accepted",
            "agent": "a",
            "task_id": "t2",
            "task_state": "working",
            "context_id": "ctx2",
        }
    )
    await playback.publish(
        2,
        EXAMPLE,
        complete=True,
        task_id="t2",
        context_id="ctx2",
        html_id=INTERLUDE_HTML,
    )
    await playback.finish_step("来看一道例题。")
    await playback.finish_step("第一点。")
    assert playback.spoken()[-1] == RETURN_LINE + "第一点。"


@pytest.mark.parametrize("state", ["failed", "canceled", "rejected"])
@pytest.mark.parametrize("when", ["receipt", "playing", "paused_during_interlude"])
async def test_interlude_task_failure_restores_the_original_pause(state: str, when: str) -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        narrator = playback.narrator
        await playback.publish(1, LECTURE)
        await playback.finish_step("开场。")
        if when != "paused_during_interlude":
            await narrator.control("pause")
        await playback.request(context_id="ctx2", task_id="t2")
        await playback.sent[0].result_callback(
            {
                "status": "result",
                "agent": "a",
                "task_id": "t2",
                "context_id": "ctx2",
                "task_state": state if when == "receipt" else "working",
            }
        )
        if when != "receipt":
            await playback.publish(
                2,
                EXAMPLE,
                task_id="t2",
                context_id="ctx2",
                html_id=INTERLUDE_HTML,
            )
            await playback.finish_step("来看一道例题。")
            if when == "paused_during_interlude":
                await narrator.control("pause")
            await backend._update_task(
                "a",
                {"id": "t2", "contextId": "ctx2", "status": {"state": state}},
            )
        else:
            assert playback.results[-1]["status"] == "error"
            await playback.publish(
                2,
                EXAMPLE,
                task_id="t2",
                context_id="ctx2",
                html_id=INTERLUDE_HTML,
            )

        await playback.advance()
        assert playback.states[-1] == "paused"
        assert playback.cue_sheets[-1] == (HTML_ID, "0")
        assert playback.context_changes == [("ctx1", True), ("ctx2", True), ("ctx2", False)]
        await narrator.control("resume")
        await playback.finish_step("第一点。")
        assert RETURN_LINE + "第一点。" not in playback.spoken()


@pytest.mark.parametrize("action", ["pause", "stop", "goto"])
@pytest.mark.parametrize("arrival", ["before_control", "after_control"])
async def test_late_interlude_does_not_override_lecture_control(action: str, arrival: str) -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    await playback.publish(1, LECTURE)
    await playback.finish_step("开场。")
    await playback.request(context_id="ctx2", task_id="t2")

    async def arrives() -> None:
        await playback.publish(
            2,
            EXAMPLE,
            complete=True,
            task_id="t2",
            context_id="ctx2",
            html_id=INTERLUDE_HTML,
        )

    if arrival == "before_control":
        await arrives()
    assert (await narrator.control(action, page_id=(HTML_ID, "1")))["status"] == "ok"
    await playback.sent[0].result_callback(
        {
            "status": "result",
            "agent": "a",
            "task_id": "t2",
            "task_state": "completed",
            "context_id": "ctx2",
        }
    )
    if arrival == "after_control":
        await arrives()
    assert not narrator.owns_context("a", "ctx2")
    if action == "goto":
        await playback.finish_step("第一点。")
    else:
        await playback.advance()
        assert playback.states[-1] == ("paused" if action == "pause" else "ended")
        assert playback.spoken() == ["开场。"]
    assert all(html_id == HTML_ID for html_id, _ in playback.cue_sheets)


@pytest.mark.parametrize("method", ["send_message", "get_task"])
@pytest.mark.parametrize("same_target", [True, False])
async def test_formal_lecture_handoff_leaves_an_active_interlude(
    method: str,
    same_target: bool,
) -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        narrator = playback.narrator
        await playback.publish(1, LECTURE)
        await playback.finish_step("开场。")
        await playback.request(task_id="t2", context_id="ctx2")
        await playback.sent[0].result_callback(
            {
                "status": "result",
                "agent": "a",
                "task_id": "t2",
                "task_state": "completed",
                "context_id": "ctx2",
            }
        )
        example = [*EXAMPLE, step("9", 1, "继续算。", turn=1)]
        await playback.publish(
            2,
            example,
            complete=True,
            task_id="t2",
            context_id="ctx2",
            html_id=INTERLUDE_HTML,
        )
        await playback.finish_step("来看一道例题。")
        task_id, context_id = ("t2", "ctx2") if same_target else ("t3", "ctx3")
        if not same_target:
            await playback.publish(
                3,
                [step("0", 0, "新课。")],
                complete=True,
                task_id=task_id,
                context_id=context_id,
                html_id="new-lecture",
            )
        await receive_formal_task(playback, task_id, context_id, "completed", method)
        assert not narrator.owns_context("a", "ctx1")
        await playback.advance(2)
        await playback.finish_step("继续算。" if same_target else "新课。", advance=False)
        await playback.advance()
        assert playback.spoken() == [
            "开场。",
            "来看一道例题。",
            "继续算。" if same_target else "新课。",
            END_LINE,
        ]
        assert playback.states[-1] == "ended"


async def test_interlude_resumes_the_unanswered_main_lecture_question() -> None:
    playback = BoardPlayback(cast(Any, None))
    await playback.publish(1, QUIZ, complete=True)
    for line in QUIZ[:2]:
        await playback.finish_step(line["text"])
    assert playback.states[-1] == "waiting"
    await playback.request(context_id="ctx2", task_id="t2")
    await playback.sent[0].result_callback(
        {
            "status": "result",
            "agent": "a",
            "task_id": "t2",
            "task_state": "completed",
            "context_id": "ctx2",
        }
    )
    await playback.publish(
        2,
        EXAMPLE,
        complete=True,
        task_id="t2",
        context_id="ctx2",
        html_id=INTERLUDE_HTML,
    )
    await playback.finish_step("来看一道例题。")
    await playback.advance()
    assert playback.states[-1] == "waiting"
    assert playback.cue_sheets[-1] == (HTML_ID, QUIZ[1]["pageId"])
    assert playback.spoken() == [QUIZ[0]["text"], QUIZ[1]["text"], EXAMPLE[0]["text"]]


@pytest.mark.parametrize("raises", [True, False])
async def test_interlude_delegate_error_leaves_the_main_lecture_available(raises: bool) -> None:
    async def failed_delegate(params: FunctionCallParams) -> None:
        if raises:
            raise OSError("backend unavailable")
        await params.result_callback({"status": "error", "reason": "backend unavailable"})

    playback = BoardPlayback(cast(Any, None), delegate=failed_delegate)
    narrator = playback.narrator
    await playback.publish(1, LECTURE)
    await playback.finish_step("开场。")
    await narrator.control("pause")
    await playback.request(context_id="ctx2", task_id="t2")
    assert playback.results[-1]["status"] == "error"
    await playback.advance()
    assert playback.states[-1] == "paused"
    assert playback.context_changes == [("ctx1", True), ("ctx2", True), ("ctx2", False)]
    await narrator.control("resume")
    await playback.finish_step("第一点。")


async def test_stop_during_interlude_releases_both_contexts() -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    await playback.publish(1, LECTURE)
    await playback.finish_step("开场。")
    await playback.request(context_id="ctx2", task_id="t2")
    await playback.sent[0].result_callback(
        {
            "status": "result",
            "agent": "a",
            "task_id": "t2",
            "task_state": "working",
            "context_id": "ctx2",
        }
    )
    await playback.publish(
        2,
        EXAMPLE,
        task_id="t2",
        context_id="ctx2",
        html_id=INTERLUDE_HTML,
    )
    await playback.finish_step("来看一道例题。")
    await narrator.control("stop")
    await playback.publish(
        3,
        [*EXAMPLE, step("10", 0, "迟到的例题。")],
        complete=True,
        task_id="t2",
        context_id="ctx2",
        html_id=INTERLUDE_HTML,
    )
    await playback.advance()
    assert playback.states[-1] == "ended"
    assert playback.context_changes == [
        ("ctx1", True),
        ("ctx2", True),
        ("ctx1", False),
        ("ctx2", False),
    ]
    assert playback.spoken() == ["开场。", "来看一道例题。"]


async def test_pause_after_the_last_interlude_step_keeps_the_main_lecture_paused() -> None:
    playback = BoardPlayback(cast(Any, None))
    await playback.publish(1, LECTURE)
    await playback.finish_step("开场。")
    await playback.request(context_id="ctx2", task_id="t2")
    await playback.sent[0].result_callback(
        {
            "status": "result",
            "agent": "a",
            "task_id": "t2",
            "task_state": "completed",
            "context_id": "ctx2",
        }
    )
    await playback.publish(
        2,
        EXAMPLE,
        complete=True,
        task_id="t2",
        context_id="ctx2",
        html_id=INTERLUDE_HTML,
    )
    await playback.finish_step("来看一道例题。")
    await playback.narrator.control("pause")
    await playback.advance()
    assert playback.states[-1] == "paused"
    assert playback.cue_sheets[-1] == (HTML_ID, "0")
    assert playback.context_changes[-1] == ("ctx2", False)
    assert playback.spoken() == ["开场。", "来看一道例题。"]


async def test_interlude_returns_when_the_main_lecture_finishes_its_current_step() -> None:
    playback = BoardPlayback(cast(Any, None))
    await playback.publish(1, LECTURE[:1], complete=True)
    await playback.advance()
    await playback.request(context_id="ctx2", task_id="t2")
    await playback.finish_step("开场。", advance=False)
    await playback.sent[0].result_callback(
        {
            "status": "result",
            "agent": "a",
            "task_id": "t2",
            "task_state": "completed",
            "context_id": "ctx2",
        }
    )
    await playback.publish(
        2,
        EXAMPLE,
        complete=True,
        task_id="t2",
        context_id="ctx2",
        html_id=INTERLUDE_HTML,
    )
    await playback.finish_step("来看一道例题。")
    await playback.advance()
    assert playback.spoken() == ["开场。", "来看一道例题。", RETURN_LINE]
    assert playback.cue_sheets[-1] == (HTML_ID, "0")
    await playback.advance()
    assert playback.states[-1] == "ended"


@pytest.mark.parametrize("shortcut", [False, True])
async def test_board_interlude_uses_the_pipeline_get_task_receipt(shortcut: bool) -> None:
    class PreparedBackend(LectureBackend):
        async def rpc(self, request: web.Request) -> web.Response:
            data = await request.json()
            reply = await super().rpc(request)
            body = reply.body
            assert isinstance(body, (bytes, bytearray))
            payload = json.loads(body)
            if data["method"] == "GetTask" and data["params"]["id"] == "t2":
                task = payload["result"]
                task.update(id="t2", contextId="ctx2")
                for artifact in task["artifacts"]:
                    if artifact["artifactId"] in {"presentation", "narration"}:
                        artifact["parts"][0]["data"]["htmlId"] = INTERLUDE_HTML
                    if artifact["artifactId"] == "presentation":
                        artifact["parts"][0]["data"]["pages"] = [
                            {"id": "9", "title": "例题", "html": "<p>例题</p>"},
                        ]
                    if artifact["artifactId"] == "narration":
                        artifact["parts"][0]["data"]["steps"] = EXAMPLE
            return web.json_response(payload)

    backend = PreparedBackend(LECTURE if shortcut else QUIZ, ready_s=0, done_s=0)
    models = FakeModels(
        replies=[DELEGATE]
        if shortcut
        else [
            DELEGATE,
            (BOARD[0], {**BOARD[1], "task_id": "t2", "context_id": "ctx2"}),
        ]
    )

    def frames() -> Iterator[Frame]:
        yield from utterance()
        if shortcut:
            yield from silence_until_said(models, LECTURE[0]["text"], then=0.5)
            yield press("pause")
            yield LLMMessagesAppendFrame(
                messages=[preparation_message(agent="interax")],
                run_llm=False,
            )
            yield from silence_until_said(models, PREPARED_OFFER, then=2.5)
        else:
            yield from silence_until_said(models, QUIZ[1]["text"], then=2)
        yield from utterance()
        yield from silence_until_said(models, EXAMPLE[0]["text"], then=3)

    reply = "放黑板上讲一下" if shortcut else BOARD[1]["request"]
    transport = await lecture_session(backend, models, frames(), finals=[ASK, reply])
    assert len(backend.calls) == 1
    cues = server_messages(transport, "lecture_cue")
    boards = [(cue["htmlId"], cue["pageId"]) for cue in cues]
    if shortcut:
        assert len(models.chat_requests) == 1
        assert taught(models) == [LECTURE[0]["text"], PREPARED_OFFER, EXAMPLE[0]["text"]]
        assert boards == [(HTML_ID, "0"), (INTERLUDE_HTML, "9"), (HTML_ID, "0")]
    else:
        assert taught(models) == [QUIZ[0]["text"], QUIZ[1]["text"], EXAMPLE[0]["text"]]
        assert boards == [
            (HTML_ID, "0"),
            (HTML_ID, "1"),
            (INTERLUDE_HTML, "9"),
            (HTML_ID, "1"),
        ]


async def test_interlude_edit_leaves_uploaded_material_for_formal_send() -> None:
    class PreparedBackend(LectureBackend):
        async def rpc(self, request: web.Request) -> web.Response:
            data = await request.json()
            reply = await super().rpc(request)
            if data["method"] == "SendMessage" and (
                data["params"]["message"].get("contextId") == "ctx2"
            ):
                assert isinstance(reply.body, bytes)
                payload = json.loads(reply.body)
                payload["result"]["task"].update(id="t2", contextId="ctx2")
                return web.json_response(payload)
            return reply

    upload = "这是要留给下一堂课的上传材料。"
    backend = PreparedBackend(LECTURE, ready_s=0, done_s=0)
    models = FakeModels(
        replies=[
            DELEGATE,
            (BOARD[0], {**BOARD[1], "context_id": "ctx2", "change": True}),
            ("send_message", {"agent": "interax", "message": "用上传材料开新课"}),
        ]
    )

    def frames() -> Iterator[Frame]:
        yield from utterance()
        yield from silence_until_said(models, "开场。", then=2)
        yield RTVIClientMessageFrame(
            msg_id="material",
            type="lecture-material",
            data={"name": "材料.txt", "text": upload},
        )
        yield from utterance()
        yield from silence(3)
        yield from utterance()
        yield from silence(3)

    await lecture_session(backend, models, frames(), finals=[ASK, "改一下插播", "开新课"])
    assert len(backend.calls) == 3
    assert upload not in backend.calls[1][1]
    assert upload in backend.calls[2][1]


async def test_formal_send_to_existing_context_leaves_material_for_the_next_new_course():
    class MaterialBackend(LectureBackend):
        def __init__(self):
            super().__init__(LECTURE, ready_s=0, done_s=0)
            self.targets = []

        async def rpc(self, request: web.Request) -> web.Response:
            rpc = await request.json()
            response = await super().rpc(request)
            if rpc["method"] == "SendMessage":
                self.targets.append(rpc["params"]["message"].get("contextId"))
            return response

    upload = "这份附件只给新课。"
    backend = MaterialBackend()
    models = FakeModels(
        replies=[
            DELEGATE,
            "收到材料。",
            ("send_message", {"agent": "interax", "message": "续讲旧课", "context_id": "ctx1"}),
            ("send_message", {"agent": "interax", "message": "用上传材料开新课"}),
        ]
    )
    application = lecture_application(LectureConfig(courses=[Course(id="geometry", title="几何")]))

    def frames() -> Iterator[Frame]:
        yield from utterance()
        yield from silence_until_said(models, "开场。", then=2)
        yield RTVIClientMessageFrame(
            msg_id="material",
            type="lecture-material",
            data={"name": "材料.txt", "text": upload},
        )
        yield from silence_until_said(models, "收到材料。", then=1)
        yield from utterance()
        yield from silence(3)
        yield from utterance()
        yield from silence(3)

    await lecture_session(
        backend,
        models,
        frames(),
        finals=[ASK, "续讲", "开新课"],
        application=application,
    )
    assert backend.targets == [None, "ctx1", None]
    assert [upload in text for _, text in backend.calls] == [False, False, True]
    assert all(listed(()) in text for _, text in backend.calls)


@pytest.mark.parametrize("title", ["三角形", ""])
async def test_intent_observes_the_step_when_playback_starts(title: str) -> None:
    observed: list[str] = []
    voice = Notes()
    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, voice),
        user_aggregator=cast(Any, Notes()),
        emit=told_nothing,
        observe_output=observed.append,
    )
    text = "长" * 200 + "到这里。"
    first = step("0", 0, text, pageTitle=title)
    await narrator._on_narration(
        NarrationUpdated("a", "t1", "narration", 1, data={"htmlId": HTML_ID, "steps": [first]})
    )
    assert not observed
    await narrator._advance()

    expected = f"[讲课播报] 《{title}》：" if title else "[讲课播报] "
    assert observed == [expected + "长" * 200]
    assert [frame.text for frame in voice.frames if isinstance(frame, TTSSpeakFrame)] == [text]


async def test_intent_syncs_material_and_courses_without_consuming_the_upload() -> None:
    references: dict[str, str | None] = {}

    async def delegate(
        params: FunctionCallParams, *, metadata: Mapping[str, Any] | None = None
    ) -> None:
        pytest.fail("Client reference updates must not delegate work")

    async with BackendInterface(config=A2AConfig()) as backend:
        application = lecture_application(
            LectureConfig(
                courses=[Course(id="geometry", title="几何"), Course(id="algebra", title="代数")]
            )
        )
        extension = application.create_session(
            VoiceSession(
                conversation_language="zh",
                backend=backend,
                llm=LLMService(),
                tts=cast(Any, Notes()),
                user_aggregator=IdentityFilter(),
                assistant_aggregator=IdentityFilter(),
                recorder=None,
                emit=told_nothing,
                delegate=delegate,
                context_of=lambda _: None,
                set_session_context=references.__setitem__,
            )
        )
        assert extension.start is not None and extension.close is not None
        assert extension.attachment is not None
        narrator = extension.after_output[0]
        upload = "讲义" * 1500 + "这段也要完整上传。"
        try:
            await extension.start()
            assert references["courses"] == "未启用内置课程动画，不依赖预设课程片段"
            await narrator.process_frame(
                RTVIClientMessageFrame(
                    msg_id="courses", type="lecture-courses", data={"courses": ["geometry", "bad"]}
                ),
                FrameDirection.DOWNSTREAM,
            )
            assert (courses := references["courses"]) is not None
            assert "geometry" in courses and "几何" in courses
            assert "代数" not in courses and "bad" not in courses
            await narrator.process_frame(
                RTVIClientMessageFrame(
                    msg_id="material",
                    type="lecture-material",
                    data={"name": "几何.pdf", "text": upload},
                ),
                FrameDirection.DOWNSTREAM,
            )
            assert (preview := references["material"]) is not None
            assert "切勿编造未提供细节" in preview
            assert preview.endswith("讲义" * 1500)
            assert upload in (extension.attachment() or "")
            assert upload not in (extension.attachment() or "")
            assert references["material"] == preview

            await narrator.process_frame(
                RTVIClientMessageFrame(
                    msg_id="courses-empty", type="lecture-courses", data={"courses": []}
                ),
                FrameDirection.DOWNSTREAM,
            )
            assert references["courses"] == "未启用内置课程动画，不依赖预设课程片段"
        finally:
            await extension.close()


@pytest.mark.parametrize("action", ["stop", "goto"])
@pytest.mark.parametrize("arrival", ["receipt_first", "control_first", "artifact_first"])
async def test_late_board_steps_preserve_the_learner_control(action: str, arrival: str) -> None:
    playback = BoardPlayback(cast(Any, None))
    await playback.publish(1, LECTURE)
    await playback.finish_step("开场。")
    await playback.request()
    if arrival == "receipt_first":
        await playback.accept()
    assert (await playback.narrator.control(action, page_id=(HTML_ID, "1")))["status"] == "ok"
    if arrival == "control_first":
        await playback.accept()
    await playback.publish(2, [*LECTURE, *EXAMPLE], complete=True)
    if arrival == "artifact_first":
        await playback.accept()
    if action == "stop":
        await playback.advance(30)
        assert playback.states[-1] == "ended"
        assert playback.cues == ["0"]
        assert playback.narrator.finished(("a", "t1"))
        assert playback.spoken() == ["开场。"]
    else:
        await playback.finish_step("第一点。")
        assert playback.cues == ["0", "1"]


@pytest.mark.parametrize("task_state", ["working", "failed", "canceled", "rejected"])
async def test_board_receipt_preserves_a_pause(task_state: str) -> None:
    now = [100.0]
    voice = Notes()
    sent: list[FunctionCallParams] = []
    results: list[tuple[dict[str, Any], Any]] = []

    async def delegate(params: FunctionCallParams) -> None:
        sent.append(params)

    async def settled(result: dict[str, Any], *, properties: Any = None) -> None:
        results.append((result, properties))

    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, voice),
        user_aggregator=cast(Any, Notes()),
        emit=told_nothing,
        clock=lambda: now[0],
        delegate=delegate,
        context_of=lambda _: "ctx1",
        enable_direct_mode=True,
    )
    await narrator._on_narration(
        NarrationUpdated("a", "t1", "narration", 1, data={"htmlId": HTML_ID, "steps": LECTURE})
    )
    if task_state != "working":
        await narrator.control("pause")
    await narrator.handle_tool(
        FunctionCallParams(
            function_name=BOARD[0],
            tool_call_id="board",
            arguments=BOARD[1],
            llm=cast(Any, None),
            pipeline_worker=cast(Any, None),
            context=LLMContext(),
            result_callback=settled,
        )
    )
    if task_state == "working":
        assert (await narrator.control("pause"))["status"] == "ok"
    await sent[0].result_callback({"status": "accepted", "task_state": task_state})
    await narrator._on_narration(
        NarrationUpdated(
            "a", "t1", "narration", 2, data={"htmlId": HTML_ID, "steps": [*LECTURE, *EXAMPLE]}
        )
    )
    now[0] += 30
    await narrator._advance()
    assert voice.frames == []
    if task_state == "working":
        assert results[0][1].run_llm is False
    else:
        result, properties = results[0]
        assert result["task_state"] == task_state
        assert result["status"] == "error"
        assert properties is None or properties.run_llm is not False


@pytest.mark.parametrize("late", [False, True])
async def test_board_example_is_spoken_before_returning_to_the_unanswered_quiz(
    late: bool,
) -> None:
    now = [100.0]
    voice = Notes()
    states: list[str] = []
    cues: list[str] = []

    async def emit(event: dict[str, Any]) -> None:
        if event["type"] == "lecture_state":
            states.append(event["state"])
        elif event["type"] == "lecture_cue":
            cues.append(event["pageId"])

    async def delegate(params: FunctionCallParams) -> None:
        await params.result_callback({"status": "accepted", "task_state": "working"})

    async def settled(result: dict[str, Any], *, properties: Any = None) -> None:
        assert result["status"] == "accepted"

    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, voice),
        user_aggregator=cast(Any, Notes()),
        emit=emit,
        clock=lambda: now[0],
        delegate=delegate,
        context_of=lambda _: "ctx1",
        enable_direct_mode=True,
    )

    async def finish_step(text: str) -> None:
        now[0] += 1
        await narrator._advance()
        spoken, marker = voice.frames[-2:]
        assert isinstance(spoken, TTSSpeakFrame) and spoken.text.endswith(text)
        assert isinstance(marker, NarrationStepEndFrame)
        await narrator.process_frame(marker, FrameDirection.DOWNSTREAM)

    await narrator._on_narration(
        NarrationUpdated("a", "t1", "narration", 1, data={"htmlId": HTML_ID, "steps": QUIZ})
    )
    await finish_step("开场。")
    await finish_step("选哪个？")
    assert states == ["playing", "waiting"]

    await narrator.handle_tool(
        FunctionCallParams(
            function_name=BOARD[0],
            tool_call_id="board",
            arguments=BOARD[1],
            llm=cast(Any, None),
            pipeline_worker=cast(Any, None),
            context=LLMContext(),
            result_callback=settled,
        )
    )
    if late:
        now[0] += 12
        await narrator._advance()
        assert states[-1] == "waiting"
    await narrator._on_narration(
        NarrationUpdated(
            "a",
            "t1",
            "narration",
            2,
            data={"htmlId": HTML_ID, "steps": [*QUIZ, *EXAMPLE], "complete": True},
        )
    )
    await finish_step("来看一道例题。")
    now[0] += 1
    await narrator._advance()
    assert states[-2:] == ["playing", "waiting"]
    assert cues == ["0", "1", "9", "1"]
    assert (await narrator.answer(1))["right"] is True
    assert [frame.text for frame in voice.frames if isinstance(frame, TTSSpeakFrame)] == [
        "开场。",
        "选哪个？",
        "来看一道例题。",
        "答对了。",
    ]


@pytest.mark.parametrize("recovers", [True, False])
async def test_board_receipt_recovery_returns_to_the_original_quiz(recovers: bool) -> None:
    messages: list[dict[str, Any]] = []

    async def send(request: httpx.Request) -> httpx.Response:
        rpc = json.loads(request.content)
        messages.append(rpc["params"]["message"])
        if len(messages) == 1 or not recovers:
            raise httpx.ReadTimeout("Lost response", request=request)
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": rpc["id"],
                "result": {
                    "task": {
                        "id": "t2",
                        "contextId": "ctx1",
                        "status": {"state": "TASK_STATE_COMPLETED"},
                        "artifacts": [
                            {
                                "artifactId": "narration",
                                "extensions": [NARRATION_EXTENSION],
                                "parts": [
                                    {
                                        "mediaType": "application/json",
                                        "data": {
                                            "htmlId": HTML_ID,
                                            "steps": EXAMPLE,
                                            "complete": True,
                                        },
                                    }
                                ],
                            }
                        ],
                    }
                },
            },
        )

    card = pb.AgentCard(
        name="Lecture",
        supported_interfaces=[
            pb.AgentInterface(
                url="http://test/a2a", protocol_binding="JSONRPC", protocol_version="1.0"
            )
        ],
    )
    card.capabilities.extensions.add(uri=MESSAGE_IDEMPOTENCY_EXTENSION)
    config = A2AConfig()
    async with (
        BackendInterface(config=config) as backend,
        httpx.AsyncClient(transport=httpx.MockTransport(send)) as http,
    ):
        backend._registry.connections["a"] = A2AConnection(
            "a",
            http,
            card,
            config,
            backend._update_task,
            backend._connection_event,
        )
        narration = Narration(backend)
        await narration.start()

        async def delegate(
            params: FunctionCallParams,
            *,
            metadata: Mapping[str, Any] | None = None,
        ) -> None:
            await processor.handle_tool(params, metadata=metadata, application_origin=True)

        playback = BoardPlayback(narration, delegate=delegate)
        processor = BackendTaskProcessor(
            backend=backend,
            user_aggregator=cast(Any, Notes()),
            context=LLMContext(),
        )
        await processor.track_context("a", "ctx1")
        await processor.start()
        subscription = narration.subscribe(playback.narrator._on_narration)
        try:
            await playback.publish(1, QUIZ, complete=True)
            for line in QUIZ[:2]:
                await playback.finish_step(line["text"])
            assert playback.states[-1] == "waiting"

            await playback.request()
            await narration.flush()
            await subscription.flush()
            assert messages == [messages[0], messages[0]]
            request_id = messages[0]["messageId"]
            assert request_id and messages[0]["contextId"] == "ctx1"
            [result] = playback.results
            if recovers:
                assert result["status"] == "accepted" and result["task_id"] == "t2"
                await playback.finish_step(EXAMPLE[0]["text"])
                await playback.advance()
                assert playback.cues == ["0", "1", "9", "1"]
            else:
                assert result["status"] == "error" and result["request_id"] == request_id
                assert "保留原题" in result["message"]
                await playback.advance()
                assert playback.cues == ["0", "1"]
            assert playback.states[-1] == "waiting"
            assert (await playback.narrator.answer(1))["right"] is True
        finally:
            await subscription.close()
            await narration.close()
            await processor.cleanup()


@pytest.mark.parametrize(
    ("state", "final_script", "task_id"),
    [
        ("FAILED", False, "board-task"),
        ("CANCELED", False, "board-task"),
        ("REJECTED", False, "board-task"),
        ("FAILED", True, "t1"),
    ],
)
async def test_a_failed_board_task_restores_the_pause(
    state: str, final_script: bool, task_id: str
) -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        await playback.publish(1, LECTURE)
        await playback.finish_step("开场。")
        await playback.narrator.control("pause")
        await playback.request()
        task = {"id": task_id, "contextId": "ctx1"}
        await backend._update_task("a", {**task, "status": {"state": "TASK_STATE_WORKING"}})
        await playback.accept(task_id)
        if final_script:
            await playback.publish(2, LECTURE, complete=True)
            await playback.advance(30)
            assert playback.spoken() == ["开场。"]
        await backend._update_task("a", {**task, "status": {"state": f"TASK_STATE_{state}"}})
        await playback.advance(30)

        assert playback.states[-1] == "paused"
        assert playback.spoken() == ["开场。"]
        assert (await playback.narrator.control("resume"))["status"] == "ok"
        await playback.finish_step("第一点。")


@pytest.mark.parametrize("terminal_status_only", [False, True])
async def test_a_suspended_quiz_waits_for_all_batches_of_the_same_board_turn(
    terminal_status_only: bool,
) -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        await playback.publish(1, QUIZ)
        await playback.finish_step("开场。")
        await playback.finish_step("选哪个？")
        await playback.request()
        await playback.accept()

        await playback.publish(2, [*QUIZ, *EXAMPLE])
        await playback.finish_step("来看一道例题。")
        await playback.advance()
        assert playback.cues == ["0", "1", "9"]
        assert playback.states[-1] != "waiting"

        second = step("10", 0, "例题的第二段。", turn=1)
        await playback.publish(3, [*QUIZ, *EXAMPLE, second], complete=not terminal_status_only)
        if terminal_status_only:
            await backend._update_task(
                "a",
                {"id": "t1", "contextId": "ctx1", "status": {"state": "TASK_STATE_COMPLETED"}},
            )
        await playback.finish_step("例题的第二段。")
        await playback.advance()
        assert playback.cues == ["0", "1", "9", "10", "1"]
        assert playback.states[-1] == "waiting"
        assert (await playback.narrator.answer(1))["right"] is True


async def test_a_completed_board_task_without_a_script_releases_the_quiz() -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        await playback.publish(1, QUIZ)
        await playback.finish_step("开场。")
        await playback.finish_step("选哪个？")
        await playback.request()
        await playback.accept("no-script")
        await backend._update_task(
            "a",
            {"id": "no-script", "contextId": "ctx1", "status": {"state": "TASK_STATE_COMPLETED"}},
        )
        await playback.advance()
        assert (await playback.narrator.answer(1))["right"] is True


@pytest.mark.parametrize("quiz_state", ["speaking", "waiting", "suspended"])
async def test_a_quiz_replaced_by_an_explanation_reaches_completion(quiz_state: str) -> None:
    playback = BoardPlayback(cast(Any, None))
    await playback.publish(1, QUIZ)
    await playback.finish_step("开场。")
    if quiz_state == "speaking":
        await playback.advance()
        quiz_end = playback.voice.frames[-1]
        assert isinstance(quiz_end, NarrationStepEndFrame)
    else:
        quiz_end = None
        await playback.finish_step("选哪个？")
    if quiz_state == "suspended":
        await playback.request()
        await playback.accept()
    replacement = {key: value for key, value in QUIZ[1].items() if key != "choice"}
    replacement["text"] = "这是普通讲解。"
    if quiz_state == "suspended":
        replacement["turn"] = 1
        updated = [QUIZ[0], replacement, QUIZ[2], *EXAMPLE]
    else:
        updated = [QUIZ[0], replacement, QUIZ[2]]
    await playback.publish(2, updated, complete=True)
    if quiz_end is not None:
        await playback.narrator.process_frame(quiz_end, FrameDirection.DOWNSTREAM)
    await playback.finish_step("这是普通讲解。")
    if quiz_state == "suspended":
        await playback.finish_step("来看一道例题。")
    await playback.finish_step("接着讲。")
    await playback.advance()
    assert playback.states[-1] == "ended"
    assert playback.narrator.finished(("a", "t1"))


async def test_cross_task_board_replacement_clears_suspended_quiz() -> None:
    playback = BoardPlayback(cast(Any, None))
    await playback.publish(1, QUIZ, task_id="t1", complete=True)
    await playback.finish_step("开场。")
    await playback.finish_step("选哪个？")
    await playback.request()
    await playback.accept("t2")

    replacement = step("1", 0, "跨任务替换成普通讲解。", turn=1)
    await playback.narrator._on_narration(
        NarrationUpdated(
            "a",
            "t2",
            "narration",
            2,
            data={
                "htmlId": HTML_ID,
                "steps": [replacement, *EXAMPLE],
                "pages": [
                    {"pageId": "0", "title": "封面", "source": "0"},
                    {"pageId": "1", "title": "讲解", "source": "1-new"},
                    {"pageId": "2", "title": "后页", "source": "2"},
                    {"pageId": "9", "title": "例题", "source": "9"},
                ],
                "complete": True,
            },
        )
    )
    await playback.finish_step("跨任务替换成普通讲解。")
    await playback.finish_step("来看一道例题。")
    await playback.finish_step("接着讲。")
    await playback.advance()
    assert playback.states[-1] == "ended"
    assert playback.narrator._suspended_question is None
    assert playback.narrator._awaiting is None


async def test_stop_and_goto_after_board_request_do_not_rewind_just_said() -> None:
    playback = BoardPlayback(cast(Any, None))
    await playback.publish(1, LECTURE)
    await playback.finish_step("开场。")
    await playback.request()
    assert (await playback.narrator.control("stop"))["status"] == "ok"
    await playback.narrator._drop_model_words(playback.now + 0.2)
    await playback.accept()
    await playback.publish(2, [*LECTURE, *EXAMPLE], complete=True)
    await playback.advance(30)
    assert playback.states[-1] == "ended"
    assert playback.spoken() == ["开场。"]


async def test_failed_board_task_after_fallback_starts_stops_queued_speech() -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        task = {"id": "t1", "contextId": "ctx1", "status": {"state": "TASK_STATE_WORKING"}}
        await backend._update_task("a", task)
        await playback.publish(1, LECTURE, complete=False)
        await playback.finish_step("开场。")
        assert (await playback.narrator.control("pause"))["status"] == "ok"
        await playback.request()
        await playback.accept()
        # Let the wait window expire so fallback narration starts and pre-queues the next step.
        await playback.advance(15)
        assert playback.narrator._speech is not None
        assert any("第一点。" in line for line in playback.spoken())
        # Task then fails without producing the requested page: fallback speech must stop.
        await backend._update_task("a", {**task, "status": {"state": "TASK_STATE_FAILED"}})
        await playback.advance()
        assert playback.states[-1] == "paused"
        assert playback.narrator._speech is None
        assert playback.narrator._ahead is None


async def test_skip_tts_interleaved_system_speech_still_suppresses_resume_on_model_question() -> (
    None
):
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    await playback.publish(1, LECTURE)
    await playback.finish_step("开场。")
    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)

    start = LLMFullResponseStartFrame()
    text = LLMTextFrame("明白了吗？")
    text.skip_tts = True
    end = LLMFullResponseEndFrame()
    # Model frames pass through on_model_frame; even if on_assistant_turn_stopped was consumed
    # early by an interleaved TTSSpeakFrame, LLMFullResponseEndFrame still records the question.
    await narrator.on_model_frame(cast(Any, None), start)
    await narrator.on_model_frame(cast(Any, None), text)
    await narrator.on_model_frame(cast(Any, None), end)
    await narrator.process_frame(start, FrameDirection.DOWNSTREAM)
    await narrator.process_frame(end, FrameDirection.DOWNSTREAM)

    await playback.advance(30)
    assert RESUME_QUESTION not in playback.spoken()


async def test_what_the_learner_asks_for_on_the_board_is_said_next_and_the_lecture_returns():
    backend = BoardBackend(LECTURE, EXAMPLE, extra_s=1.0)
    models = FakeModels(replies=[DELEGATE, BOARD], before_tool_reply=LEAD)

    await lecture_session(
        backend,
        models,
        # Asked while the first step of page 2 is being said.
        [*utterance(), *silence(INTO_PAGE_TWO), *utterance(), *silence(19.0)],
        finals=[ASK, "能不能加一道例题"],
    )

    # The request went into the lecture's own Context, with the page the lecture had reached.
    assert backend.context_ids == ["ctx1"]
    assert (
        backend.calls[-1][1] == "追问（学习者在讲到《第2页》这一页时提出）：加一道例题，一步一步算"
    )
    said = taught(models)
    asked = said.index(LEAD, 1)
    assert said[:3] == [LEAD, "开场。", "第一点。"]
    assert said[asked + 1].endswith("来看一道例题。")
    assert said[asked + 2 :] == [RETURN_LINE + "第一点。", "第二点。"]
    assert len(models.chat_requests) == 2


async def test_a_board_request_made_without_a_word_is_acknowledged_as_being_made():
    backend = BoardBackend(LECTURE, EXAMPLE, extra_s=6.0)
    models = FakeModels(replies=[DELEGATE, BOARD])

    await lecture_session(
        backend,
        models,
        [*utterance(), *silence(14.0), *utterance(), *silence(20.0)],
        finals=[ASK, "能不能加一道例题"],
    )

    said = taught(models)
    wait = said.index("好，我在黑板上补上，稍等一下。")
    example = next(i for i, line in enumerate(said) if line.endswith("来看一道例题。"))
    assert wait < example and RESUME_QUESTION not in said
    assert not any("讲完了" in line for line in said[:example])


async def test_a_board_request_that_adds_nothing_is_owned_up_to():
    backend = BoardBackend(LECTURE, [], extra_s=1.0)
    models = FakeModels(replies=[DELEGATE, BOARD], before_tool_reply=LEAD)

    await lecture_session(
        backend,
        models,
        [*utterance(), *silence(INTO_PAGE_TWO), *utterance(), *silence(14.0)],
        finals=[ASK, "能不能加一道例题"],
    )

    # The request ended and the board is as it was: the learner is told, by the system.
    assert NOTHING_ADDED_LINE in taught(models)


async def test_a_page_that_was_to_be_changed_and_was_not_is_owned_up_to():
    backend = BoardBackend(LECTURE, EXAMPLE, extra_s=1.0)
    change = ("lecture_board", {"request": "把这一页的图改成真正的图", "change": True})
    models = FakeModels(replies=[DELEGATE, change], before_tool_reply=LEAD)

    await lecture_session(
        backend,
        models,
        [*utterance(), *silence(INTO_PAGE_TWO), *utterance(), *silence(16.0)],
        finals=[ASK, "这不是一张图，改一下"],
    )

    said = taught(models)
    # The backend added the example on a new page instead of changing the requested page.
    assert NOT_CHANGED_LINE in said
    assert any(line.endswith("来看一道例题。") for line in said)


class RewordingBackend(BoardBackend):
    """Asked to change a page, it rewrites the page's words and leaves its picture as it was."""

    async def rpc(self, request: web.Request) -> web.Response:
        if self.asked_at is not None and time.monotonic() - self.asked_at >= self.extra_s:
            self.sources["1"] = (
                '{"title": "第2页", "say": "这回图换成了真正的图。", "scene": {"boxes": [1]}}'
            )
        return await super().rpc(request)


async def test_a_picture_that_was_to_change_is_held_to_the_picture_not_the_words():
    backend = RewordingBackend(LECTURE, [], extra_s=1.0)
    backend.sources["1"] = '{"title": "第2页", "say": "看这张图。", "scene": {"boxes": [1]}}'
    change = ("lecture_board", {"request": "把这一页的图改成真正的图", "change": True})
    models = FakeModels(replies=[DELEGATE, change], before_tool_reply=LEAD)

    await lecture_session(
        backend,
        models,
        [*utterance(), *silence(INTO_PAGE_TWO), *utterance(), *silence(14.0)],
        finals=[ASK, "这不是一张图，改一下"],
    )

    # The record differs, but only in what it says: the picture asked about is as it was.
    assert NOTHING_CHANGED_LINE in taught(models)


async def test_a_board_request_that_did_what_was_asked_needs_no_verdict():
    backend = BoardBackend(LECTURE, EXAMPLE, extra_s=1.0)
    models = FakeModels(replies=[DELEGATE, BOARD], before_tool_reply=LEAD)

    await lecture_session(
        backend,
        models,
        [*utterance(), *silence(INTO_PAGE_TWO), *utterance(), *silence(16.0)],
        finals=[ASK, "能不能加一道例题"],
    )

    said = taught(models)
    assert not {NOT_CHANGED_LINE, NOTHING_CHANGED_LINE, NOTHING_ADDED_LINE} & set(said)


async def test_a_slow_board_update_arrives_after_the_lecture_has_gone_on():
    lecture = [
        *LECTURE,
        step("2", 0, "第三页。"),
        step("3", 0, "第四页。"),
        step("4", 0, "第五页。"),
    ]
    backend = BoardBackend(lecture, EXAMPLE, extra_s=15.0)
    models = FakeModels(replies=[DELEGATE, BOARD], before_tool_reply=LEAD)

    await lecture_session(
        backend,
        models,
        [*utterance(), *silence(INTO_PAGE_TWO), *utterance(), *silence(26.0)],
        finals=[ASK, "能不能加一道例题"],
    )

    said = taught(models)
    after = said[said.index(LEAD, 1) + 1 :]
    assert after[0].startswith(narrator_module.MEANWHILE_LINE)
    assert narrator_module.ARRIVED_LINE + "来看一道例题。" in after
    assert RESUME_QUESTION not in after


class SlowBackend(LectureBackend):
    """A lecture whose pages after the first take ``later_s`` to be made."""

    def __init__(self, steps: list[dict[str, Any]], later_s: float):
        super().__init__(steps, done_s=later_s + 0.5)
        self.whole, self.later_s = steps, later_s

    async def rpc(self, request: web.Request) -> web.Response:
        elapsed = time.monotonic() - self.sent_at if self.sent_at else 0.0
        self.steps = self.whole if elapsed >= self.later_s else self.whole[:1]
        return await super().rpc(request)


async def test_a_wait_for_the_next_page_is_said_aloud_once():
    backend = SlowBackend(LECTURE, later_s=14.0)
    models = FakeModels(replies=[DELEGATE], before_tool_reply=LEAD)

    await lecture_session(backend, models, [*utterance(), *silence(26.0)])

    # The opening has been said and nothing follows for a while: the learner is told why.
    assert models.speech_inputs == [LEAD, "开场。", STALL_LINE, "第一点。", "第二点。", END_LINE]


async def test_the_page_is_told_while_later_pages_are_still_being_written():
    told: list[dict[str, Any]] = []

    async def emit(message: dict[str, Any]) -> None:
        told.append(message)

    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, None),
        user_aggregator=cast(Any, Notes()),
        emit=emit,
        context_of={("a", "t1"): "c1"}.get,
    )

    async def arrives(complete: bool, *steps: dict[str, Any]) -> None:
        data = {"htmlId": HTML_ID, "steps": list(steps), "complete": complete}
        await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 1, data=data))

    await arrives(False, step("0", 0, "第一页。"))
    await arrives(False, step("0", 0, "第一页。"), step("1", 0, "第二页。"))
    # The same pages again are not news.
    await arrives(False, step("0", 0, "第一页。"), step("1", 0, "第二页。"))
    await arrives(True, step("0", 0, "第一页。"), step("1", 0, "第二页。"))

    writing = [(m["writing"], m["pages"]) for m in told if m["type"] == "lecture_writing"]
    assert writing == [(True, 1), (True, 2), (False, 2)]


async def test_a_new_lecture_leaves_the_rest_of_the_old_one_unsaid():
    contexts = {("a", "t1"): "c1", ("a", "t2"): "c2", ("a", "t3"): "c2"}
    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, None),
        user_aggregator=cast(Any, Notes()),
        emit=cast(Any, told_nothing),
        context_of=contexts.get,
    )

    async def arrives(task: str, *steps: dict[str, Any]) -> None:
        data = {"htmlId": HTML_ID, "steps": list(steps), "complete": False}
        await narrator._on_narration(NarrationUpdated("a", task, "narration", 1, data=data))

    def up_next() -> str | None:
        picked = narrator._pick()
        return None if picked is None else picked[1]["text"]

    def heard(text: str) -> None:
        track, said = cast(Any, narrator._pick())
        assert said["text"] == text
        track.spoken.add(said["id"])

    await arrives("t1", step("0", 0, "旧课第一句。"), step("0", 1, "旧课第二句。"))
    heard("旧课第一句。")
    # The learner asks for a lecture on something else: another Context.
    await arrives("t2", step("0", 0, "新课。"))
    heard("新课。")
    assert up_next() is None
    # A page of the old lecture that was still being made does not bring it back.
    await arrives(
        "t1",
        step("0", 0, "旧课第一句。"),
        step("0", 1, "旧课第二句。"),
        step("1", 0, "旧课第三句。"),
    )
    assert up_next() is None
    # A follow-up in the new lecture's own Context adds to it.
    await arrives("t3", step("5", 0, "新课的补充。"))
    assert up_next() == "新课的补充。"


async def test_a_question_left_unanswered_gets_one_reminder_of_how_to_answer():
    backend = LectureBackend(QUIZ)
    models = FakeModels(replies=[DELEGATE], before_tool_reply=LEAD)

    await lecture_session(
        backend,
        models,
        # The question has been asked by second eleven; nobody answers for half a minute.
        [*utterance(), *silence(11.0), *silence(31.0), tap(1), *silence(7.0)],
    )

    assert taught(models) == [LEAD, "开场。", "选哪个？", NUDGE_LINE, "答对了。", "接着讲。"]
    assert len(models.chat_requests) == 1


async def test_a_promise_about_the_board_made_without_the_call_is_followed_up():
    backend = BoardBackend(LECTURE, EXAMPLE, extra_s=1.0)
    # The model says it will add a page and calls nothing; asked about it, it makes the call.
    models = FakeModels(replies=[DELEGATE, "好，我在黑板上补一页。", BOARD], before_tool_reply=LEAD)

    await lecture_session(
        backend,
        models,
        [*utterance(), *silence(INTO_PAGE_TWO), *utterance(), *silence(20.0)],
        finals=[ASK, "能不能加一道例题"],
    )

    assert len(models.chat_requests) == 3
    reminder = __import__("json").dumps(models.chat_requests[2]["messages"], ensure_ascii=False)
    assert KEEP_PROMISE_PROMPT[:20] in reminder
    assert backend.context_ids == ["ctx1"]
    said = taught(models)
    assert said[said.index("好，我在黑板上补一页。") + 1 :][:2] == [LEAD, "来看一道例题。"]
    assert RESUME_QUESTION not in said


@pytest.mark.parametrize(
    "said",
    [
        "好，就在例子上一行一行走。",
        "好，做好了我就叫你。",
        "嗯，这回图是画出来了，四个点分开摆。",
        "好，我在黑板上补一页。",
        "好，我直接跳到手算那一页，用五个点的图带着你走。",
    ],
)
def test_words_that_claim_the_board_are_checked_like_a_promise(said: str) -> None:
    assert PROMISE.search(said)


@pytest.mark.parametrize(
    "said",
    ["指针里存的是地址。", "这一页讲的是松弛，黑板上那条边就是斜边。", "好，看下一页。"],
)
def test_plain_answers_are_not_taken_for_a_claim(said: str) -> None:
    assert not PROMISE.search(said)


@pytest.mark.parametrize(
    "in_lecture, reply, expected",
    [
        (True, "先删掉十二页，再把剩下的一页改成走势图。", KEEP_PROMISE_PROMPT),
        (True, "我现在把它删掉。", KEEP_PROMISE_PROMPT),
        (True, "好，那我把这十三页全删掉。", KEEP_PROMISE_PROMPT),
        (True, "我把这一页改成走势图。", KEEP_PROMISE_PROMPT),
        (True, "我刚才只说了要做，还没动手，现在办。", KEEP_PROMISE_PROMPT),
        (True, "好，我就开始做一套股票入门课件。", KEEP_START_PROMPT),
        (True, "我能不能先删掉两页？", None),
        (True, "我把这一页改成走势图行吗", None),
        (True, "你确认以后我就删除这两页。", None),
        (True, "我没法现在把它删掉。", None),
        (True, "把这一页改成图解也是一种讲法。", None),
        (False, "现在开始做课件行吗", None),
        (False, "我还做不到开始做这套课件。", None),
    ],
    ids=[
        "delete-and-edit",
        "delete-it",
        "delete-page",
        "edit",
        "do-it",
        "start",
        "question",
        "ask-edit",
        "confirmation",
        "cannot-delete",
        "plain-explanation",
        "ask-start",
        "cannot-start",
    ],
)
async def test_promise_recovery_only_follows_a_commitment(
    in_lecture: bool,
    reply: str,
    expected: str | None,
) -> None:
    playback = BoardPlayback(cast(Any, None))
    if in_lecture:
        await playback.publish(1, LECTURE, complete=True)
        await playback.finish_step("开场。")
    narrator = playback.narrator
    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    end = LLMFullResponseEndFrame()
    end.metadata[MODEL_REPLY_TEXT] = reply
    model = cast(Notes, narrator._user_aggregator)
    await narrator.on_assistant_frame(cast(Any, model), end)
    await narrator.on_assistant_turn_stopped(
        cast(Any, model),
        AssistantTurnStoppedMessage(reply, False, "2026-12-13T00:00:00Z"),
    )
    recoveries = [frame.messages[0]["content"] for frame in model.frames if frame.run_llm]
    assert recoveries == ([expected] if expected else [])


async def test_promise_to_delete_is_recovered_after_a_lecture_finishes() -> None:
    playback = BoardPlayback(cast(Any, None))
    await playback.publish(1, LECTURE[:1], complete=True)
    await playback.finish_step("开场。")
    await playback.advance(10)
    assert playback.states[-1] == "ended"

    narrator = playback.narrator
    reply = "我现在把它删掉。"
    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    end = LLMFullResponseEndFrame()
    end.metadata[MODEL_REPLY_TEXT] = reply
    model = cast(Notes, narrator._user_aggregator)
    await narrator.on_assistant_frame(cast(Any, model), end)
    await narrator.on_assistant_turn_stopped(
        cast(Any, model),
        AssistantTurnStoppedMessage(reply, False, "2026-12-13T00:00:00Z"),
    )
    assert any(
        frame.run_llm and frame.messages[0]["content"] == KEEP_PROMISE_PROMPT
        for frame in model.frames
    )


async def test_an_answer_that_promises_nothing_is_left_alone():
    backend = LectureBackend(LECTURE)
    models = FakeModels(
        replies=[DELEGATE, "你看，黑板上这条边就是斜边。", "不该有这一轮。"], before_tool_reply=LEAD
    )

    await lecture_session(
        backend,
        models,
        [*utterance(), *silence(INTO_PAGE_TWO), *utterance(), *silence(16.0)],
        finals=[ASK, "哪条是斜边"],
    )

    # Mentioning the board is not a promise to change it: the model is not asked again.
    assert len(models.chat_requests) == 2
    assert "不该有这一轮。" not in models.speech_inputs


class StuckOnce(FakeModels):
    """Speech synthesis that never answers the first request for one sentence."""

    def __init__(self, sentence: str, **kwargs: Any):
        super().__init__(**kwargs)
        self.sentence, self.stuck = sentence, False

    async def speech(self, request: web.Request) -> web.StreamResponse:
        if not self.stuck and (await request.json())["input"] == self.sentence:
            self.stuck = True
            self.speech_inputs.append(self.sentence)
            self.speech_times.append(time.monotonic())
            await __import__("asyncio").sleep(120)
        return await super().speech(request)


async def test_a_step_that_makes_no_sound_is_said_again_instead_of_waited_for():
    backend = LectureBackend(LECTURE)
    models = StuckOnce("第一点。", replies=[DELEGATE], before_tool_reply=LEAD)

    await lecture_session(backend, models, [*utterance(), *silence(32.0)])

    said = taught(models)
    first = said.index("第一点。")
    # Ten seconds without a sound and the step is taken back and said again, introduced like
    # any step that was cut; the lecture then goes on to its end.
    assert said[first + 1] in [bridge + "第一点。" for bridge in BRIDGES]
    assert said[first + 2 :] == ["第二点。"]
    waited = models.speech_times[first + 1] - models.speech_times[first]
    assert 9.0 < waited < 16.0
    assert models.speech_inputs[-1] == END_LINE


async def test_a_plain_command_is_carried_out_without_a_model_round():
    backend = LectureBackend(LECTURE)
    # The model is never asked about the two commands: it has only the delegation to make.
    models = FakeModels(replies=[DELEGATE, "不该有这一轮。"], before_tool_reply=LEAD)

    transport = await lecture_session(
        backend,
        models,
        [
            *utterance(),
            *silence(INTO_PAGE_TWO),
            *utterance(),
            *silence(6.0),
            *utterance(),
            *silence(12.0),
        ],
        finals=[ASK, "先暂停一下。", "好了，继续讲吧。"],
    )

    assert len(models.chat_requests) == 1
    said = taught(models)
    paused = said.index(PAUSE_LINE)
    resumed = said.index(LEADS["resume"] + "第一点。")
    assert said[paused + 1 : resumed] == [] and said[resumed + 1 :] == ["第二点。"]
    assert "不该有这一轮。" not in said
    # The confirmation follows the learner's words by about a second, not by a model's reply.
    cut = max(i for i in range(paused) if said[i] in {"第一点。", "第二点。"})
    assert models.speech_times[paused] - models.speech_times[cut] < 4.5
    states = [message["state"] for message in server_messages(transport, "lecture_state")]
    # The learner spoke over a step: the page shows that it is listening until the pause.
    assert states == ["playing", "listening", "paused", "playing", "ended"]


def turned_to(page: str | None) -> RTVIClientMessageFrame:
    return RTVIClientMessageFrame(msg_id=f"v-{page}", type="lecture-view", data={"page": page})


async def test_this_page_said_aloud_is_the_page_the_learner_turned_to():
    lecture = [
        step("0", 0, "开场。"),
        step("1", 0, "第一点。"),
        step("1", 1, "第二点。"),
        step("2", 0, "第三页。"),
    ]
    backend = LectureBackend(lecture)
    models = FakeModels(replies=[DELEGATE, "不该有这一轮。"], before_tool_reply=LEAD)

    await lecture_session(
        backend,
        models,
        # While page 2 is being told the learner turns back to page 1 and asks for it again.
        [*utterance(), *silence(INTO_PAGE_TWO), turned_to("第1页"), *utterance(), *silence(12.0)],
        finals=[ASK, "这一页再讲一遍。"],
    )

    said = taught(models)
    again = said.index(LEADS["repeat"] + "开场。")
    # The page in front of them is told again, and the lecture goes on from there.
    assert said[again + 1 :] == ["第一点。", "第二点。", "第三页。"]
    assert len(models.chat_requests) == 1


async def test_the_next_page_said_aloud_counts_from_the_page_the_learner_turned_to():
    lecture = [
        step("0", 0, "开场。"),
        step("1", 0, "第一点。"),
        step("2", 0, "第三页。"),
        step("3", 0, "第四页。"),
    ]
    backend = LectureBackend(lecture)
    models = FakeModels(replies=[DELEGATE, "不该有这一轮。"], before_tool_reply=LEAD)

    await lecture_session(
        backend,
        models,
        # While page 2 is being told the learner turns ahead to page 3 and asks for the next.
        [*utterance(), *silence(INTO_PAGE_TWO), turned_to("第3页"), *utterance(), *silence(9.0)],
        finals=[ASK, "下一页。"],
    )

    said = taught(models)
    assert said[-1] == LEADS["next"] + "第四页。"
    assert "第三页。" not in said


async def test_skipping_the_waiting_quiz_advances_from_the_narrated_page() -> None:
    playback = BoardPlayback(cast(Narration, None))
    narrator = playback.narrator
    await playback.publish(
        1,
        [
            step("0", 0, "开场。"),
            step("1", 0, "第二页。"),
            step("2", 0, "第三页。"),
            step("3", 0, "选哪个？", choice=QUIZ[1]["choice"]),
            step("4", 0, "第五页。"),
        ],
        complete=True,
    )
    for text in ("开场。", "第二页。", "第三页。", "选哪个？"):
        await playback.finish_step(text)
    assert playback.states[-1] == "waiting"
    await narrator.process_frame(turned_to_page("第1页", "0"), FrameDirection.DOWNSTREAM)
    assert await narrator.control("next", aloud=True) == {"status": "ok", "action": "next"}

    await playback.finish_step("第五页。")
    assert playback.spoken()[-1] == LEADS["next"] + "第五页。"
    assert playback.cues[-1] == "4"


async def test_a_learner_back_with_the_narration_speaks_of_the_narrated_page_again():
    backend = LectureBackend(LECTURE)
    models = FakeModels(replies=[DELEGATE, "不该有这一轮。"], before_tool_reply=LEAD)

    await lecture_session(
        backend,
        models,
        [
            *utterance(),
            *silence(INTO_PAGE_TWO),
            turned_to("第1页"),
            turned_to(None),
            *utterance(),
            *silence(12.0),
        ],
        finals=[ASK, "这一页再讲一遍。"],
    )

    said = taught(models)
    again = said.index(LEADS["repeat"] + "第一点。")
    assert said[again + 1 :] == ["第二点。"]


def turned_to_page(title: str, page_id: str) -> RTVIClientMessageFrame:
    return RTVIClientMessageFrame(
        msg_id=f"v-{page_id}",
        type="lecture-view",
        data={"page": title, "htmlId": HTML_ID, "pageId": page_id},
    )


def tapped_on(option: int, page_id: str) -> RTVIClientMessageFrame:
    return RTVIClientMessageFrame(
        msg_id=f"m{option}-{page_id}",
        type="lecture-choice",
        data={"option": option, "htmlId": HTML_ID, "pageId": page_id},
    )


# Two pages share a title, as two exercises of one lecture do: only the page id tells them apart.
EXERCISES = {
    "htmlId": HTML_ID,
    "steps": [
        step("0", 0, "开场。"),
        {**step("1", 0, "第一题。"), "pageTitle": "练习"},
        {**step("2", 0, "第二题。"), "pageTitle": "练习"},
    ],
    "complete": True,
    "pages": [{"pageId": page, "title": "", "source": f"源码{page}"} for page in "012"],
}


@pytest.mark.parametrize(
    ("pages", "expected"),
    [([0], "2"), ([2, 3], "1,2"), ([2, 4], None), ([1, 2, 3], None)],
)
async def test_delete_pages_uses_visible_order_and_the_page_in_view(
    pages: list[int], expected: str | None
) -> None:
    sent: list[str] = []
    results: list[dict[str, Any]] = []

    async def delegate(params: FunctionCallParams) -> None:
        assert params.function_name == "send_message"
        assert params.arguments["context_id"] == "ctx1"
        sent.append(params.arguments["message"])
        await params.result_callback({"status": "accepted"})

    async def settled(result: dict[str, Any], *, properties: Any = None) -> None:
        results.append(result)

    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, Notes()),
        user_aggregator=cast(Any, Notes()),
        emit=told_nothing,
        delegate=delegate,
        context_of=lambda _: "ctx1",
    )
    await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 1, data=EXERCISES))
    track = narrator._tracks[("a", "t1")]
    narrator._position = (track, "1")
    await narrator.process_frame(turned_to_page("练习", "2"), FrameDirection.DOWNSTREAM)
    await narrator.handle_tool(
        FunctionCallParams(
            function_name="lecture_delete_pages",
            tool_call_id="remove",
            arguments={"pages": pages},
            llm=cast(Any, None),
            pipeline_worker=cast(Any, None),
            context=LLMContext(),
            result_callback=settled,
        )
    )
    if expected is None:
        assert sent == []
        assert results[-1]["status"] == "error"
        return

    assert sent == [f"删除课件页 ID：{expected}"]
    assert results[-1]["status"] == "accepted"
    assert narrator._line is None
    assert narrator._deletion is not None

    deleted = expected.split(",")
    update = {
        **EXERCISES,
        "steps": [],
        "pages": [page for page in EXERCISES["pages"] if page["pageId"] not in deleted],
        "deletedPageIds": deleted,
    }
    await narrator._on_narration(NarrationUpdated("a", "t2", "narration", 2, data=update))
    assert narrator._deletion is None
    assert narrator._line == f"已删除 {len(deleted)} 页。"
    assert all(page not in track.pages() for page in deleted)


@pytest.mark.parametrize(
    "state",
    ["completed", "failed", "canceled", "rejected", "working", "input_required"],
)
async def test_delete_waits_for_a_large_batch_or_the_task_to_finish(state: str) -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        pages = [step(str(number), 0, f"第{number + 1}页。") for number in range(13)]
        await playback.publish(1, pages, complete=True)
        await playback.finish_step("第1页。")
        await playback.narrator.control("pause")

        async def settled(result: dict[str, Any], **kwargs: Any) -> None:
            assert result["status"] == "accepted"

        async def duplicate(result: dict[str, Any], **kwargs: Any) -> None:
            assert result == {"status": "pending", "reason": "这次删页仍在处理中。"}
            assert kwargs["properties"].run_llm is False

        request = FunctionCallParams(
            function_name="lecture_delete_pages",
            tool_call_id="delete",
            arguments={
                "pages": [
                    *range(2, 14),
                ]
            },
            llm=cast(Any, None),
            pipeline_worker=cast(Any, None),
            context=LLMContext(),
            result_callback=settled,
        )
        await playback.narrator.handle_tool(request)
        assert playback.sent[-1].arguments["message"] == "删除课件页 ID：1,2,3,4,5,6,7,8,9,10,11,12"
        await playback.accept("t2")

        if state in {"working", "input_required"}:
            # Both states can receive later Task updates. Only the terminal states above
            # confirm that the requested deletion can no longer arrive.
            await backend._update_task(
                "a",
                {
                    "id": "t2",
                    "contextId": "ctx1",
                    "status": {"state": state},
                },
            )
            await playback.advance(11)
            assert playback.spoken() == ["第1页。"]
            await playback.advance(60)
            assert playback.spoken()[-1] == "删页还在队列里处理，删完我会告诉你。"
            await playback.narrator.handle_tool(
                replace(
                    request,
                    result_callback=duplicate,
                )
            )
            assert len(playback.sent) == 1
            if state == "input_required":
                await backend._update_task(
                    "a",
                    {
                        "id": "t2",
                        "contextId": "ctx1",
                        "status": {"state": "working"},
                    },
                )
            await playback.narrator._on_narration(
                NarrationUpdated(
                    "a",
                    "t2",
                    "narration",
                    2,
                    context_id="ctx1",
                    data={
                        "htmlId": HTML_ID,
                        "steps": [],
                        "complete": True,
                        "deletedPageIds": [str(number) for number in range(1, 13)],
                    },
                )
            )
            await playback.advance()
            assert playback.spoken()[-1] == "已删除 12 页。"
            await playback.advance(30)
            assert playback.spoken().count("已删除 12 页。") == 1
        else:
            await backend._update_task(
                "a",
                {
                    "id": "t2",
                    "contextId": "ctx1",
                    "status": {"state": state},
                },
            )
            await playback.advance(1)
            assert playback.spoken()[-1] == "还没确认删页结果，请看课件。"
            await playback.narrator.handle_tool(request)
            assert len(playback.sent) == 2


@pytest.mark.parametrize("receipt", ["input_required", "unconfirmed"])
async def test_queued_deletion_allows_resuming_and_still_confirms_later(receipt: str) -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        await playback.publish(
            1, [*LECTURE, step("2", 0, "收尾。")], complete=True, context_id="ctx1"
        )
        await playback.finish_step("开场。")
        await playback.narrator.control("pause")

        async def settled(result: dict[str, Any], **kwargs: Any) -> None:
            if receipt == "unconfirmed":
                assert result["request_id"] == "delete-wire-id"

        await playback.narrator.handle_tool(
            FunctionCallParams(
                function_name="lecture_delete_pages",
                tool_call_id="delete",
                arguments={"pages": [3]},
                llm=cast(Any, None),
                pipeline_worker=cast(Any, None),
                context=LLMContext(),
                result_callback=settled,
            )
        )
        if receipt == "unconfirmed":
            await playback.sent[-1].result_callback(
                {"status": "error", "request_id": "delete-wire-id"}
            )
        else:
            await playback.accept("t2")
            await backend._update_task(
                "a",
                {
                    "id": "t2",
                    "contextId": "ctx1",
                    "status": {"state": "input_required"},
                },
            )
        await playback.advance(60)
        assert playback.spoken()[-1] == "删页还在队列里处理，删完我会告诉你。"
        assert (await playback.narrator.control("resume", aloud=True))["status"] == "ok"
        await playback.finish_step("第一点。")
        await playback.narrator._on_narration(
            NarrationUpdated(
                "a",
                "t2",
                "narration",
                2,
                context_id="ctx1",
                data={"htmlId": HTML_ID, "steps": [], "complete": True, "deletedPageIds": ["2"]},
            )
        )
        await playback.advance()
        assert playback.spoken()[-1] == "已删除 1 页。"


@pytest.mark.parametrize("action", ["switch", "stop"])
@pytest.mark.parametrize("notice", ["confirmed", "queued"])
async def test_leaving_a_deck_discards_its_unspoken_deletion_notice(
    action: str,
    notice: str,
) -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        await playback.publish(1, LECTURE, complete=True, context_id="ctx1")
        await playback.narrator.control("pause")

        async def settled(result: dict[str, Any], **kwargs: Any) -> None:
            assert result["status"] == "accepted"

        await playback.narrator.handle_tool(
            FunctionCallParams(
                function_name="lecture_delete_pages",
                tool_call_id="delete",
                arguments={"pages": [2]},
                llm=cast(Any, None),
                pipeline_worker=cast(Any, None),
                context=LLMContext(),
                result_callback=settled,
            )
        )
        await playback.accept("t2")
        if notice == "confirmed":
            await playback.narrator._on_narration(
                NarrationUpdated(
                    "a",
                    "t2",
                    "narration",
                    2,
                    context_id="ctx1",
                    data={
                        "htmlId": HTML_ID,
                        "steps": [],
                        "complete": True,
                        "deletedPageIds": ["1"],
                    },
                )
            )
        else:
            await playback.narrator.process_frame(
                BotStartedSpeakingFrame(),
                FrameDirection.DOWNSTREAM,
            )
            await playback.advance(60)
        if action == "stop":
            await playback.narrator.control("stop")
        else:
            await playback.publish(
                3,
                [step("0", 0, "另一节课。")],
                complete=True,
                task_id="new",
                context_id="ctx2",
                html_id="other",
            )
        if notice == "queued":
            await playback.narrator.process_frame(
                BotStoppedSpeakingFrame(),
                FrameDirection.DOWNSTREAM,
            )
        await playback.advance(60)
        assert not any("删页" in text or "已删除" in text for text in playback.spoken())


async def test_removing_a_quiz_leaves_a_paused_lecture_paused() -> None:
    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, Notes()),
        user_aggregator=cast(Any, Notes()),
        emit=told_nothing,
        context_of=lambda _: "ctx1",
    )
    data = {**EXERCISES, "steps": QUIZ}
    await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 1, data=data))
    track = narrator._tracks[("a", "t1")]
    track.spoken.add(QUIZ[0]["id"])
    narrator._position = (track, "1")
    narrator._awaiting = (track, QUIZ[1])
    narrator._hold = True
    await narrator._set_state("paused")

    update = {
        **data,
        "steps": [],
        "pages": [page for page in data["pages"] if page["pageId"] != "1"],
        "deletedPageIds": ["1"],
    }
    await narrator._on_narration(NarrationUpdated("a", "t2", "narration", 2, data=update))
    await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 1, data=data))
    assert narrator._hold and narrator._state == "paused"
    assert narrator._awaiting is None
    assert narrator._position is None
    assert narrator._pick() == (track, QUIZ[2])


async def test_narration_uses_the_html_version_of_its_own_task() -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        narration = Narration(backend)
        updates: list[NarrationUpdated] = []

        async def collect(update: NarrationUpdated) -> None:
            updates.append(update)

        await narration.start()
        subscription = narration.subscribe(collect)
        try:
            for task_id, version in [("newer", 8), ("older", 7)]:
                await backend._update_task(
                    "a",
                    {
                        "id": task_id,
                        "contextId": "ctx1",
                        "artifacts": [
                            {
                                "artifactId": "presentation",
                                "extensions": [HTML_EXTENSION],
                                "parts": [
                                    {
                                        "mediaType": "application/json",
                                        "data": {
                                            "htmlId": HTML_ID,
                                            "htmlVersion": version,
                                            "pages": [],
                                        },
                                    }
                                ],
                            },
                            {
                                "artifactId": "narration",
                                "extensions": [NARRATION_EXTENSION],
                                "parts": [
                                    {
                                        "mediaType": "application/json",
                                        "data": {
                                            "htmlId": HTML_ID,
                                            "htmlVersion": 100,
                                            "steps": [],
                                        },
                                    }
                                ],
                            },
                        ],
                    },
                )
            await narration.flush()
            await subscription.flush()
            assert [
                (update.task_id, update.data["htmlVersion"])
                for update in updates
                if update.data is not None
            ] == [("newer", 8), ("older", 7)]
        finally:
            await narration.close()


@pytest.mark.parametrize(
    "arrival", ["late_html", "missing_html", "html_only", "stale_same_task", "same_version"]
)
async def test_numbered_deletion_uses_the_newest_html_after_the_script_arrives(
    arrival: str,
) -> None:
    sent: list[str] = []
    results: list[dict[str, Any]] = []

    async def delegate(params: FunctionCallParams) -> None:
        sent.append(params.arguments["message"])
        await params.result_callback({"status": "accepted"})

    async def settled(result: dict[str, Any], *, properties: Any = None) -> None:
        results.append(result)

    def artifact(artifact_id: str, extension: str, data: dict[str, Any]) -> dict[str, Any]:
        return {
            "artifactId": artifact_id,
            "extensions": [extension],
            "parts": [{"mediaType": "application/json", "data": data}],
        }

    def script(*pages: str, prefix: str = "") -> dict[str, Any]:
        return artifact(
            "narration",
            NARRATION_EXTENSION,
            {
                "htmlId": HTML_ID,
                "steps": [
                    {"id": page, "pageId": page, "step": 0, "text": prefix + page} for page in pages
                ],
                "pages": [{"pageId": page, "title": page} for page in pages],
            },
        )

    def html(version: int, *pages: str) -> dict[str, Any]:
        return artifact(
            "presentation",
            HTML_EXTENSION,
            {
                "htmlId": HTML_ID,
                "htmlVersion": version,
                "pages": [{"id": page, "title": page, "html": "<p>page</p>"} for page in pages],
            },
        )

    async with BackendInterface(config=A2AConfig()) as backend:
        narration = Narration(backend)
        narrator = LectureNarrator(
            narration=narration,
            tts=cast(Any, Notes()),
            user_aggregator=cast(Any, Notes()),
            emit=told_nothing,
            delegate=delegate,
            context_of=lambda _: "ctx1",
        )
        await narration.start()
        subscription = narration.subscribe(narrator._on_narration)

        async def publish(task_id: str, *artifacts: dict[str, Any]) -> None:
            await backend._update_task(
                "a", {"id": task_id, "contextId": "ctx1", "artifacts": list(artifacts)}
            )
            await narration.flush()
            await subscription.flush()

        try:
            if arrival == "html_only":
                await publish("older", html(7, "A", "B"), script("A", "B"))
                await publish("newer", html(8, "B", "A"))
            elif arrival in {"stale_same_task", "same_version"}:
                await publish("same", html(9, "B", "A"), script("B", "A"))
                version = 7 if arrival == "stale_same_task" else 9
                await publish("same", html(version, "A", "B"), script("A", "B", prefix="Revised "))
            else:
                await publish("newer", script("A", "B"))
                if arrival == "late_html":
                    await publish("newer", script("A", "B"), html(8, "A", "B"))
                await publish("older", html(7, "B", "A"), script("B", "A"))
            await narrator.handle_tool(
                FunctionCallParams(
                    function_name="lecture_delete_pages",
                    tool_call_id="remove",
                    arguments={"pages": [1]},
                    llm=cast(Any, None),
                    pipeline_worker=cast(Any, None),
                    context=LLMContext(),
                    result_callback=settled,
                )
            )
            if arrival != "missing_html":
                expected = "A" if arrival == "late_html" else "B"
                assert sent == [f"删除课件页 ID：{expected}"]
                assert results[-1]["status"] == "accepted"
            else:
                assert sent == []
                assert results[-1]["status"] == "error"
        finally:
            await narration.close()


@pytest.mark.parametrize("action", ["goto", "repeat"])
async def test_the_page_button_uses_the_selected_page_even_with_duplicate_titles(action: str):
    now = [100.0]
    voice = Notes()
    messages: list[dict[str, Any]] = []

    async def emit(message: dict[str, Any]) -> None:
        messages.append(message)

    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, voice),
        user_aggregator=cast(Any, Notes()),
        emit=emit,
        clock=lambda: now[0],
    )
    await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 1, data=EXERCISES))
    await narrator.control("pause")

    for ids in [{"pageId": "2"}, {"htmlId": "old-deck", "pageId": "2"}]:
        await narrator.process_frame(
            RTVIClientMessageFrame(
                msg_id="stale",
                type="lecture-control",
                data={"action": action, "page": "练习", **ids},
            ),
            FrameDirection.DOWNSTREAM,
        )
    now[0] += 10.0
    await narrator._advance()
    assert [event["state"] for event in messages if event["type"] == "lecture_state"] == ["paused"]
    assert not voice.frames

    await narrator.process_frame(
        RTVIClientMessageFrame(
            msg_id="selected",
            type="lecture-control",
            data={"action": action, "htmlId": HTML_ID, "pageId": "2"},
        ),
        FrameDirection.DOWNSTREAM,
    )
    # Pause and resume before the selected page's first cue is sent.
    await narrator.control("pause")
    await narrator.control("resume")
    now[0] += 10.0
    await narrator._advance()
    await narrator._finished(cast(Any, narrator._speech))

    assert [frame.text for frame in voice.frames if isinstance(frame, TTSSpeakFrame)] == [
        "第二题。"
    ]
    cue = next(event for event in messages if event["type"] == "lecture_cue")
    assert (cue["htmlId"], cue["pageId"], cue["asked"]) == (HTML_ID, "2", True)


@pytest.mark.parametrize("title", ["练习", ""])
async def test_the_model_is_told_of_the_page_the_learner_turned_to_and_where_the_lecture_is(
    title: str,
):
    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, Notes()),
        user_aggregator=cast(Any, Notes()),
        emit=told_nothing,
    )
    await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 1, data=EXERCISES))
    track = next(iter(narrator._tracks.values()))
    narrator._position = (track, "0")
    assert "第 1 页《第1页》" in cast(str, narrator.where())

    await narrator.process_frame(turned_to_page(title, "2"), FrameDirection.DOWNSTREAM)

    where = cast(str, narrator.where())
    assert where.startswith("学习者现在看到的是课件第 3 页《练习》（共 3 页）")
    assert "讲课还停在第 1 页《第1页》" in where and where.endswith("源码2")
    await narrator.process_frame(turned_to(None), FrameDirection.DOWNSTREAM)
    assert "第 1 页《第1页》" in cast(str, narrator.where())


async def test_repeat_picks_the_revised_script_for_the_same_page():
    voice = Notes()
    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, voice),
        user_aggregator=cast(Any, Notes()),
        emit=told_nothing,
    )
    for task, text in [("original", "旧讲稿。"), ("revision", "新讲稿。")]:
        data = {"htmlId": HTML_ID, "steps": [step("1", 0, text)], "complete": True}
        await narrator._on_narration(NarrationUpdated("a", task, "narration", 1, data=data))
    assert (await narrator.control("repeat", page_id=(HTML_ID, "1")))["status"] == "ok"
    narrator._not_before = 0.0
    await narrator._advance()
    assert [frame.text for frame in voice.frames if isinstance(frame, TTSSpeakFrame)] == [
        "新讲稿。"
    ]


async def test_an_unscripted_page_keeps_its_view_and_reports_unavailable_narration():
    voice = Notes()
    messages: list[dict[str, Any]] = []

    async def emit(message: dict[str, Any]) -> None:
        messages.append(message)

    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, voice),
        user_aggregator=cast(Any, Notes()),
        emit=emit,
    )
    data = {
        "htmlId": HTML_ID,
        "steps": [step("0", 0, "看正方形。")],
        "pages": [
            {"pageId": "0", "title": "方形", "shows": "正方形"},
            {"pageId": "1", "title": "三角", "shows": "三角形"},
        ],
        "complete": False,
    }
    await narrator._on_narration(NarrationUpdated("a", "t", "narration", 1, data=data))
    await narrator._advance()
    await narrator._cue(cast(Any, narrator._speech))
    await narrator.process_frame(turned_to_page("三角", "1"), FrameDirection.DOWNSTREAM)

    where = cast(str, narrator.where())
    assert where.startswith("学习者现在看到的是课件第 2 页《三角》（共 2 页）")
    assert where.endswith("三角形") and "讲课还停在第 1 页" in where
    await narrator.process_frame(
        RTVIClientMessageFrame(
            msg_id="unscripted",
            type="lecture-control",
            data={"action": "goto", "htmlId": HTML_ID, "pageId": "1"},
        ),
        FrameDirection.DOWNSTREAM,
    )
    assert messages[-1] == {
        "type": "lecture_control_unavailable",
        "htmlId": HTML_ID,
        "pageId": "1",
    }
    assert [frame.text for frame in voice.frames if isinstance(frame, TTSSpeakFrame)] == [
        "看正方形。"
    ]


async def test_resuming_a_paused_quiz_shows_that_it_is_waiting_again():
    messages: list[dict[str, Any]] = []

    async def emit(message: dict[str, Any]) -> None:
        messages.append(message)

    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, Notes()),
        user_aggregator=cast(Any, Notes()),
        emit=emit,
    )
    data = {"htmlId": HTML_ID, "steps": [QUIZ[1]], "complete": True}
    await narrator._on_narration(NarrationUpdated("a", "t", "narration", 1, data=data))
    await narrator._advance()
    await narrator._finished(cast(Any, narrator._speech))
    await narrator.control("pause")
    await narrator.control("resume")
    assert [event["state"] for event in messages if event["type"] == "lecture_state"] == [
        "playing",
        "waiting",
        "paused",
        "waiting",
    ]
    assert messages[-1]["options"] == ["甲", "乙"]


async def test_a_board_request_on_a_page_turned_to_is_held_to_that_page():
    asked: list[str] = []

    async def delegate(params: FunctionCallParams) -> None:
        asked.append(params.arguments["message"])
        await params.result_callback({"status": "accepted"})

    async def settled(result: Any, *, properties: Any = None) -> None:
        pass

    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, Notes()),
        user_aggregator=cast(Any, Notes()),
        emit=told_nothing,
        delegate=delegate,
        context_of=lambda key: "ctx1",
    )
    await narrator._on_narration(
        NarrationUpdated("a", "t1", "narration", 1, data={**EXERCISES, "complete": False})
    )
    track = next(iter(narrator._tracks.values()))
    narrator._position = (track, "0")
    await narrator.process_frame(turned_to_page("练习", "2"), FrameDirection.DOWNSTREAM)

    await narrator._board(
        FunctionCallParams(
            function_name="lecture_board",
            tool_call_id="c1",
            arguments={"request": "把这页的图改成真实的曲线", "change": True},
            llm=cast(Any, None),
            pipeline_worker=cast(Any, None),
            context=LLMContext(),
            result_callback=settled,
        )
    )
    # The backend changed the narrated page and left the one the learner asked about as it was.
    pages = [
        {**page, "source": "改过的源码0"} if page["pageId"] == "0" else page
        for page in EXERCISES["pages"]
    ]
    await narrator._on_narration(
        NarrationUpdated("a", "t1", "narration", 2, data={**EXERCISES, "pages": pages})
    )

    assert asked == ["修改（学习者翻到《练习》这一页时提出）：把这页的图改成真实的曲线"]
    assert narrator._line == NOTHING_CHANGED_LINE


async def test_a_choice_tapped_on_another_pages_question_does_not_answer_the_one_asked():
    voice = Notes()
    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, voice),
        user_aggregator=cast(Any, Notes()),
        emit=told_nothing,
    )
    choice = QUIZ[1]["choice"]
    data = {
        "htmlId": HTML_ID,
        "steps": [step("1", 0, "选哪个？", choice=choice), step("3", 0, "另一题？", choice=choice)],
        "complete": True,
    }
    await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 1, data=data))
    await narrator._advance()
    await narrator._finished(cast(Any, narrator._speech))

    def said() -> list[str]:
        return [frame.text for frame in voice.frames if isinstance(frame, TTSSpeakFrame)]

    # The learner turned to the page with the other question and picked its right option.
    await narrator.process_frame(tapped_on(1, "3"), FrameDirection.DOWNSTREAM)
    assert said() == ["选哪个？"]
    # On the page the lecture asks about, the same kind of tap is the answer.
    await narrator.process_frame(tapped_on(0, "1"), FrameDirection.DOWNSTREAM)
    assert said() == ["选哪个？", "不是这个。再想想。"]
    # A page that names no page answers the question asked, as it always did.
    await narrator._finished(cast(Any, narrator._speech))
    await narrator.process_frame(tap(1), FrameDirection.DOWNSTREAM)
    assert said()[-1] == "答对了。"


class Paused:
    """A lecture that is paused: what the commands in front of the model ask of a narrator."""

    def __init__(self) -> None:
        self.taken: list[str] = []

    def plain_command(self, text: str) -> str | None:
        return "resume" if text == "继续讲。" else None

    async def command(self, text: str, *, context: LLMContext | None = None) -> bool:
        self.taken.append(text)
        return True

    def sync_prepared_messages(self, messages: Sequence[object]) -> None:
        pass

    def standing_note(self) -> str | None:
        return None


def turn_of(text: str, *, ahead: bool) -> LLMContextFrame:
    return LLMContextFrame(
        context=LLMContext(messages=[{"role": "user", "content": text}]), speculation=ahead
    )


async def test_a_reply_made_ahead_does_not_stand_for_a_command():
    lecture = Paused()

    down, up = await run_test(
        narrator_module.LectureCommands(cast(Any, lecture)),
        frames_to_send=[turn_of("继续讲。", ahead=True), turn_of("继续讲。", ahead=False)],
    )

    # The reply made ahead is withdrawn in both directions and the model is asked nothing;
    # the command is carried out when the turn has ended.
    assert [type(frame) for frame in down] == [EagerEndOfTurnCancelFrame]
    assert [type(frame) for frame in up] == [EagerEndOfTurnCancelFrame]
    assert lecture.taken == ["继续讲。"]


async def test_a_reply_made_ahead_to_anything_else_is_left_to_the_model():
    lecture = Paused()

    down, up = await run_test(
        narrator_module.LectureCommands(cast(Any, lecture)),
        frames_to_send=[turn_of("这个公式是什么意思", ahead=True)],
    )

    assert [type(frame) for frame in down] == [LLMContextFrame]
    assert list(up) == [] and lecture.taken == []


def preparation_message(
    *,
    context_id: str = "ctx2",
    task_id: str = "t2",
    title: str = "做多与做空",
    agent: str = "a",
    text: str | None = None,
    report_id: str | None = None,
) -> ChatCompletionUserMessageParam:
    return {
        "role": "user",
        "content": PREPARATION_REPORT_PREFIX
        + json.dumps(
            {
                "report_id": report_id or f"report-{agent}-{context_id}-{task_id}",
                "agent": agent,
                "context_id": context_id,
                "task_id": task_id,
                "text": text or f"补充课件《{title}》已完成，2 页可独立使用。",
                "requested_skill": "live-lecture",
            },
            ensure_ascii=False,
        ),
    }


async def test_prepared_handoff_note_follows_the_learner_and_disappears_on_use() -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    frame = LLMContextFrame(
        context=LLMContext(
            messages=[
                preparation_message(),
                {"role": "user", "content": "请接手准备好的内容"},
            ]
        )
    )
    commands = narrator_module.LectureCommands(narrator)

    async def select_preparation(processor: FrameProcessor, outgoing: Frame) -> None:
        if outgoing is not frame:
            return
        last = frame.context.messages[-1]
        assert isinstance(last, dict) and last["role"] == "developer"
        note = last["content"]
        assert isinstance(note, str)
        assert all(
            value in note
            for value in (
                "get_task",
                "agent=a",
                "context_id=ctx2",
                "task_id=t2",
            )
        )
        await receive_formal_task(playback, "t2", "ctx2", "working")

    commands.add_event_handler("on_before_push_frame", select_preparation)
    second = LLMContextFrame(context=frame.context)
    await run_test(commands, frames_to_send=[frame, second])
    assert frame.context.messages[-1] == {"role": "user", "content": "请接手准备好的内容"}


async def deliver_preparation(
    playback: BoardPlayback,
    message: ChatCompletionUserMessageParam,
) -> None:
    narrator = playback.narrator
    await narrator.on_user_aggregator_frame(
        narrator,
        LLMMessagesAppendFrame(messages=[message], run_llm=False),
    )


PREPARED_OFFER = "刚才聊的做多与做空我整理好板书了，要不要放黑板上讲一下？"
REDRAW_QUESTION = "这部分板书刚才没取到，要我重新给你画吗？"


async def test_prepared_report_does_not_take_over_a_resume_question() -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    await playback.publish(1, LECTURE, complete=True)
    await playback.finish_step("开场。")
    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await playback.advance(3)
    assert playback.spoken()[-1] == RESUME_QUESTION

    await deliver_preparation(playback, preparation_message())
    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await playback.advance(2.51)
    assert playback.spoken()[-1] == RESUME_QUESTION
    assert await narrator.command("好")
    assert playback.sent == []
    await playback.finish_step("第一点。")


@pytest.mark.parametrize("during_pause", ["stop", "speaking", "cancel report"])
async def test_prepared_invitation_rechecks_state_after_the_pause_notice(
    during_pause: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    await playback.publish(1, LECTURE, complete=True)
    await playback.finish_step("开场。")
    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await deliver_preparation(playback, preparation_message())

    paused, release = asyncio.Event(), asyncio.Event()

    async def emit(event: dict[str, Any]) -> None:
        await playback.emit(event)
        if event["type"] == "lecture_state" and event["state"] == "paused":
            paused.set()
            await release.wait()

    monkeypatch.setattr(narrator, "_emit", emit)
    tick = asyncio.create_task(playback.advance(3))
    try:
        await asyncio.wait_for(paused.wait(), timeout=2)
        if during_pause == "stop":
            assert (await narrator.control("stop"))["status"] == "ok"
        elif during_pause == "speaking":
            await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        else:
            await deliver_preparation(
                playback,
                preparation_message(
                    text="任务取消",
                    report_id="cancelled",
                ),
            )
    finally:
        release.set()
        await tick

    assert PREPARED_OFFER not in playback.spoken()
    if during_pause != "cancel report":
        assert RESUME_QUESTION not in playback.spoken()
    else:
        assert playback.spoken()[-1] == RESUME_QUESTION


async def test_model_board_call_after_prepared_invitation_returns_to_the_lecture() -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    await playback.publish(1, LECTURE, complete=True)
    await playback.finish_step("开场。")
    await playback.advance()
    assert playback.spoken()[-1].endswith("第一点。")
    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await deliver_preparation(playback, preparation_message(agent="other"))
    await playback.advance(3)
    assert playback.spoken()[-1] == PREPARED_OFFER

    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    learner = turn_of("好，如果还是原来的例子就放上来。", ahead=False)
    down, _ = await run_test(
        narrator_module.LectureCommands(narrator),
        frames_to_send=[learner],
    )
    assert list(down) == [learner]
    start = LLMFullResponseStartFrame()
    await narrator.on_model_frame(narrator, start)
    await narrator.process_frame(start, FrameDirection.DOWNSTREAM)
    assert narrator.plain_command("好") is None

    args = {"request": "放上原来准备的例子", "context_id": "ctx2", "task_id": "t2"}
    started = FunctionCallsStartedFrame(
        [
            FunctionCallFromLLM("lecture_board", "board", args, learner.context),
        ]
    )
    await narrator.on_model_frame(narrator, started)
    await narrator.process_frame(started, FrameDirection.DOWNSTREAM)
    end = LLMFullResponseEndFrame()
    await narrator.on_model_frame(narrator, end)
    await narrator.process_frame(end, FrameDirection.DOWNSTREAM)
    await playback.request(**args)
    (sent,) = playback.sent
    assert sent.function_name == "get_task"
    assert sent.arguments == {"agent": "other", "context_id": "ctx2", "task_id": "t2"}
    await playback.publish(
        2,
        EXAMPLE,
        task_id="t2",
        context_id="ctx2",
        complete=True,
        html_id=INTERLUDE_HTML,
        agent="other",
    )
    result = {
        "status": "result",
        "agent": "other",
        "task_id": "t2",
        "context_id": "ctx2",
        "task_state": "completed",
    }
    await sent.result_callback(result)
    settled = FunctionCallResultFrame("lecture_board", "board", args, result)
    await narrator.on_model_frame(narrator, settled)
    await narrator.process_frame(settled, FrameDirection.DOWNSTREAM)
    await playback.advance(5)
    await playback.finish_step(EXAMPLE[0]["text"], advance=False)
    await playback.advance()
    assert playback.spoken()[-1] == RETURN_LINE + "第一点。"


@pytest.mark.parametrize("revision", ["new task", "correction", "backend cancel"])
async def test_prepared_invitation_uses_the_current_task_for_its_context(revision: str) -> None:
    llm = cast(LLMService, IdentityFilter())

    async def get_task(params: FunctionCallParams) -> None:
        playback.sent.append(params)
        await playback.publish(
            2,
            EXAMPLE,
            task_id="t3",
            context_id="ctx2",
            complete=True,
            html_id=INTERLUDE_HTML,
        )
        await params.result_callback(
            {
                "status": "result",
                "agent": "a",
                "task_id": "t3",
                "task_state": "completed",
                "context_id": "ctx2",
            }
        )

    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend), llm=llm, delegate=get_task)
        narrator = playback.narrator
        await playback.publish(1, LECTURE, complete=True)
        await playback.finish_step("开场。")
        await narrator.control("pause")
        original = preparation_message()
        await deliver_preparation(playback, original)
        await playback.advance(3)
        assert playback.spoken()[-1] == PREPARED_OFFER

        updated = preparation_message(task_id="t3")
        if revision == "new task":
            await deliver_preparation(playback, updated)
            narrator.sync_prepared_messages([original, updated])
            note = narrator.standing_note() or ""
            assert "提议" in note and note.count("task_id=t3") == 2 and "task_id=t2" not in note
        elif revision == "correction":
            correction = preparation_message(text="任务已取消，讲稿曾经已完成。")
            await deliver_preparation(playback, correction)
            narrator.sync_prepared_messages([original, correction])
            assert "task_id=t2" not in (narrator.standing_note() or "")
        else:
            await backend._update_task(
                "a",
                {"id": "t2", "contextId": "ctx2", "status": {"state": "canceled"}},
            )

        reply = turn_of("好", ahead=False)
        down, _ = await run_test(
            Pipeline([narrator_module.LectureCommands(narrator), llm]),
            frames_to_send=[reply],
        )
        if revision == "new task":
            assert list(down) == []
            (sent,) = playback.sent
            assert sent.arguments == {"agent": "a", "context_id": "ctx2", "task_id": "t3"}
            await playback.finish_step(EXAMPLE[0]["text"])
            await playback.advance()
            narrator.sync_prepared_messages([original, updated])
            note = narrator.standing_note() or ""
            assert "task_id=t2" in note and "task_id=t3" not in note
        else:
            assert list(down) == [reply]
            assert playback.sent == []


async def test_canceled_invitation_does_not_reopen_when_its_context_gets_a_new_task() -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    await playback.publish(1, LECTURE, complete=True)
    await playback.finish_step("开场。")
    await narrator.control("pause")
    await deliver_preparation(playback, preparation_message())
    await playback.advance(3)
    assert playback.spoken()[-1] == PREPARED_OFFER

    await deliver_preparation(playback, preparation_message(text="任务已取消"))
    await deliver_preparation(playback, preparation_message(task_id="t3"))
    note = narrator.standing_note() or ""
    assert "task_id=t3" in note and "系统刚向学习者提议" not in note
    assert not await narrator.command("好")


async def test_consuming_a_prepared_task_keeps_a_new_task_in_its_context() -> None:
    llm = cast(LLMService, IdentityFilter())

    async def get_task(params: FunctionCallParams) -> None:
        playback.sent.append(params)
        await playback.publish(
            2,
            EXAMPLE,
            task_id="t2",
            context_id="ctx2",
            complete=True,
            html_id=INTERLUDE_HTML,
        )
        await params.result_callback(
            {
                "status": "result",
                "agent": "a",
                "task_id": "t2",
                "task_state": "completed",
                "context_id": "ctx2",
            }
        )

    playback = BoardPlayback(cast(Any, None), llm=llm, delegate=get_task)
    narrator = playback.narrator
    await playback.publish(1, LECTURE, complete=True)
    await playback.finish_step("开场。")
    await narrator.control("pause")
    original = preparation_message()
    await deliver_preparation(playback, original)
    await playback.advance(3)
    assert playback.spoken()[-1] == PREPARED_OFFER

    await run_test(
        Pipeline([narrator_module.LectureCommands(narrator), llm]),
        frames_to_send=[turn_of("好", ahead=False)],
    )
    updated = preparation_message(task_id="t3")
    await deliver_preparation(playback, updated)
    assert "task_id=t3" not in (narrator.standing_note() or "")
    await playback.finish_step(EXAMPLE[0]["text"])
    await playback.advance()
    narrator.sync_prepared_messages([original, updated])
    await playback.advance(3)
    note = narrator.standing_note() or ""
    assert "task_id=t3" in note and "task_id=t2" not in note
    assert playback.spoken().count(PREPARED_OFFER) == 1


async def test_prepared_revision_from_a_previous_lecture_does_not_prompt() -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    await playback.publish(1, LECTURE, complete=True)
    await playback.finish_step("开场。")
    await deliver_preparation(playback, preparation_message())
    await receive_formal_task(playback, "new", "next", "working")
    await playback.publish(2, LECTURE, task_id="new", context_id="next", complete=True)
    await playback.finish_step("开场。")
    await narrator.control("pause")
    await deliver_preparation(playback, preparation_message(task_id="t3", report_id="revision"))
    await playback.advance(3)
    assert PREPARED_OFFER not in playback.spoken()
    assert "task_id=t3" in (narrator.standing_note() or "")


async def test_a_live_preparation_stays_eligible_after_history_sync() -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    await playback.publish(1, LECTURE, complete=True)
    await playback.finish_step("开场。")
    await narrator.control("pause")
    report = preparation_message()
    narrator.sync_prepared_messages([report])
    await playback.advance()
    assert PREPARED_OFFER not in playback.spoken()

    await deliver_preparation(playback, report)
    narrator.sync_prepared_messages([report])
    await playback.advance()
    assert playback.spoken()[-1] == PREPARED_OFFER


async def test_historical_prepared_note_keeps_the_last_three_usable_contexts() -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        reports = [preparation_message(context_id=f"c{n}", task_id=f"t{n}") for n in range(4)]
        reports.append(preparation_message(context_id="c3", task_id="new"))
        await backend._update_task(
            "a",
            {"id": "new", "contextId": "c3", "status": {"state": "canceled"}},
        )
        narrator = playback.narrator
        narrator.sync_prepared_messages(reports)
        narrator.sync_prepared_messages(reports)
        note = narrator.standing_note() or ""
        assert "context_id=c0" not in note and "task_id=new" not in note
        assert note.index("task_id=t3") < note.index("task_id=t2") < note.index("task_id=t1")


async def test_prepared_note_excludes_unsupported_agents_and_switches_to_get_task_on_end() -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    narrator._lectures = lambda agent: agent == "a"
    opening = LECTURE[:1]
    await playback.publish(1, opening, complete=True)
    await deliver_preparation(playback, preparation_message())
    await deliver_preparation(playback, preparation_message(agent="unsupported", task_id="other"))
    await playback.advance()
    active = narrator.standing_note() or ""
    assert "lecture_board" in active and "task_id=t2" in active and "task_id=other" not in active
    await playback.finish_step("开场。", advance=False)
    await playback.advance(3)
    assert playback.states[-1] == "ended"
    ended = narrator.standing_note() or ""
    assert "get_task" in ended and "task_id=t2" in ended and "lecture_board" not in ended


@pytest.mark.parametrize("replacement", [False, True])
async def test_tool_round_refreshes_the_previous_prepared_note_in_place(replacement: bool) -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    initial: ChatCompletionUserMessageParam = {"role": "user", "content": "请接手准备好的内容"}
    context = LLMContext(messages=[preparation_message(), initial])
    first, second = LLMContextFrame(context=context), LLMContextFrame(context=context)
    tool: ChatCompletionToolMessageParam = {
        "role": "tool",
        "tool_call_id": "formal-t2",
        "content": "{}",
    }
    commands = narrator_module.LectureCommands(narrator)

    async def use_preparation(processor: FrameProcessor, outgoing: Frame) -> None:
        if outgoing is first:
            previous = context.messages[-1]
            assert isinstance(previous, dict) and previous["role"] == "developer"
            content = previous["content"]
            assert isinstance(content, str) and "task_id=t2" in content
            await receive_formal_task(playback, "t2", "ctx2", "working")
            if replacement:
                await deliver_preparation(
                    playback,
                    preparation_message(context_id="ctx3", task_id="t3"),
                )
            context.add_messages([tool])

    commands.add_event_handler("on_before_push_frame", use_preparation)
    await run_test(commands, frames_to_send=[first, second])
    tail = context.messages[2:]
    assert tail[-1] == tool
    if replacement:
        assert len(tail) == 2
        note = tail[0]
        assert isinstance(note, dict) and note["role"] == "developer"
        content = note["content"]
        assert isinstance(content, str) and "task_id=t3" in content and "task_id=t2" not in content
    else:
        assert tail == [tool]


async def test_prepared_fast_handoff_reports_a_working_task_that_fails_later() -> None:
    llm = cast(LLMService, IdentityFilter())

    async def get_task(params: FunctionCallParams) -> None:
        playback.sent.append(params)
        await params.result_callback(
            {
                "status": "result",
                "agent": params.arguments["agent"],
                "context_id": params.arguments["context_id"],
                "task_id": params.arguments["task_id"],
                "task_state": "working",
            }
        )

    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend), llm=llm, delegate=get_task)
        narrator = playback.narrator
        await playback.publish(1, LECTURE, complete=True)
        await playback.finish_step("开场。")
        await narrator.control("pause")
        await deliver_preparation(playback, preparation_message())
        await playback.advance(3)
        down, _ = await run_test(
            Pipeline([narrator_module.LectureCommands(narrator), llm]),
            frames_to_send=[turn_of("好", ahead=False)],
        )
        assert list(down) == []
        assert playback.spoken()[-1] == PREPARED_OFFER
        await backend._update_task(
            "a",
            {"id": "t2", "contextId": "ctx2", "status": {"state": "failed"}},
        )
        await playback.advance()
        assert playback.spoken()[-1] == REDRAW_QUESTION
        await deliver_preparation(playback, preparation_message(context_id="ctx3", task_id="t3"))
        await playback.advance(3)
        assert playback.spoken()[-1] == REDRAW_QUESTION
        assert playback.spoken().count(REDRAW_QUESTION) == 1


@pytest.mark.parametrize("pause", ["interrupted", "explicit"])
async def test_a_prepared_board_plays_then_restores_the_main_lecture(pause: str) -> None:
    llm = cast(LLMService, IdentityFilter())

    agent = "other" if pause == "explicit" else "a"

    async def get_task(params: FunctionCallParams) -> None:
        playback.sent.append(params)
        await playback.publish(
            2,
            EXAMPLE,
            task_id="t2",
            context_id="ctx2",
            complete=True,
            html_id=INTERLUDE_HTML,
            agent=agent,
        )
        await params.result_callback(
            {
                "status": "result",
                "agent": agent,
                "task_id": "t2",
                "task_state": "completed",
                "context_id": "ctx2",
            }
        )

    playback = BoardPlayback(cast(Any, None), llm=llm, delegate=get_task)
    narrator = playback.narrator
    await playback.publish(1, LECTURE, complete=True)
    await playback.finish_step("开场。")
    if pause == "explicit":
        await narrator.control("pause")
    else:
        await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    report = preparation_message(agent=agent)
    await deliver_preparation(playback, report)
    await playback.advance(3)
    assert playback.spoken()[-1] == PREPARED_OFFER
    assert RESUME_QUESTION not in playback.spoken()
    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)

    down, up = await run_test(
        Pipeline([narrator_module.LectureCommands(narrator), llm]),
        frames_to_send=[turn_of("好啊", ahead=True), turn_of("好啊", ahead=False)],
    )
    assert [type(frame) for frame in down] == [EagerEndOfTurnCancelFrame]
    assert [type(frame) for frame in up] == [EagerEndOfTurnCancelFrame]
    (sent,) = playback.sent
    assert sent.function_name == "get_task"
    assert sent.arguments == {"agent": agent, "context_id": "ctx2", "task_id": "t2"}
    await playback.finish_step(EXAMPLE[0]["text"])
    await playback.advance()
    assert playback.cue_sheets[-1] in [(HTML_ID, "0"), (HTML_ID, "1")]
    if pause == "explicit":
        assert playback.states[-1] == "paused"
        assert playback.spoken()[-1] == EXAMPLE[0]["text"]
    else:
        assert playback.spoken()[-1] == RETURN_LINE + "第一点。"
    assert "task_id=t2" not in (narrator.standing_note() or "")


@pytest.mark.parametrize(
    ("said", "taken"),
    [
        ("不用了", "decline"),
        ("不用了，接着讲", "resume"),
        ("可以讲吗？", "model"),
        ("不用继续讲", "model"),
        ("不需要继续讲", "model"),
        ("放黑板上，换一个例子", "model"),
    ],
)
async def test_prepared_invitation_routes_the_whole_reply(said: str, taken: str) -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    await playback.publish(1, LECTURE, complete=True)
    await playback.finish_step("开场。")
    await narrator.control("pause")
    await deliver_preparation(playback, preparation_message())
    await playback.advance(3)
    assert playback.spoken()[-1] == PREPARED_OFFER

    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    committed = turn_of(said, ahead=False)
    down, _ = await run_test(
        narrator_module.LectureCommands(narrator),
        frames_to_send=[committed],
    )
    assert playback.sent == []
    if taken == "model":
        assert list(down) == [committed]
        note = committed.context.messages[-1]
        assert isinstance(note, dict) and note["role"] == "developer"
        content = note["content"]
        assert isinstance(content, str)
        assert "lecture_board" in content and "task_id=t2" in content and "提议" in content
        await narrator.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        assert narrator.plain_command("好") is None
    else:
        assert list(down) == []
        assert narrator.plain_command("好") is None
        if taken == "decline":
            assert playback.spoken()[-1] == "好，先不放黑板，要接着讲随时叫我。"
            await deliver_preparation(playback, preparation_message(task_id="t3"))
            await playback.advance(60)
            assert playback.spoken().count(PREPARED_OFFER) == 1
            assert playback.states[-1] == "paused"
        else:
            await playback.finish_step("第一点。")


@pytest.mark.parametrize(
    "reason",
    [
        "historical",
        "failed report",
        "unsupported agent",
        "failed task",
        "main context",
        "previous lecture",
        "before stop",
        "speaking",
        "user",
        "vad",
        "model",
        "tool",
        "settling",
        "deletion",
        "board",
        "choice",
        "clarification",
        "question",
        "pending offer",
    ],
)
async def test_prepared_invitation_waits_for_the_right_report_and_silence(reason: str) -> None:
    backend = BackendInterface(config=A2AConfig())
    playback = BoardPlayback(Narration(backend))
    narrator = playback.narrator
    narrator._lectures = lambda agent: agent == "a"
    await playback.publish(1, LECTURE, complete=True)
    await playback.finish_step("开场。")
    await narrator.control("pause")
    report = preparation_message(
        agent="other" if reason == "unsupported agent" else "a",
        text="课件生成失败" if reason == "failed report" else None,
        context_id="ctx1" if reason == "main context" else "ctx2",
    )
    if reason == "historical":
        narrator.sync_prepared_messages([report])
    else:
        await deliver_preparation(playback, report)
    delay = 1.0
    if reason == "failed task":
        await backend._update_task(
            "a",
            {"id": "t2", "contextId": "ctx2", "status": {"state": "failed"}},
        )
    elif reason == "previous lecture":
        await receive_formal_task(playback, "t3", "ctx3", "working")
        await playback.publish(2, LECTURE, task_id="t3", context_id="ctx3")
        await playback.finish_step("开场。")
        await narrator.control("pause")
    elif reason == "before stop":
        await narrator.control("stop")
        await narrator.control("resume")
        await playback.finish_step("第一点。")
        await narrator.control("pause")
    elif reason == "speaking":
        await narrator.process_frame(BotStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    elif reason == "user":
        await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    elif reason == "vad":
        await narrator.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    elif reason == "model":
        await narrator.on_model_frame(narrator, LLMResponsePendingFrame(pending=True))
    elif reason == "tool":
        await narrator.process_frame(
            FunctionCallsStartedFrame([FunctionCallFromLLM("search", "r", {}, LLMContext())]),
            FrameDirection.DOWNSTREAM,
        )
    elif reason == "settling":
        await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    elif reason == "deletion":

        async def accepted(result: dict[str, Any], **kwargs: Any) -> None:
            assert result["status"] == "accepted"

        await narrator.handle_tool(
            FunctionCallParams(
                function_name="lecture_delete_pages",
                tool_call_id="delete",
                arguments={"pages": [2]},
                llm=cast(Any, None),
                pipeline_worker=cast(Any, None),
                context=LLMContext(),
                result_callback=accepted,
            )
        )
        await playback.accept("delete")
        assert playback.sent[-1].arguments["message"] == "删除课件页 ID：1"
        await playback.advance(60)
        assert playback.spoken()[-1] == "删页还在队列里处理，删完我会告诉你。"
    elif reason == "board":
        await playback.request()
        await playback.accept()
        narrator._hold = True
    elif reason == "choice":
        await narrator.control("resume")
        await playback.publish(2, QUIZ, complete=True)
        await playback.finish_step(QUIZ[1]["text"])
        await narrator.control("pause")
    elif reason == "clarification":
        await narrator.process_frame(
            RTVIServerMessageFrame(data={"type": "action_tag", "tag": "<needs_clarification>"}),
            FrameDirection.DOWNSTREAM,
        )
    elif reason == "question":
        end = LLMFullResponseEndFrame()
        end.metadata[MODEL_REPLY_TEXT] = "你说的是哪一页？"
        await narrator.process_frame(end, FrameDirection.DOWNSTREAM)
        delay = 3.0
    elif reason == "pending offer":
        await playback.advance(3)
        assert playback.spoken()[-1] == PREPARED_OFFER
        await deliver_preparation(playback, preparation_message(context_id="ctx3", task_id="t3"))

    before = playback.spoken().count(PREPARED_OFFER)
    await playback.advance(delay)
    assert playback.spoken().count(PREPARED_OFFER) == before
    await backend.close()


@pytest.mark.parametrize("receipt", ["error", "failed", "completed"])
async def test_prepared_fast_handoff_failure_offers_to_redraw(receipt: str) -> None:
    llm = cast(LLMService, IdentityFilter())

    async def expired(params: FunctionCallParams) -> None:
        playback.sent.append(params)
        if receipt == "error":
            await params.result_callback({"status": "error", "reason": "Task expired"})
        else:
            await params.result_callback(
                {
                    "status": "result",
                    "agent": "a",
                    "context_id": "ctx2",
                    "task_id": "t2",
                    "task_state": receipt,
                }
            )

    playback = BoardPlayback(cast(Any, None), llm=llm, delegate=expired)
    narrator = playback.narrator
    await playback.publish(1, LECTURE, complete=True)
    await playback.finish_step("开场。")
    await narrator.control("pause")
    await deliver_preparation(playback, preparation_message())
    await playback.advance(3)
    assert playback.spoken()[-1] == PREPARED_OFFER
    down, _ = await run_test(
        Pipeline([narrator_module.LectureCommands(narrator), llm]),
        frames_to_send=[turn_of("放上来", ahead=False)],
    )
    assert list(down) == []
    assert [call.function_name for call in playback.sent] == ["get_task"]
    assert playback.spoken()[-1] == REDRAW_QUESTION
    assert playback.states[-1] == "paused"
    await deliver_preparation(playback, preparation_message(context_id="ctx3", task_id="t3"))
    await playback.advance()
    assert playback.spoken()[-1] == REDRAW_QUESTION
    assert narrator.plain_command("好") is None


async def test_redraw_question_keeps_delayed_yes_for_the_model() -> None:
    llm = cast(LLMService, IdentityFilter())

    async def get_task(params: FunctionCallParams) -> None:
        playback.sent.append(params)
        await params.result_callback(
            {
                "status": "result",
                "agent": params.arguments["agent"],
                "context_id": params.arguments["context_id"],
                "task_id": params.arguments["task_id"],
                "task_state": "working",
            }
        )

    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend), llm=llm, delegate=get_task)
        narrator = playback.narrator
        await playback.publish(1, LECTURE, complete=True)
        await playback.finish_step("开场。")
        await narrator.control("pause")
        await deliver_preparation(playback, preparation_message())
        await playback.advance(3)
        await run_test(
            Pipeline([narrator_module.LectureCommands(narrator), llm]),
            frames_to_send=[turn_of("好", ahead=False)],
        )
        await backend._update_task(
            "a",
            {"id": "t2", "contextId": "ctx2", "status": {"state": "failed"}},
        )
        await playback.advance()
        assert playback.spoken()[-1] == REDRAW_QUESTION

        await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await deliver_preparation(playback, preparation_message(context_id="ctx3", task_id="t3"))
        await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await playback.advance(2.51)
        assert playback.spoken()[-1] == REDRAW_QUESTION
        assert narrator.plain_command("好") is None
        down, _ = await run_test(
            Pipeline([narrator_module.LectureCommands(narrator), llm]),
            frames_to_send=[turn_of("好", ahead=False)],
        )
        assert len(down) == 1
        assert [call.arguments.get("task_id") for call in playback.sent] == ["t2"]


async def test_prepared_complex_reply_keeps_auto_resume_after_intermediate_tool() -> None:
    async def get_task(params: FunctionCallParams) -> None:
        playback.sent.append(params)
        await playback.publish(
            2,
            EXAMPLE,
            task_id="t2",
            context_id="ctx2",
            complete=True,
            html_id=INTERLUDE_HTML,
        )
        await params.result_callback(
            {
                "status": "result",
                "agent": "a",
                "task_id": "t2",
                "task_state": "completed",
                "context_id": "ctx2",
            }
        )

    playback = BoardPlayback(cast(Any, None), delegate=get_task)
    narrator = playback.narrator
    await playback.publish(1, LECTURE, complete=True)
    await playback.finish_step("开场。")
    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await deliver_preparation(playback, preparation_message())
    await playback.advance(3)
    assert playback.spoken()[-1] == PREPARED_OFFER

    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    start = LLMFullResponseStartFrame()
    await narrator.process_frame(start, FrameDirection.DOWNSTREAM)
    await narrator.process_frame(
        FunctionCallsStartedFrame(
            function_calls=[
                FunctionCallFromLLM(
                    function_name="web_search",
                    tool_call_id="search-1",
                    arguments={"query": "杀猪盘"},
                    context=LLMContext(),
                ),
            ]
        ),
        FrameDirection.DOWNSTREAM,
    )
    await narrator.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(
        FunctionCallResultFrame(
            function_name="web_search",
            tool_call_id="search-1",
            arguments={"query": "杀猪盘"},
            result={"summary": "ok"},
        ),
        FrameDirection.DOWNSTREAM,
    )

    async def noop(*_args: Any, **_kwargs: Any) -> None:
        return None

    await narrator.handle_tool(
        FunctionCallParams(
            function_name=narrator_module.BOARD_TOOL.name,
            tool_call_id="board-1",
            arguments={"request": "放杀猪盘两页", "context_id": "ctx2", "task_id": "t2"},
            llm=cast(Any, None),
            pipeline_worker=cast(Any, None),
            context=LLMContext(),
            result_callback=noop,
        )
    )
    await playback.advance(3)
    await playback.finish_step(EXAMPLE[0]["text"], advance=False)
    await playback.advance()
    assert playback.spoken()[-1] == RETURN_LINE + "第一点。"


async def test_prepared_async_failure_defers_while_speaking_and_notifies_after_page_one() -> None:
    llm = cast(LLMService, IdentityFilter())

    async def get_task(params: FunctionCallParams) -> None:
        playback.sent.append(params)
        await params.result_callback(
            {
                "status": "result",
                "agent": params.arguments["agent"],
                "context_id": params.arguments["context_id"],
                "task_id": params.arguments["task_id"],
                "task_state": "working",
            }
        )

    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend), llm=llm, delegate=get_task)
        narrator = playback.narrator
        await playback.publish(1, LECTURE, complete=True)
        await playback.finish_step("开场。")
        await narrator.control("pause")
        await deliver_preparation(playback, preparation_message())
        await playback.advance(3)
        await run_test(
            Pipeline([narrator_module.LectureCommands(narrator), llm]),
            frames_to_send=[turn_of("好", ahead=False)],
        )
        # Failure while learner is speaking does not interrupt or clear _await_reply.
        await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await backend._update_task(
            "a",
            {"id": "t2", "contextId": "ctx2", "status": {"state": "failed"}},
        )
        await playback.advance()
        assert REDRAW_QUESTION not in playback.spoken()
        assert narrator._await_reply is True
        await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await playback.advance(3)
        assert playback.spoken()[-1] == REDRAW_QUESTION

        # Failure after page 1 already started playing also asks to redraw.
        await narrator.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await narrator.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
        await deliver_preparation(playback, preparation_message(context_id="ctx3", task_id="t3"))
        await playback.advance(3)
        assert playback.spoken()[-1] == PREPARED_OFFER
        await run_test(
            Pipeline([narrator_module.LectureCommands(narrator), llm]),
            frames_to_send=[turn_of("好", ahead=False)],
        )
        await playback.publish(
            2,
            EXAMPLE,
            task_id="t3",
            context_id="ctx3",
            complete=False,
            html_id=INTERLUDE_HTML,
        )
        await playback.finish_step(EXAMPLE[0]["text"])
        await backend._update_task(
            "a",
            {"id": "t3", "contextId": "ctx3", "status": {"state": "failed"}},
        )
        await playback.advance()
        assert playback.states[-1] == "paused"
        assert playback.spoken()[-1] == REDRAW_QUESTION


async def test_historical_prepared_contexts_stay_bounded_and_skip_tick_scan() -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    await playback.publish(1, LECTURE, complete=True)
    await playback.finish_step("开场。")
    await narrator.control("pause")
    narrator.sync_prepared_messages(
        [preparation_message(context_id=f"c{i}", task_id=f"t{i}") for i in range(1024)]
    )
    assert len(narrator._prepared) <= narrator_module.MAX_PREPARED_CONTEXTS
    assert narrator._live_prepared_contexts == set()
    assert narrator._prepared_candidate() is None
    note = narrator.standing_note() or ""
    assert "task_id=t1023" in note and "task_id=t1022" in note and "task_id=t1021" in note


@pytest.mark.parametrize("via", ["shortcut", "tool"])
async def test_second_prepared_interlude_replaces_active_interlude_and_returns_to_main(
    via: str,
) -> None:
    llm = cast(LLMService, IdentityFilter())
    second_html = "interlude-2"
    second_steps = [step("20", 0, "杀猪盘第一步是建立信任。")]

    async def get_task(params: FunctionCallParams) -> None:
        playback.sent.append(params)
        task_id = params.arguments["task_id"]
        context_id = params.arguments["context_id"]
        if task_id == "t2":
            await playback.publish(
                2,
                [*EXAMPLE, step("10", 0, "做空是借来先卖。")],
                task_id="t2",
                context_id="ctx2",
                complete=True,
                html_id=INTERLUDE_HTML,
            )
        else:
            await playback.publish(
                3,
                second_steps,
                task_id=task_id,
                context_id=context_id,
                complete=True,
                html_id=second_html,
            )
        await params.result_callback(
            {
                "status": "result",
                "agent": params.arguments["agent"],
                "context_id": context_id,
                "task_id": task_id,
                "task_state": "completed",
            }
        )

    playback = BoardPlayback(cast(Any, None), llm=llm, delegate=get_task)
    narrator = playback.narrator
    await playback.publish(1, LECTURE, complete=True)
    await playback.finish_step("开场。")
    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await deliver_preparation(
        playback,
        preparation_message(text="【做多/做空 简短补充】Task t2 状态 completed，2 页均已就绪"),
    )
    await playback.advance(3)
    assert playback.spoken()[-1] == "刚才聊的做多和做空我整理好板书了，要不要放黑板上讲一下？"
    down, _ = await run_test(
        Pipeline([narrator_module.LectureCommands(narrator), llm]),
        frames_to_send=[turn_of("哎，可以，可以。", ahead=False)],
    )
    assert list(down) == []
    await playback.finish_step(EXAMPLE[0]["text"])

    # Interrupt inside the first interlude and switch to a second prepared board.
    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await deliver_preparation(
        playback,
        preparation_message(
            context_id="ctx3",
            task_id="t3",
            text="【杀猪盘 简短补充】Task t3 状态 completed，2 页均已就绪",
        ),
    )
    await playback.advance(3)
    assert playback.spoken()[-1] == "刚才聊的杀猪盘我整理好板书了，要不要放黑板上讲一下？"
    if via == "shortcut":
        down, _ = await run_test(
            Pipeline([narrator_module.LectureCommands(narrator), llm]),
            frames_to_send=[turn_of("哎，可以呀。", ahead=False)],
        )
        assert list(down) == []
    else:
        results: list[dict[str, Any]] = []

        async def record(result: dict[str, Any], **_kwargs: Any) -> None:
            results.append(result)

        await narrator.handle_tool(
            FunctionCallParams(
                function_name=narrator_module.BOARD_TOOL.name,
                tool_call_id="board-2",
                arguments={"request": "讲杀猪盘", "context_id": "ctx3", "task_id": "t3"},
                llm=llm,
                pipeline_worker=cast(Any, None),
                context=LLMContext(),
                result_callback=record,
            )
        )
        assert results == [
            {
                "status": "result",
                "agent": "a",
                "context_id": "ctx3",
                "task_id": "t3",
                "task_state": "completed",
            }
        ]
    await playback.advance(2)
    await playback.finish_step(second_steps[0]["text"], advance=False)
    await playback.advance()
    assert playback.spoken()[-1] == RETURN_LINE + "第一点。"


async def test_failed_replacement_interlude_restores_main_lecture_page() -> None:
    llm = cast(LLMService, IdentityFilter())

    async def get_task(params: FunctionCallParams) -> None:
        playback.sent.append(params)
        if params.arguments["task_id"] == "t2":
            await playback.publish(
                2,
                [*EXAMPLE, step("10", 0, "做空是借来先卖。")],
                task_id="t2",
                context_id="ctx2",
                complete=True,
                html_id=INTERLUDE_HTML,
            )
            await params.result_callback(
                {
                    "status": "result",
                    "agent": "a",
                    "context_id": "ctx2",
                    "task_id": "t2",
                    "task_state": "completed",
                }
            )
        else:
            await params.result_callback({"status": "error", "reason": "Task expired"})

    playback = BoardPlayback(cast(Any, None), llm=llm, delegate=get_task)
    narrator = playback.narrator
    await playback.publish(1, LECTURE, complete=True)
    await playback.finish_step("开场。")
    await narrator.control("pause")
    await deliver_preparation(playback, preparation_message())
    await playback.advance(3)
    await run_test(
        Pipeline([narrator_module.LectureCommands(narrator), llm]),
        frames_to_send=[turn_of("好", ahead=False)],
    )
    await playback.finish_step(EXAMPLE[0]["text"])
    await narrator.control("pause")
    await deliver_preparation(
        playback,
        preparation_message(
            context_id="ctx3",
            task_id="t3",
            text="【杀猪盘 简短补充】Task t3 状态 completed，2 页均已就绪",
        ),
    )
    await playback.advance(3)
    await run_test(
        Pipeline([narrator_module.LectureCommands(narrator), llm]),
        frames_to_send=[turn_of("哎，可以呀。", ahead=False)],
    )
    assert playback.cue_sheets[-1] in [(HTML_ID, "0"), (HTML_ID, "1")]
    assert playback.states[-1] == "paused"
    assert playback.spoken()[-1] == REDRAW_QUESTION


async def test_switch_between_decks_mid_interlude_and_back_to_unfinished_or_done_deck() -> None:
    llm = cast(LLMService, IdentityFilter())
    interlude_steps = [
        step("9", 0, "先看做多例子。", pageTitle="做多与做空"),
        step("10", 0, "再看做空例子。", pageTitle="做空：借来先卖"),
    ]

    async def get_task(params: FunctionCallParams) -> None:
        playback.sent.append(params)
        await playback.publish(
            2,
            interlude_steps,
            task_id="t2",
            context_id="ctx2",
            complete=True,
            html_id=INTERLUDE_HTML,
        )
        await params.result_callback(
            {
                "status": "result",
                "agent": "a",
                "context_id": "ctx2",
                "task_id": "t2",
                "task_state": "completed",
            }
        )

    playback = BoardPlayback(cast(Any, None), llm=llm, delegate=get_task)
    narrator = playback.narrator
    await playback.publish(1, LECTURE, complete=True)
    await playback.finish_step("开场。")
    # Only one deck: switch command must not hijack and control("switch") is ignored.
    assert narrator.plain_command("回到原来的课继续讲") is None
    assert (await narrator.control("switch"))["status"] == "ignored"
    assert "多份课件" not in (narrator.where() or "")

    # Enter deck 02 (interlude) and finish only its first page.
    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await deliver_preparation(
        playback,
        preparation_message(text="【做多/做空 简短补充】Task t2 状态 completed，2 页均已就绪"),
    )
    await playback.advance(3)
    await run_test(
        Pipeline([narrator_module.LectureCommands(narrator), llm]),
        frames_to_send=[turn_of("哎，可以呀。", ahead=False)],
    )
    await playback.finish_step("先看做多例子。")
    where_during = narrator.where() or ""
    assert (
        "01《" in where_during and "02《做多与做空》" in where_during and "switch" in where_during
    )

    # Mid-way through 02, learner says "回到原来的课继续讲" -> shortcut returns to 01!
    down, _ = await run_test(
        Pipeline([narrator_module.LectureCommands(narrator), llm]),
        frames_to_send=[turn_of("这个听懂了，回到原来的课继续讲", ahead=False)],
    )
    assert list(down) == []
    await playback.advance(1.0)
    await playback.finish_step("第一点。", advance=False)
    assert playback.spoken()[-1] == RETURN_LINE + "第一点。"

    # Switch back to 02 by voice shortcut -> resumes 02 at its remaining step.
    down, _ = await run_test(
        Pipeline([narrator_module.LectureCommands(narrator), llm]),
        frames_to_send=[turn_of("切回第二个课件继续讲", ahead=False)],
    )
    assert list(down) == []
    await playback.advance(1.0)
    await playback.finish_step("再看做空例子。", advance=False)
    assert playback.spoken()[-1].endswith("再看做空例子。")
    assert "做多与做空" in playback.spoken()[-1]

    # Switch back to 01 via model tool by title, then switch back to now-completed 02 -> replays!
    res = await narrator.control("switch", deck_name="1", aloud=True)
    assert res["status"] == "ok"
    await playback.advance(1.0)
    await playback.finish_step("第二点。", advance=False)

    res = await narrator.control("switch", deck_name="做多与做空", aloud=True)
    assert res["status"] == "ok"
    await playback.advance(1.0)
    await playback.finish_step("先看做多例子。", advance=False)
    assert "从头再讲一遍" in playback.spoken()[-1]

    # Browser "讲这页" (page_id) on inactive deck 01 also switches cleanly.
    res = await narrator.control("goto", page_id=(HTML_ID, "0"))
    assert res["status"] == "ok"
    await playback.advance(1.0)
    await playback.finish_step("开场。", advance=False)


async def test_same_request_narration_rewrite_does_not_repeat_spoken_or_in_flight_steps() -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    v1 = [
        step("3", 0, "这一页我们把利滚利写成一个正式的公式。", requestId="req-1"),
        step("3", 1, "终值等于本金乘上一加收益率。", requestId="req-1"),
        step("3", 2, "大写的P代表本金。", requestId="req-1"),
    ]
    await playback.publish(1, v1, complete=False)
    await playback.finish_step("这一页我们把利滚利写成一个正式的公式。")
    # Step 1 is now in flight; backend retries same page with slightly reworded step 0 & step 1.
    await playback.advance()
    assert playback.spoken()[-1] == "终值等于本金乘上一加收益率。"
    v2 = [
        step("3", 0, "这一页我们把利滚利写得更正式一点。", requestId="req-1"),
        step("3", 1, "终值等于本金，乘上一加收益率。", requestId="req-1"),
        step("3", 2, "大写的P代表本金。", requestId="req-1"),
    ]
    await playback.publish(2, v2, complete=False)
    # Finish in-flight step 1; next spoken step must jump straight to step 2 (no repeat of 0 or 1).
    await playback.finish_step("终值等于本金乘上一加收益率。", advance=False)
    v3 = [
        step("3", 0, "这一页我们把利滚利写成正式的公式。", requestId="req-1"),
        step("3", 1, "终值等于本金，乘上一加收益率，再乘期数次。", requestId="req-1"),
        step("3", 2, "大写的P代表本金。", requestId="req-1"),
    ]
    await playback.publish(3, v3, complete=True)
    await playback.finish_step("大写的P代表本金。")
    assert playback.spoken() == [
        "这一页我们把利滚利写成一个正式的公式。",
        "终值等于本金乘上一加收益率。",
        "大写的P代表本金。",
    ]

    # A brand-new follow-up request on the same page (new requestId / turn) still speaks normally.
    v4 = [
        step("3", 0, "这是新一次改写后的开场。", requestId="req-2", turn=1),
    ]
    await playback.publish(4, v4, complete=True)
    await playback.finish_step("这是新一次改写后的开场。")

    # Explicit repeat still replays step 0 cleanly.
    res = await narrator.control("repeat", aloud=False)
    assert res["status"] == "ok"
    await playback.advance(1.0)
    await playback.finish_step("这是新一次改写后的开场。", advance=False)


async def test_a_question_that_starts_like_a_command_still_goes_to_the_model():
    backend = LectureBackend(LECTURE)
    models = FakeModels(replies=[DELEGATE, "因为直角才成立。"], before_tool_reply=LEAD)

    await lecture_session(
        backend,
        models,
        [*utterance(), *silence(INTO_PAGE_TWO), *utterance(), *silence(16.0)],
        finals=[ASK, "等一下，下一页讲什么"],
    )

    assert len(models.chat_requests) == 2
    said = taught(models)
    assert "因为直角才成立。" in said and PAUSE_LINE not in said
    assert not any(text.startswith(LEADS["next"]) for text in said)


async def test_an_announced_handover_without_the_call_is_followed_up_whatever_its_words():
    backend = BoardBackend(LECTURE, EXAMPLE, extra_s=1.0)
    # No phrase a list would hold, but the model's own tag says it is handing work over.
    models = FakeModels(
        replies=[DELEGATE, "<send_requirement>稍等，我给你整理出来。", BOARD],
        before_tool_reply=LEAD,
    )

    await lecture_session(
        backend,
        models,
        [*utterance(), *silence(INTO_PAGE_TWO), *utterance(), *silence(20.0)],
        finals=[ASK, "能不能加一道例题"],
    )

    assert len(models.chat_requests) == 3
    assert backend.context_ids == ["ctx1"]
    assert "来看一道例题。" in taught(models)


async def test_a_lecture_announced_without_the_call_is_asked_for_again():
    backend = LectureBackend(LECTURE)
    # The model says the lecture begins and hands nothing over; asked again, it makes the call.
    models = FakeModels(replies=["好，这就开讲。后台已经收到你的要求。", DELEGATE])

    await lecture_session(backend, models, [*utterance(), *silence(14.0)])

    assert len(models.chat_requests) == 2
    assert "开场。" in taught(models)


async def test_a_question_before_the_lecture_is_not_taken_for_its_start():
    backend = LectureBackend(LECTURE)
    models = FakeModels(replies=["开讲之前先问一句：你上几年级？", "不该有这一轮。"])

    await lecture_session(backend, models, [*utterance(), *silence(8.0)])

    assert len(models.chat_requests) == 1


async def test_a_pause_after_the_lead_in_is_filled_once_while_the_first_page_is_made():
    # The model has said it will start, and the first page takes a few seconds more.
    backend = LectureBackend(LECTURE, done_s=10.0, ready_s=9.0)
    models = FakeModels(replies=[DELEGATE], before_tool_reply=LEAD)

    await lecture_session(backend, models, [*utterance(), *silence(18.0)])

    assert taught(models) == [LEAD, BOARD_LINE, "开场。", "第一点。", "第二点。"]


async def test_a_recent_announcement_covers_a_short_wait_for_the_first_page() -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    context = LLMContext()
    await narrator.process_frame(
        FunctionCallsStartedFrame(
            function_calls=[
                FunctionCallFromLLM(
                    function_name="send_message",
                    tool_call_id="new-lecture",
                    arguments={},
                    context=context,
                )
            ]
        ),
        FrameDirection.DOWNSTREAM,
    )
    await narrator.process_frame(
        FunctionCallResultFrame(
            function_name="send_message",
            tool_call_id="new-lecture",
            arguments={},
            result={"status": "accepted"},
        ),
        FrameDirection.DOWNSTREAM,
    )
    await narrator.process_frame(BotStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    playback.now += 1
    await narrator.process_frame(BotStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)

    await playback.advance(2)
    assert playback.spoken() == []
    await playback.publish(1, LECTURE, complete=True)
    await playback.finish_step("开场。")
    assert playback.spoken() == ["开场。"]


async def test_a_first_page_that_is_ready_follows_the_lead_in_at_once():
    backend = LectureBackend(LECTURE)
    models = FakeModels(replies=[DELEGATE], before_tool_reply=LEAD)

    await lecture_session(backend, models, [*utterance(), *silence(14.0)])

    assert BOARD_LINE not in models.speech_inputs


async def test_the_voice_drops_the_moment_the_learner_starts_and_is_back_once_it_is_settled():
    backend = LectureBackend(LECTURE)
    models = FakeModels(replies=[DELEGATE, "因为直角才成立。"], before_tool_reply=LEAD)

    transport = await lecture_session(
        backend,
        models,
        # The second utterance arrives while the first step of page 2 is being said.
        [*utterance(), *silence(INTO_PAGE_TWO), *utterance(), *silence(16.0)],
        finals=[ASK, "为什么一定要直角"],
    )

    ducks = [message["on"] for message in server_messages(transport, "lecture_duck")]
    # Down when the learner is heard, up again when the interruption has cleared the voice.
    assert ducks[:2] == [True, False]
    order = [
        message["data"]["type"]
        for message in transport.output_transport.messages
        if message.get("type") == "server-message"
        and message["data"].get("type") in {"lecture_duck", "lecture_state"}
    ]
    assert order.index("lecture_duck") < len(order) - 1


async def test_a_learner_heard_while_nothing_is_being_said_changes_no_volume():
    backend = LectureBackend(LECTURE, done_s=30.0, ready_s=25.0)
    models = FakeModels(replies=[DELEGATE])

    transport = await lecture_session(backend, models, [*utterance(), *silence(1.0)])

    assert server_messages(transport, "lecture_duck") == []


async def test_the_first_step_follows_the_models_lead_in_after_a_breath():
    # The first page is there before the model has finished saying that it will start.
    backend = LectureBackend(LECTURE, ready_s=0.1)
    models = FakeModels(replies=[DELEGATE], before_tool_reply=LEAD)

    await lecture_session(backend, models, [*utterance(), *silence(14.0)])

    asked = dict(zip(models.speech_inputs, models.speech_times, strict=True))
    # A sentence is two seconds of audio. Handing over is not a turn whose quiet is waited
    # out: the opening is asked for a breath after the lead-in has been said.
    assert 2.0 <= asked["开场。"] - asked[LEAD] < 3.6
    assert taught(models) == [LEAD, "开场。", "第一点。", "第二点。"]


async def test_a_step_cut_in_its_last_moment_is_said_again():
    """The end of a step reaches this processor before the learner has heard it: the audio is
    sent a little ahead and the page buffers it. An interruption right then cut the step."""
    now = [100.0]
    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, None),
        user_aggregator=cast(Any, Notes()),
        emit=cast(Any, lambda event: asyncio.sleep(0)),
        clock=lambda: now[0],
    )
    data = {
        "htmlId": HTML_ID,
        "steps": [step("0", 0, "第一句。"), step("0", 1, "第二句。")],
        "complete": True,
    }
    await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 1, data=data))

    async def said_to_the_end(text: str) -> None:
        track, picked = cast(Any, narrator._pick())
        assert picked["text"] == text
        narrator._speech = narrator_module._Speech(track, picked, picked["id"], now[0], cued=True)
        await narrator._finished(narrator._speech)

    def up_next() -> str | None:
        picked = narrator._pick()
        return None if picked is None else picked[1]["text"]

    await said_to_the_end("第一句。")
    now[0] += 0.4
    await narrator._cut()
    # Its last words were still on their way to the learner: it is the step to go back to.
    assert up_next() == "第一句。" and narrator._interjected

    await said_to_the_end("第一句。")
    now[0] += 3.0
    await narrator._cut()
    # Heard to the end long before the learner spoke: the lecture goes on from the next one.
    assert up_next() == "第二句。"


async def test_pages_are_counted_and_turned_in_the_order_the_board_shows_them():
    """A page asked for on page 2 stands after it on the board though it was written last."""
    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, None),
        user_aggregator=cast(Any, Notes()),
        emit=cast(Any, lambda event: asyncio.sleep(0)),
    )
    board = ["0", "1", "9", "2"]
    data = {
        "htmlId": HTML_ID,
        "steps": [
            step("0", 0, "第一页。"),
            step("1", 0, "第二页。"),
            step("2", 0, "第三页。"),
            step("9", 0, "补的一页。", turn=1),
        ],
        "complete": True,
        "pages": [{"pageId": page, "title": f"页{page}", "shows": ""} for page in board],
    }
    await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 1, data=data))
    track = next(iter(narrator._tracks.values()))

    def left_to_say() -> list[str]:
        return [s["text"] for s in track.steps if s["id"] not in track.spoken]

    def up_next() -> str:
        return cast(Any, narrator._pick())[1]["text"]

    assert [page for _, page, _ in narrator._pages()] == board
    # Just arrived, the added page is said first: the learner asked for it.
    assert up_next() == "补的一页。"
    # The third page of the board is the one that was added.
    await narrator.control("goto", page_name="3")
    assert left_to_say() == ["第三页。", "补的一页。"] and up_next() == "补的一页。"

    # From the lecture's own third page, the page before it on the board is the added one.
    await narrator.control("goto", page_name="4")
    assert left_to_say() == ["第三页。"]
    await narrator.control("previous")
    assert left_to_say() == ["第三页。", "补的一页。"] and up_next() == "补的一页。"
    # From an earlier page on, the pages are said as the board shows them.
    await narrator.control("goto", page_name="2")
    assert left_to_say() == ["第二页。", "第三页。", "补的一页。"] and up_next() == "第二页。"
    # The page after it, to be read alone: the lecture waits on the added page and tells
    # nothing until it is asked to go on.
    await narrator.control("show", page_name="下一页")
    assert left_to_say() == ["第三页。", "补的一页。"] and not narrator._clear_to_speak(1e9)
    await narrator.control("resume")
    assert narrator._clear_to_speak(1e9) and up_next() == "补的一页。"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("第一页", "0"),
        ("第三页", "2"),
        ("三页", "2"),
        ("第3页", "2"),
        ("第十二页", "11"),
        ("第二十页", "19"),
        ("第九十九页", "98"),
    ],
)
async def test_spoken_page_numbers_select_the_board_position(name: str, expected: str) -> None:
    events: list[dict[str, Any]] = []

    async def emit(event: dict[str, Any]) -> None:
        events.append(event)

    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, None),
        user_aggregator=cast(Any, Notes()),
        emit=emit,
    )
    data = {
        "htmlId": HTML_ID,
        "steps": [step(str(i), 0, "讲稿。", pageTitle=f"主题 {i}") for i in range(99)],
        "complete": False,
    }
    await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 1, data=data))
    assert (await narrator.control("show", page_name=name))["status"] == "ok"
    assert [event["pageId"] for event in events if event["type"] == "lecture_cue"] == [expected]


@pytest.mark.parametrize("name", ["最后一页", "最后那一页", "最末页", "末页", "结尾"])
async def test_the_last_page_can_only_be_selected_once_the_deck_is_complete(name: str) -> None:
    events: list[dict[str, Any]] = []

    async def emit(event: dict[str, Any]) -> None:
        events.append(event)

    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, None),
        user_aggregator=cast(Any, Notes()),
        emit=emit,
    )
    data = {
        "htmlId": HTML_ID,
        "complete": False,
        "steps": [
            step("0", 0, "开场。", pageTitle="简介"),
            step("1", 0, "定义。", pageTitle="最后一个定义"),
        ],
    }
    await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 1, data=data))
    result = await narrator.control("show", page_name=name, aloud=True)
    assert result["status"] == "error" and "仍在生成" in result["reason"]
    assert not [event for event in events if event["type"] == "lecture_cue"]
    assert (await narrator.control("show", page_name="最后一个定义"))["status"] == "ok"

    data = {**data, "complete": True, "steps": [*data["steps"], step("2", 0, "回顾。")]}
    await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 2, data=data))
    assert (await narrator.control("show", page_name=name))["status"] == "ok"
    assert [event["pageId"] for event in events if event["type"] == "lecture_cue"] == ["1", "2"]


async def test_a_follow_up_tells_the_model_only_the_pages_it_added_or_changed():
    notes = Notes()
    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, None),
        user_aggregator=cast(Any, notes),
        emit=cast(Any, lambda event: asyncio.sleep(0)),
    )

    async def published(pages: dict[str, str]) -> str:
        data = {
            "htmlId": HTML_ID,
            "steps": [step(page, 0, f"讲{page}。") for page in pages],
            "complete": True,
            "pages": [
                {"pageId": page, "title": f"第{int(page) + 1}页", "shows": "", "source": source}
                for page, source in pages.items()
            ],
        }
        await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 1, data=data))
        return cast(str, notes.frames[-1].messages[0]["content"])

    first = await published({"0": "甲", "1": "乙"})
    assert "1.《第1页》：甲" in first and "2.《第2页》：乙" in first

    changed = await published({"0": "甲", "1": "乙改", "2": "丙"})
    assert "现在一共 3 页" in changed and "1.《第1页》，2.《第2页》，3.《第3页》" in changed
    assert "2.《第2页》：乙改" in changed and "3.《第3页》：丙" in changed
    assert "：甲" not in changed


async def test_no_new_step_is_begun_while_the_learner_is_being_heard():
    """Between the learner's first sound and the verdict on it, the lecture does not start
    another sentence: it would be talking into what they are saying."""
    now = [100.0]
    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, None),
        user_aggregator=cast(Any, Notes()),
        emit=cast(Any, lambda event: asyncio.sleep(0)),
        clock=lambda: now[0],
    )
    assert narrator._clear_to_speak(now[0])

    narrator._hear(True, now[0])
    assert not narrator._clear_to_speak(now[0]) and not narrator._undisturbed()

    narrator._hear(False, now[0])
    now[0] += 1.0
    # They have stopped, and whether that was a turn is still being worked out.
    assert not narrator._clear_to_speak(now[0])
    now[0] += 2.5
    # Nothing came of it (a cough, an "嗯"): the lecture goes on.
    assert narrator._clear_to_speak(now[0]) and narrator._undisturbed()


async def test_the_learner_asks_for_a_page_by_name_and_the_lecture_goes_straight_to_it():
    lecture = [
        step("0", 0, "开场。"),
        step("1", 0, "第二页。"),
        step("2", 0, "第三页。"),
        step("3", 0, "最后回顾一下。", pageTitle="小结：三句话"),
    ]
    backend = LectureBackend(lecture)
    models = FakeModels(
        replies=[DELEGATE, ("lecture_control", {"action": "goto", "page": "总结"})],
        before_tool_reply=LEAD,
    )

    transport = await lecture_session(
        backend,
        models,
        # Asked for while the opening is being said.
        [*utterance(), *silence(5.0), *utterance(), *silence(9.0)],
        finals=[ASK, "直接讲总结吧"],
    )

    said = taught(models)
    # The pages in between are passed over, and the closing page opens with a confirmation.
    assert said[-1] == GOTO_LEAD.format(title="小结：三句话") + "最后回顾一下。"
    assert "第三页。" not in said
    # The page is told that this step was asked for, and that the ones before it were not:
    # a learner who had turned to another page is taken along only by the first kind.
    asked = [cue["asked"] for cue in server_messages(transport, "lecture_cue")]
    assert asked[-1] is True and not any(asked[:-1])


async def test_a_page_asked_for_to_read_alone_is_turned_to_and_not_told_until_asked():
    lecture = [step("0", 0, "开场。"), step("1", 0, "第二页。"), step("2", 0, "第三页。")]
    backend = LectureBackend(lecture)
    models = FakeModels(
        replies=[DELEGATE, ("lecture_control", {"action": "show", "page": "3"})],
        before_tool_reply=LEAD,
    )

    transport = await lecture_session(
        backend,
        models,
        # Asked for while the second page is being said; then left alone, then asked to go on.
        [*utterance(), *silence(5.0), *utterance(), *silence(8.0), *utterance(), *silence(9.0)],
        finals=[ASK, "切到第三页，不要讲，我自己先看一下", "好了，继续讲吧。"],
    )

    said = taught(models)
    shown = said.index(SHOW_LINE.format(title="第3页"))
    resumed = said.index(LEADS["resume"] + "第三页。")
    # The page is confirmed and nothing of it is told while the learner reads; asked to go
    # on, the lecture tells that page, not the one it was cut on.
    assert [text for text in said[shown + 1 : resumed] if text != LEAD] == []
    assert models.speech_times[resumed] - models.speech_times[shown] > 6.0
    assert said[resumed + 1 :] == []
    # The page is turned to without a step, so it shows whole; told, it gets its step.
    cues = [(cue["pageId"], cue["step"]) for cue in server_messages(transport, "lecture_cue")]
    assert cues[-2:] == [("2", None), ("2", 0)]
    states = [message["state"] for message in server_messages(transport, "lecture_state")]
    assert states[-3:] == ["paused", "playing", "ended"]


@pytest.mark.parametrize(
    "said",
    [
        "不要讲了。",
        "你先别讲。",
        "别说了",
        "我说了不要讲了",
        "我都说了，你不要讲了。",
        # Asked to wait, with nothing after it.
        "等一下。",
        "你先等等",
        "稍等一下啊",
        "等我一会儿",
        "嗯……让我想一想",
        "我自己先看一下",
    ],
)
def test_being_told_not_to_speak_is_a_pause(said: str) -> None:
    assert spoken_command(said) == "pause"


@pytest.mark.parametrize(
    "said",
    [
        "好了。",
        "我回来了",
        "嗯，看完了。",
        "好了，继续讲吧。",
        "额呃，我回来了",
        "哦，继续吧",
        "额，好吧，你继续讲。",
        "呃，行吧，接着讲",
        "嗯，那行，你往下讲",
        "可以，你继续吧",
        "行，你继续讲",
        "好的，你接着讲",
    ],
)
def test_a_learner_who_says_they_are_back_asks_for_the_lecture_again(said: str) -> None:
    assert spoken_command(said) == "resume"


@pytest.mark.parametrize(
    "said",
    [
        "不要讲得这么快",
        "你先切换到第五页，不要讲，我自己先看一下。",
        "别讲这一页了，讲下一页",
        # Also how an offer to say something again is turned down: the model knows which.
        "不用讲了",
        "等一下，这个压强为什么会变小？",
        "好了我知道了",
        "好了？",
        "看完了?",
        "哦，继续？",
        "额，下一页？",
        "呃，这就继续吧？",
        "继续讲好吗",
        "继续讲干嘛",
        "额，好吧，你继续讲吗",
        "嗯，那行，你继续讲？",
        "行吧，你继续讲，为什么是这个答案",
        "可以，你继续讲，这里怎么化简",
        "你继续讲，这一步我没懂",
        "我想问一下这个图",
        "让我看看第三页",
    ],
)
def test_words_that_say_more_than_not_to_speak_are_left_to_the_model(said: str) -> None:
    assert spoken_command(said) is None


@pytest.mark.parametrize(
    ("said", "action"),
    [
        ("额，好的", "resume"),
        ("好吧", "resume"),
        ("行吧", "resume"),
        ("哦，呃，可以吧", "resume"),
        ("继续吧", "resume"),
        ("好吧？", None),
        ("行吧，那题为什么这么做", None),
        ("哦，好吧我知道了", None),
    ],
)
async def test_spoken_consent_is_a_command_after_a_resume_invitation(
    said: str, action: str | None
) -> None:
    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, Notes()),
        user_aggregator=cast(Any, Notes()),
        emit=told_nothing,
    )
    data = {"htmlId": HTML_ID, "steps": LECTURE, "complete": True}
    await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 1, data=data))
    await narrator._set_state("paused")
    narrator._hold = True

    if said != "继续吧":
        assert narrator.plain_command(said) is None
    narrator._resume_invited = True
    assert narrator.plain_command(said) == action


@pytest.mark.parametrize(
    "said", ["抱歉，我不讲了，你慢慢看。", "好，我先不说话了。", "好，你慢慢想。", "想清楚再叫我。"]
)
def test_a_reply_that_says_it_stops_telling_is_recognised(said: str) -> None:
    assert LEAVING_OFF.search(said)


@pytest.mark.parametrize(
    "said",
    [
        "这些细节我不再讲，直接看公式。",
        "这个我们后面再讲。",
        "我先讲结论。",
        "我们慢慢看这个公式。",
    ],
)
def test_a_reply_that_only_leaves_something_out_is_not_taken_for_stopping(said: str) -> None:
    assert not LEAVING_OFF.search(said)


THREE_SENTENCES = "先约定流体长什么样。三个词定下来，后面的推导才站得住。流线是一条条曲线。"


async def cut_in_its_second_sentence() -> tuple[LectureNarrator, list[str]]:
    """A narrator whose only step, of three sentences, was cut five seconds after its first
    word sounded, and the texts it has handed to the voice."""
    now = [100.0]
    voice = Notes()
    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, voice),
        user_aggregator=cast(Any, Notes()),
        emit=told_nothing,
        clock=lambda: now[0],
    )
    data = {
        "htmlId": HTML_ID,
        "steps": [step("0", 0, THREE_SENTENCES)],
        "complete": True,
        "pages": [{"pageId": "0", "title": "页0", "shows": ""}],
    }
    await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 1, data=data))
    await narrator._advance()
    cast(Any, narrator._speech).began = now[0]
    # The ten characters of the first sentence take 2.8 s at the slowest, and a second is
    # allowed for the way to the learner; the second sentence would need five seconds more.
    now[0] += 5.0
    await narrator._cut()
    now[0] += 10.0
    said = [frame.text for frame in voice.frames if isinstance(frame, TTSSpeakFrame)]
    return narrator, said


async def test_a_step_that_was_cut_goes_on_after_the_sentences_that_were_heard():
    narrator, said = await cut_in_its_second_sentence()

    await narrator._advance()

    assert said == [THREE_SENTENCES]
    voice = cast(Any, narrator._tts)
    again = [frame.text for frame in voice.frames if isinstance(frame, TTSSpeakFrame)][1:]
    assert again == ["三个词定下来，后面的推导才站得住。流线是一条条曲线。"]


async def test_a_page_asked_for_again_after_a_cut_is_told_from_its_first_word():
    narrator, _ = await cut_in_its_second_sentence()

    await narrator.control("repeat")
    narrator._not_before = 0.0
    await narrator._advance()

    voice = cast(Any, narrator._tts)
    assert [f.text for f in voice.frames if isinstance(f, TTSSpeakFrame)][1:] == [THREE_SENTENCES]


SHORT_THEN_LONG = "看这里。接下来这一句要说很久才能说完。"


async def cut_after_the_step_handed_over_ahead(sounded_after: float | None) -> list[str]:
    """A page of two steps whose second was handed to the voice while the first was being said;
    the first ends, the second sounds ``sounded_after`` seconds later (or not at all), and the
    learner cuts in three seconds after the first ended. What is handed to the voice next."""
    now = [100.0]
    voice = Notes()
    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, voice),
        user_aggregator=cast(Any, Notes()),
        emit=told_nothing,
        clock=lambda: now[0],
    )
    data = {
        "htmlId": HTML_ID,
        "steps": [step("0", 0, "开场。"), step("0", 1, SHORT_THEN_LONG)],
        "complete": True,
        "pages": [{"pageId": "0", "title": "页0", "shows": ""}],
    }
    await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 1, data=data))
    await narrator._advance()
    await narrator._advance()
    ahead = cast(Any, narrator._ahead)
    assert ahead is not None and ahead.step["text"] == SHORT_THEN_LONG
    await narrator._finished(cast(Any, narrator._speech))
    if sounded_after is not None:
        now[0] += sounded_after
        audio = TTSAudioRawFrame(audio=b"\0\0" * 160, sample_rate=16000, num_channels=1)
        await narrator.process_frame(audio, FrameDirection.DOWNSTREAM)
        now[0] += 3.0 - sounded_after
    else:
        now[0] += 3.0
    await narrator._cut()
    now[0] += 10.0
    told = len(voice.frames)
    await narrator._advance()
    return [frame.text for frame in voice.frames[told:] if isinstance(frame, TTSSpeakFrame)]


async def test_a_step_handed_over_ahead_and_cut_before_it_sounded_is_said_from_its_start():
    # Three seconds after the first step ended would have heard the four characters of the
    # first sentence, had the second step's audio begun then. Its synthesis had not.
    said = await cut_after_the_step_handed_over_ahead(None)

    assert len(said) == 1 and said[0].endswith(SHORT_THEN_LONG)


async def test_a_step_handed_over_ahead_goes_on_after_the_sentence_heard_since_it_sounded():
    said = await cut_after_the_step_handed_over_ahead(0.2)

    assert len(said) == 1 and said[0].endswith("接下来这一句要说很久才能说完。")
    assert "看这里。" not in said[0]


async def test_the_next_page_to_read_alone_is_counted_from_the_page_the_learner_turned_to():
    told: list[dict[str, Any]] = []

    async def tell(message: dict[str, Any]) -> None:
        told.append(message)

    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, None),
        user_aggregator=cast(Any, Notes()),
        emit=tell,
    )
    data = {
        "htmlId": HTML_ID,
        "steps": [step(str(page), 0, f"第{page}页。") for page in range(4)],
        "complete": True,
        "pages": [{"pageId": str(page), "title": f"页{page}", "shows": ""} for page in range(4)],
    }
    await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 1, data=data))
    # The browser sends the selected page's actual title and IDs.
    await narrator.process_frame(turned_to_page("页2", "2"), FrameDirection.DOWNSTREAM)

    await narrator.control("show", page_name="下一页", aloud=True)

    cue = next(message for message in reversed(told) if message["type"] == "lecture_cue")
    assert (cue["pageId"], cue["step"]) == ("3", None)
    assert told[-1] == {"type": "lecture_state", "state": "paused"}


async def test_a_reply_that_says_it_stops_telling_without_the_call_pauses_the_lecture():
    backend = LectureBackend(LECTURE)
    models = FakeModels(replies=[DELEGATE, "抱歉，我不讲了，你慢慢看。"], before_tool_reply=LEAD)

    transport = await lecture_session(
        backend,
        models,
        [*utterance(), *silence(INTO_PAGE_TWO), *utterance(), *silence(12.0)],
        finals=[ASK, "你怎么又自己讲起来了"],
    )

    said = taught(models)
    # What the model said is what happens: nothing more is told after its words.
    assert said[said.index("抱歉，我不讲了，你慢慢看。") + 1 :] == []
    states = [message["state"] for message in server_messages(transport, "lecture_state")]
    assert states[-1] == "paused"


async def test_a_conversation_taken_up_again_finds_its_lecture_and_waits_to_be_asked(tmp_path):
    lecture = [step("0", 0, "开场。"), step("1", 0, "第二页。"), step("2", 0, "第三页。")]
    backend = LectureBackend(lecture)
    models = FakeModels(replies=[("lecture_control", {"action": "goto", "page": "3"})])
    store = ConversationStore(tmp_path)
    conversation = new_conversation()
    # The learner had heard the opening when the session ended.
    conversation.application_state = {"live-lecture": {"interax t1": [lecture[0]["id"]]}}
    recorder = ConversationRecorder(store, conversation)
    asr = FakeASR(finals=["翻到第三页"], interims={})
    transport = FakeTransport()
    async with fake_upstreams(asr, models, backend) as config, aiohttp.ClientSession() as http:
        config = VoiceConfig.model_validate(config.model_dump())
        await run_test(
            create_pipeline(
                config,
                transport,
                http,
                "client:1",
                conversation_language="zh",
                recorder=recorder,
                application=lecture_application(config.lecture),
            ),
            frames_to_send=[
                RTVIConfigureObserverFrame(function_call_report_level=FUNCTION_CALL_REPORT_LEVEL),
                SleepFrame(sleep=CONNECT_WAIT),
                # Long enough for a lecture that went on by itself to be heard.
                *silence(4.0),
                *utterance(),
                *silence(8.0),
            ],
            pipeline_params=PIPELINE_PARAMS,
            enable_rtvi=True,
        )

    said = taught(models)
    # Nothing is said until the learner asks, and then the page asked for by its number.
    assert said[0] == GOTO_LEAD.format(title="第3页") + "第三页。"
    assert "第二页。" not in said
    assert server_messages(transport, "lecture_state")[0]["state"] == "paused"
    # What has been said since is kept for the next time the conversation is taken up.
    restored = store.load(conversation.id)
    assert restored is not None
    lecture_state = restored.application_state["live-lecture"]
    assert isinstance(lecture_state, dict)
    assert lecture[2]["id"] in lecture_state["interax t1"]


async def test_a_page_whose_line_was_cut_rejoins_and_the_lecture_goes_on(tmp_path):
    lecture = [step("0", 0, "开场。"), step("1", 0, "第二页。"), step("2", 0, "第三页。")]
    backend = LectureBackend(lecture)
    models = FakeModels(replies=[])
    conversation = new_conversation()
    conversation.application_state = {"live-lecture": {"interax t1": [lecture[0]["id"]]}}
    recorder = ConversationRecorder(ConversationStore(tmp_path), conversation)
    transport = FakeTransport()
    async with fake_upstreams(FakeASR(finals=[], interims={}), models, backend) as config:
        config = VoiceConfig.model_validate(config.model_dump())
        config = config.model_copy(
            update={"lecture": config.lecture.model_copy(update={"rejoin": "playing"})}
        )
        async with aiohttp.ClientSession() as http:
            await run_test(
                create_pipeline(
                    config,
                    transport,
                    http,
                    "client:1",
                    conversation_language="zh",
                    recorder=recorder,
                    application=lecture_application(config.lecture),
                ),
                frames_to_send=[
                    RTVIConfigureObserverFrame(
                        function_call_report_level=FUNCTION_CALL_REPORT_LEVEL
                    ),
                    SleepFrame(sleep=CONNECT_WAIT),
                    *silence(8.0),
                ],
                pipeline_params=PIPELINE_PARAMS,
                enable_rtvi=True,
            )

    # Nobody asked: the lecture goes on with what had not been said, and not from its opening.
    assert taught(models) == ["第二页。", "第三页。"]
    assert "paused" not in [m["state"] for m in server_messages(transport, "lecture_state")]


async def test_positional_last_page_and_ordinal_beat_identical_slide_titles():
    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, None),
        user_aggregator=cast(Any, Notes()),
        emit=cast(Any, lambda event: asyncio.sleep(0)),
    )
    data = {
        "htmlId": HTML_ID,
        "steps": [
            step("0", 0, "第一页。", pageTitle="最后一页"),
            step("1", 0, "第二页。", pageTitle="中间内容"),
            step("2", 0, "第三页。", pageTitle="第二页"),
        ],
        "complete": False,
        "pages": [
            {"pageId": "0", "title": "最后一页", "shows": ""},
            {"pageId": "1", "title": "中间内容", "shows": ""},
            {"pageId": "2", "title": "第二页", "shows": ""},
        ],
    }
    await narrator._on_narration(NarrationUpdated("a", "t1", "narration", 1, data=data))

    # Positional "最后一页" triggers the streaming readiness check instead of jumping to page 0.
    result = await narrator.control("show", page_name="最后一页")
    assert result["status"] == "error"
    assert "最后一页还没就绪" in result["reason"]

    # Positional "第二页" resolves to index 1 (pageId "1"), not page 2 titled "第二页".
    target, is_last = narrator._page_named("第二页")
    assert is_last is False
    assert target is not None and target[1] == "1"


async def test_interlude_buffered_deletion_is_consumed_when_timeout_returns_request_id():
    from interax_live_lecture.narrator import _Interlude
    from pipecat.services.llm_service import FunctionCallParams

    emitted: list[dict[str, Any]] = []

    async def emit(event: dict[str, Any]) -> None:
        emitted.append(event)

    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, None),
        user_aggregator=cast(Any, Notes()),
        emit=emit,
    )
    # Main lecture track + active interlude track.
    main_data = {
        "htmlId": "main-html",
        "steps": [step("0", 0, "主课第一页。")],
        "complete": True,
        "pages": [{"pageId": "0", "title": "主课", "shows": ""}],
    }
    await narrator._on_narration(
        NarrationUpdated("a", "t-main", "narration", 1, context_id="c-main", data=main_data)
    )
    interlude_data = {
        "htmlId": "inter-html",
        "steps": [
            step("0", 0, "插播第一页。"),
            step("1", 0, "插播第二页。"),
        ],
        "complete": True,
        "pages": [
            {"pageId": "0", "title": "插播一", "shows": ""},
            {"pageId": "1", "title": "插播二", "shows": ""},
        ],
    }
    main_track = narrator._tracks[("a", "t-main")]
    narrator._interlude = _Interlude(
        call_id="call-inter-1",
        context_id="c-inter",
        task_id="t-inter",
        resume_track=main_track,
        resume_page="0",
        agent="a",
        was_held=True,
        question=None,
        control_sequence=0,
        accepted=True,
        received=True,
        started=True,
    )
    await narrator._on_narration(
        NarrationUpdated("a", "t-inter", "narration", 1, context_id="c-inter", data=interlude_data)
    )

    # Deletion event arrives while the delete tool call is still in-flight (buffering in
    # interlude.pending), then the tool settles with a timeout + request_id.
    async def delegate_incremental(params: FunctionCallParams) -> None:
        buffered_delete = NarrationUpdated(
            "a",
            "t-del",
            "narration",
            1,
            context_id="c-inter",
            data={
                "htmlId": "inter-html",
                "steps": [],
                "deletedPageIds": ["1"],
                "complete": True,
                "pages": [{"pageId": "0", "title": "插播一", "shows": ""}],
            },
        )
        await narrator._on_narration(buffered_delete)
        assert ("a", "t-del") in narrator._interlude.pending  # type: ignore[union-attr]
        await params.result_callback(
            {"status": "error", "reason": "timeout", "request_id": "req-123"}
        )

    narrator._delegate = delegate_incremental
    narrator._delegate_incremental = delegate_incremental
    settled_results: list[dict[str, Any]] = []

    async def capture_result(result: Any, *, properties: Any = None) -> None:
        settled_results.append(result)

    params = FunctionCallParams(
        function_name="lecture_delete_pages",
        tool_call_id="call-del-1",
        arguments={"pages": [2]},
        llm=cast(Any, None),
        context=cast(Any, None),
        result_callback=capture_result,
        pipeline_worker=cast(Any, None),
    )
    await narrator._delete_pages(params)

    # Buffered deletion was consumed immediately: page "1" is gone and deletion is settled.
    assert narrator._deletion is None
    assert "1" not in narrator._tracks[("a", "t-inter")].titles
    assert all(s["pageId"] != "1" for s in narrator._tracks[("a", "t-inter")].steps)
    assert narrator._line == "已删除 1 页。"


async def test_empty_completed_task_does_not_speak_board_line() -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        narration = Narration(backend)
        await narration.start()
        try:
            playback = BoardPlayback(narration)
            narrator = playback.narrator
            await narrator.process_frame(
                FunctionCallsStartedFrame(
                    function_calls=[
                        FunctionCallFromLLM(
                            function_name="send_message",
                            tool_call_id="call-empty-1",
                            arguments={"agent": "a", "message": "例题合集"},
                            context=cast(Any, None),
                        )
                    ]
                ),
                FrameDirection.DOWNSTREAM,
            )
            narrator.begin_task_call("send_message", "call-empty-1")
            await narrator.complete_task_call(
                "send_message",
                "call-empty-1",
                {
                    "status": "accepted",
                    "agent": "a",
                    "context_id": "ctx-empty",
                    "task_id": "t-empty",
                    "task_state": "submitted",
                },
            )
            await narrator.process_frame(
                FunctionCallResultFrame(
                    function_name="send_message",
                    tool_call_id="call-empty-1",
                    arguments={"agent": "a"},
                    result={"status": "accepted"},
                ),
                FrameDirection.DOWNSTREAM,
            )
            await narrator.process_frame(BotStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
            await narrator.process_frame(BotStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
            # Task completes with only text (no narration steps).
            await backend._update_task(
                "a",
                {"id": "t-empty", "contextId": "ctx-empty", "status": {"state": "completed"}},
            )
            await playback.advance(6.0)
            assert narrator_module.BOARD_LINE not in playback.spoken()
            assert not narrator.owns_context("a", "ctx-empty")
        finally:
            await narration.close()


@pytest.mark.parametrize("terminal", ["COMPLETED", "FAILED", "CANCELED"])
async def test_partial_courseware_stops_writing_when_its_task_ends(terminal: str) -> None:
    told: list[dict[str, Any]] = []

    async def emit(message: dict[str, Any]) -> None:
        if message["type"] == "lecture_writing":
            told.append(message)

    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend))
        playback.narrator._emit = emit
        task = {"id": "t1", "contextId": "ctx1", "status": {"state": "TASK_STATE_WORKING"}}
        await backend._update_task("a", task)
        await playback.publish(1, LECTURE, complete=False)
        assert [message["writing"] for message in told] == [True]

        await backend._update_task(
            "a", {**task, "id": "unrelated", "status": {"state": "TASK_STATE_COMPLETED"}}
        )
        await playback.advance()
        assert [message["writing"] for message in told] == [True]

        await backend._update_task("a", {**task, "status": {"state": f"TASK_STATE_{terminal}"}})
        await playback.advance()
        assert [message["writing"] for message in told] == [True, False]


@pytest.mark.parametrize(
    ("text", "action"),
    [
        ("Pause.", "pause"),
        ("hold on", "pause"),
        ("stop talking", "pause"),
        ("stop", "pause"),
        ("back", "previous"),
        ("Repeat。", "repeat"),
        ("Go on", "resume"),
        ("continue", "resume"),
        ("resume", "resume"),
        ("next page", "next"),
        ("skip", "next"),
        ("previous page", "previous"),
        ("go back", "previous"),
        ("repeat", "repeat"),
        ("explain again", "repeat"),
        ("stop the lecture", "stop"),
        ("go to page 3", "goto"),
        ("jump to summary", "goto"),
        ("show page two", "show"),
        ("delete the third page", "delete"),
        ("pause and explain why", None),
        ("delete page 3?", None),
    ],
)
def test_english_spoken_commands(text: str, action: str | None) -> None:
    assert spoken_command(text) == action


@pytest.mark.parametrize(
    ("text", "outcome"),
    [
        ("Pause.", "command"),
        ("Skip!", "command"),
        ("Repeat.", "command"),
        ("暂停。", "command"),
        ("Hold on.", "command"),
        ("Next page.", "command"),
        ("yes", "ignore"),
        ("okay", "ignore"),
        ("Why repeat this?", "model"),
    ],
)
async def test_barge_in_reaches_lecture_commands(text: str, outcome: str) -> None:
    playback = BoardPlayback(cast(Any, None), language="en")
    await playback.publish(1, [step("0", 0, "Start."), step("1", 0, "Finish.")], complete=True)
    await playback.advance()
    aggregator = LLMUserAggregator(
        LLMContext(),
        params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=create_start_strategies(TurnConfig(eot="smartturn", barge_in="lexicon")),
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.1)],
            )
        ),
    )
    down, _ = await run_test(
        Pipeline([aggregator, narrator_module.LectureCommands(playback.narrator)]),
        frames_to_send=[
            BotStartedSpeakingFrame(),
            VADUserStartedSpeakingFrame(),
            VADUserStoppedSpeakingFrame(),
            TranscriptionFrame(text=text, user_id="user", timestamp="now", finalized=True),
            SleepFrame(sleep=0.25),
        ],
    )
    assert any(isinstance(frame, InterruptionFrame) for frame in down) == (outcome != "ignore")
    assert any(isinstance(frame, LLMContextFrame) for frame in down) == (outcome == "model")


async def test_english_playback_navigation_and_delete() -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(
            Narration(backend), language="en", courses=["cs1501"], llm=Mock(spec=LLMService)
        )
        narrator = playback.narrator
        await narrator.take_courses(["cs1501"])
        courses = narrator.course_attachment()
        assert courses is not None and "cs1501" in courses
        pages = [
            step(str(i), 0, title + ".", pageTitle=title)
            for i, title in enumerate(["Start", "Example", "Summary"])
        ]
        await playback.publish(1, pages, complete=True, context_id="ctx1")
        await playback.advance()
        assert await narrator.command("pause")
        await playback.advance()
        assert "pause" in playback.spoken()[-1].lower()
        assert await narrator.command("resume")
        assert await narrator.command("go to page three")
        assert "Summary" in (narrator._lead or "")
        assert await narrator.command("show the second page")
        assert "Example" in (narrator._line or "")
        assert await narrator.command("delete page 3", context=LLMContext())
        assert playback.sent[-1].arguments["message"] == "Delete slide IDs: 2"


@pytest.mark.parametrize("receipt", ["timeout", "rejected"])
async def test_english_delete_reports_only_confirmed_outcomes(receipt: str) -> None:
    async with BackendInterface(config=A2AConfig()) as backend:
        playback = BoardPlayback(Narration(backend), language="en", llm=Mock(spec=LLMService))
        pages = [
            step(str(i), 0, title + ".", pageTitle=title)
            for i, title in enumerate(["Start", "Example", "Summary"])
        ]
        await playback.publish(1, pages, complete=True, context_id="ctx1")
        await playback.finish_step("Start.")
        await playback.narrator.control("pause")
        before = len(playback.spoken())
        assert await playback.narrator.command("delete page 3", context=LLMContext())
        if receipt == "rejected":
            await playback.sent[-1].result_callback(
                {"status": "accepted", "task_state": "rejected"}
            )
            await playback.advance(60)
            assert playback.spoken()[before:] == ["I couldn't delete that page."]
            return
        await playback.sent[-1].result_callback(
            {
                "status": "error",
                "error_type": "SendMessageTimeoutError",
                "request_id": "delete-wire-id",
            }
        )
        await playback.advance(60)
        await playback.narrator._on_narration(
            NarrationUpdated(
                "a",
                "t2",
                "narration",
                2,
                context_id="ctx1",
                data={"htmlId": HTML_ID, "steps": [], "complete": True, "deletedPageIds": ["2"]},
            )
        )
        await playback.advance()
        assert playback.spoken()[before:] == [
            "The deletion is queued. I'll let you know when it's done.",
            "Deleted one page.",
        ]


@pytest.mark.parametrize(
    ("text", "usable"),
    [
        ('Slides "Sound waves" are ready.', True),
        ("Working. No pages are ready yet.", False),
        ("The first page isn't ready yet.", False),
        ("Working. Page 1 is ready. Page 2 is not ready yet.", True),
        ("Working. No slides are ready yet.", False),
        ("Page 1 is ready. Page 2 is unavailable.", True),
        ("The deck is not available. Page 1 is ready.", False),
    ],
)
async def test_english_prepared_offer_reuses_the_prepared_task(text: str, usable: bool) -> None:
    playback = BoardPlayback(cast(Any, None), language="en", llm=Mock(spec=LLMService))
    narrator = playback.narrator
    await playback.publish(
        1,
        [step("0", 0, "Start.", pageTitle="Opening"), step("1", 0, "Finish.", pageTitle="End")],
        complete=True,
    )
    await playback.finish_step("Start.")
    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await deliver_preparation(playback, preparation_message(text=text))
    await playback.advance(3)
    assert any("Shall I show them" in line for line in playback.spoken()) is usable
    if not usable:
        assert not await narrator.command("Yes, please!", context=LLMContext())
        assert not playback.sent
        return
    if "Sound waves" in text:
        assert "Sound waves" in playback.spoken()[-1]
    assert await narrator.command("Yes, please!", context=LLMContext())
    assert playback.sent[-1].function_name == "get_task"
    assert playback.sent[-1].arguments["task_id"] == "t2"


@pytest.mark.parametrize(("index", "verdict"), [(0, "That's right."), (1, "Not this one.")])
async def test_english_spoken_quiz_verdict(index: int, verdict: str) -> None:
    playback = BoardPlayback(cast(Any, None), language="en")
    question = step(
        "0",
        0,
        "Which one?",
        pageTitle="Quiz",
        choice=[{"text": "A", "right": True}, {"text": "B", "right": False}],
    )
    await playback.publish(1, [question], complete=True)
    await playback.finish_step("Which one?")
    await playback.narrator.answer(index)
    assert playback.spoken()[-1] == verdict


async def test_english_runtime_instructions() -> None:
    from interax_live_lecture.prepared import PREPARATION_REPORT_PREFIX_EN

    playback = BoardPlayback(cast(Any, None), language="en")
    narrator = playback.narrator
    await narrator.take_material("Numbers.pdf", "Counting in binary.")
    await playback.publish(1, [step("0", 0, "Start.", pageTitle="Numbers")], complete=True)
    await playback.finish_step("Start.")
    await playback.publish(
        2,
        [step("0", 0, "Start.", pageTitle="Numbers"), step("1", 0, "Two.", pageTitle="Binary")],
        complete=True,
    )
    await narrator._ask({"text": "Which base?", "choice": [{"text": "Two"}, {"text": "Ten"}]})
    report = preparation_message(text='Page 1 "Counting" is ready.')
    report["content"] = PREPARATION_REPORT_PREFIX_EN + str(report["content"]).split("\n", 1)[1]
    await deliver_preparation(playback, report)
    standing = narrator.standing_note()
    assert standing and "task_id=t2" in standing and "Source:" in standing
    notes = [
        str(message["content"])
        for frame in cast(Notes, narrator._user_aggregator).frames
        if isinstance(frame, LLMMessagesAppendFrame)
        for message in frame.messages
        if isinstance(message, dict) and message["role"] == "developer"
    ]
    for fragment in ("uploaded", "Page sources", "Updated deck", "Quiz:"):
        assert any(fragment in note for note in notes)
    for note in [standing, *notes]:
        assert re.search(r"[\u4e00-\u9fff]", note) is None


@pytest.mark.parametrize("starting", [True, False])
async def test_english_missing_call_recovery(starting: bool) -> None:
    playback = BoardPlayback(cast(Any, None), language="en")
    narrator = playback.narrator
    if not starting:
        await playback.publish(1, [step("0", 0, "Start.", pageTitle="Numbers")], complete=True)
        await playback.finish_step("Start.")
    await narrator.process_frame(UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await narrator.process_frame(UserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    tag = "<start_job>" if starting else "<send_requirement>"
    await narrator.process_frame(
        RTVIServerMessageFrame(data={"type": "action_tag", "tag": tag}), FrameDirection.DOWNSTREAM
    )
    reply = "Let's begin." if starting else "I'll add an example."
    end = LLMFullResponseEndFrame()
    end.metadata[MODEL_REPLY_TEXT] = reply
    await narrator.on_assistant_frame(narrator, end)
    await narrator.on_assistant_turn_stopped(
        narrator, AssistantTurnStoppedMessage(reply, False, "2026-12-13T00:00:00Z")
    )
    model = cast(Notes, narrator._user_aggregator)
    [prompt] = [frame.messages[0]["content"] for frame in model.frames if frame.run_llm]
    assert re.search(r"[\u4e00-\u9fff]", prompt) is None
    assert ("get_task" if starting else "lecture_delete_pages") in prompt


async def test_english_session_recovery_and_material_context() -> None:
    references: dict[str, str | None] = {}
    user = Mock(spec=FrameProcessor)
    async with BackendInterface(config=A2AConfig()) as backend:
        clips = Path(__file__).resolve().parents[2] / "skills" / "live-lecture" / "clips"
        application = lecture_application(
            LectureConfig(
                clips=clips,
                courses=[Course(id="cs1501", title="C++ 程序设计")],
            )
        )
        extension = application.create_session(
            VoiceSession(
                conversation_language="en",
                backend=backend,
                llm=LLMService(),
                tts=IdentityFilter(),
                user_aggregator=user,
                assistant_aggregator=IdentityFilter(),
                recorder=None,
                emit=told_nothing,
                delegate=Mock(),
                context_of=lambda _: None,
                set_session_context=references.__setitem__,
            )
        )
        assert extension.recover and extension.close
        narrator = extension.after_output[0]
        assert isinstance(narrator, LectureNarrator)
        try:
            await narrator.take_courses(["cs1501"])
            assert references["courses"] == "Loaded course materials: C++ Programming (cs1501)"
            course_message = user.queue_frame.call_args_list[0].args[0]
            assert "Compilation and Execution Pipeline" in course_message.messages[0]["content"]
            await narrator.take_material("Notes.txt", "Binary digits")
            await extension.recover()
            recovery = user.queue_frame.call_args.args[0]
            [message] = recovery.messages
            assert message["role"] == "developer" and "native tool call" in message["content"]
            assert "Binary digits" in (references["material"] or "")
            assert "Loaded course materials: C++ Programming (cs1501)" == references["courses"]
            attachment = narrator.attachment()
            assert attachment and "cs1501" in attachment and "[Handout]" in attachment
            for note in (message["content"], *references.values()):
                assert note and re.search(r"[\u4e00-\u9fff]", note) is None
        finally:
            await extension.close()


@pytest.mark.parametrize(
    ("language", "promise", "failure"),
    [
        ("zh", "好，马上开讲。", "没能开讲"),
        ("en", "Let's begin.", "couldn't start"),
    ],
)
async def test_missing_formal_call_retries_once_then_reports_failure(
    language: str, promise: str, failure: str
) -> None:
    playback = BoardPlayback(cast(Any, None), language=language)
    narrator = playback.narrator
    for frame in (UserStartedSpeakingFrame(), UserStoppedSpeakingFrame()):
        await narrator.process_frame(frame, FrameDirection.DOWNSTREAM)
    for _ in range(3):
        end = LLMFullResponseEndFrame()
        end.metadata[MODEL_REPLY_TEXT] = promise
        await narrator.on_assistant_frame(narrator, end)
        await narrator.on_assistant_turn_stopped(
            narrator, AssistantTurnStoppedMessage(promise, False, "2026-12-13T00:00:00Z")
        )
        await playback.advance()
    notes = cast(Notes, narrator._user_aggregator)
    assert len([frame for frame in notes.frames if frame.run_llm]) == 1
    assert len(playback.spoken()) == 1
    assert failure in playback.spoken()[0]


@pytest.mark.parametrize(
    ("receipt", "notice"),
    [
        ({"status": "error", "request_id": "unconfirmed"}, "尚未确认"),
        ({"status": "error", "task_state": "failed", "task_id": "t1"}, "没能开讲"),
    ],
)
async def test_formal_receipt_reports_failure_or_uncertainty_once(
    receipt: dict[str, str], notice: str
) -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    narrator.begin_task_call("send_message", "call")
    await narrator.complete_task_call("send_message", "call", {"agent": "a", **receipt})
    for _ in range(2):
        await playback.advance(12)
    assert len(playback.spoken()) == 1
    assert notice in playback.spoken()[0]
    assert not playback.sent


async def test_stop_before_first_formal_receipt_prevents_start() -> None:
    playback = BoardPlayback(cast(Any, None))
    playback.narrator.begin_task_call("send_message", "formal-t1")
    await playback.narrator.control("stop")
    await receive_formal_task(playback, "t1", "ctx1", "working", "send_message")
    await playback.publish(1, LECTURE)
    await playback.advance()
    assert not playback.spoken()


@pytest.mark.parametrize("path", ["get_task", "lecture_board"])
async def test_private_opening_cannot_be_played_by_itself(path: str) -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    narrator.sync_prepared_messages([preparation_message(text="【开课例子】《统计》已就绪")])
    if path == "get_task":
        narrator.begin_task_call("get_task", "formal-t2")
        await playback.publish(1, EXAMPLE, task_id="t2", context_id="ctx2", complete=True)
        await receive_formal_task(playback, "t2", "ctx2", "completed")
        await playback.advance()
        assert not narrator.owns(("a", "t2"))
        assert not any(line.endswith(EXAMPLE[0]["text"]) for line in playback.spoken())
    else:
        await playback.publish(1, LECTURE)
        await playback.finish_step("开场。")
        await playback.request(context_id="ctx2", task_id="t2")
        assert not playback.sent
        assert playback.results[-1]["status"] == "error"


async def test_formal_attachment_includes_actual_partial_reply() -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator

    async def settled(result: object, *, properties: object = None) -> None:
        pass

    await narrator.handle_tool(
        FunctionCallParams(
            function_name="lecture_clarify",
            tool_call_id="clarify",
            arguments={"topic": "线性回归", "missing": "both", "prepare": False},
            context=LLMContext(),
            llm=cast(Any, None),
            pipeline_worker=cast(Any, None),
            result_callback=settled,
        )
    )
    await narrator.on_opening_reply(
        narrator, narrator_module.UserTurnMessageAddedMessage("三年级", "2026-12-27")
    )
    assert "三年级" in narrator.attachment()
    narrator.begin_task_call("send_message", "formal-t1")
    await receive_formal_task(playback, "t1", "ctx1", "working", "send_message")
    assert "三年级" not in narrator.attachment()


@pytest.mark.parametrize("script_first", [False, True])
async def test_formal_opening_waits_for_matching_html_and_script(script_first: bool) -> None:
    from hashlib import sha256

    async with BackendInterface(config=A2AConfig()) as backend:
        narration = Narration(backend)
        playback = BoardPlayback(narration)
        await narration.start()
        subscription = narration.subscribe(playback.narrator._on_narration)
        playback.narrator.begin_task_call("send_message", "formal-t1")
        await receive_formal_task(playback, "t1", "ctx1", "working", "send_message")
        body = "<p>适合三年级的例子</p>"
        script = {
            "artifactId": "narration",
            "extensions": [NARRATION_EXTENSION],
            "parts": [
                {
                    "mediaType": "application/json",
                    "data": {
                        "htmlId": HTML_ID,
                        "steps": LECTURE[:1],
                        "pageDigests": {"0": sha256(body.encode()).hexdigest()},
                    },
                }
            ],
        }

        def html(version: int, text: str) -> dict[str, Any]:
            return {
                "artifactId": "presentation",
                "extensions": [HTML_EXTENSION],
                "parts": [
                    {
                        "mediaType": "application/json",
                        "data": {
                            "htmlId": HTML_ID,
                            "htmlVersion": version,
                            "pages": [{"id": "0", "title": "例子", "html": text}],
                        },
                    }
                ],
            }

        async def publish(*artifacts: dict[str, Any]) -> None:
            await backend._update_task(
                "a",
                {
                    "id": "t1",
                    "contextId": "ctx1",
                    "artifacts": list(artifacts),
                    "status": {"state": "working"},
                },
            )
            await narration.flush()
            await subscription.flush()
            await playback.advance()

        try:
            if script_first:
                await publish(script)
                assert not playback.spoken()
                await publish(html(1, "<p>旧稿</p>"), script)
            else:
                await publish(html(2, body))
            assert not playback.spoken()
            await publish(html(2, body), script)
            await playback.finish_step("开场。", advance=False)
            await publish(html(2, body), script)
            assert playback.spoken() == ["开场。"]
        finally:
            await narration.close()


@pytest.mark.parametrize("reason", ["consent", "pause", "quiz"])
async def test_rejoin_playing_preserves_interruption_progress_and_quiz(
    tmp_path: Path, reason: str
) -> None:
    store = ConversationStore(tmp_path)
    conversation = new_conversation()
    application = lecture_application(LectureConfig(rejoin="playing"))
    lesson = QUIZ if reason == "quiz" else LECTURE

    def session(backend: BackendInterface, recorder: ConversationRecorder) -> BoardPlayback:
        playback = BoardPlayback(Narration(backend))
        extension = application.create_session(
            VoiceSession(
                backend=backend,
                recorder=recorder,
                tts=cast(Any, playback.voice),
                llm=LLMService(),
                user_aggregator=Mock(spec=FrameProcessor),
                assistant_aggregator=IdentityFilter(),
                emit=playback.emit,
                delegate=playback.delegate,
                context_of=lambda _: "ctx1",
                conversation_language="zh",
            )
        )
        narrator = extension.after_output[0]
        assert isinstance(narrator, LectureNarrator)
        narrator._clock = lambda: playback.now
        playback.narrator = narrator
        return playback

    async with BackendInterface(config=A2AConfig()) as backend:
        playback = session(backend, ConversationRecorder(store, conversation))
        await playback.publish(1, lesson, complete=True)
        await playback.finish_step(lesson[0]["text"])
        narrator = playback.narrator
        if reason == "quiz":
            await playback.finish_step(lesson[1]["text"])
        elif reason == "consent":
            for frame in (
                UserStartedSpeakingFrame(),
                UserStoppedSpeakingFrame(),
                LLMFullResponseStartFrame(),
                BotStartedSpeakingFrame(),
                LLMFullResponseEndFrame(),
            ):
                await narrator.process_frame(frame, FrameDirection.DOWNSTREAM)
            await playback.advance(3)
            assert RESUME_QUESTION not in playback.spoken()
            await narrator.process_frame(BotStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
            await playback.advance(3)
            assert playback.spoken().count(RESUME_QUESTION) == 1
        else:
            await narrator.control("pause")

        saved = store.load(conversation.id)
        assert saved is not None
        resumed = session(backend, ConversationRecorder(store, saved))
        await resumed.publish(2, lesson, complete=True)
        await resumed.advance(4)
        await resumed.publish(3, lesson, complete=True)
        resumed.narrator.begin_task_call("get_task", "formal-t1")
        await receive_formal_task(resumed, "t1", "ctx1", "completed")
        await resumed.advance(4)
        assert resumed.spoken() == []
        if reason == "quiz":
            assert resumed.states[-1] == "waiting"
            assert (await resumed.narrator.answer(0))["status"] == "ok"
        else:
            assert resumed.states[-1] == "paused"
            if reason == "pause":
                assert not await resumed.narrator.command("好的")
            assert await resumed.narrator.command("好的" if reason == "consent" else "继续讲")
            await resumed.finish_step("第一点。")
            for frame in (
                UserStartedSpeakingFrame(),
                UserStoppedSpeakingFrame(),
                LLMFullResponseStartFrame(),
                LLMFullResponseEndFrame(),
            ):
                await resumed.narrator.process_frame(frame, FrameDirection.DOWNSTREAM)
            await resumed.advance(3)
            await resumed.advance(4)
            assert resumed.spoken().count(RESUME_QUESTION) == 1
            assert not await resumed.narrator.command("好，那刚才为什么这么算？")
            assert not any(text.endswith("第二点。") for text in resumed.spoken())


async def test_pause_before_formal_receipt_holds_matching_late_opening() -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    narrator.begin_task_call("send_message", "formal-t1")
    assert (await narrator.control("pause"))["status"] == "ok"
    await receive_formal_task(playback, "t1", "ctx1", "working", "send_message")
    await playback.publish(1, LECTURE)
    await playback.advance(5)
    assert not playback.spoken()
    assert await narrator.command("继续讲")
    await playback.finish_step("开场。")


async def test_formal_retry_silence_is_bounded_and_never_retries_again() -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    for frame in (UserStartedSpeakingFrame(), UserStoppedSpeakingFrame()):
        await narrator.process_frame(frame, FrameDirection.DOWNSTREAM)
    end = LLMFullResponseEndFrame()
    end.metadata[MODEL_REPLY_TEXT] = "好，马上开讲。"
    await narrator.on_assistant_frame(narrator, end)
    await narrator.on_assistant_turn_stopped(
        narrator, AssistantTurnStoppedMessage("好，马上开讲。", False, "2026-12-27")
    )
    await playback.advance(60)
    await playback.advance(60)
    assert len(playback.spoken()) == 1 and "没能开讲" in playback.spoken()[0]
    notes = cast(Notes, narrator._user_aggregator)
    assert len([frame for frame in notes.frames if frame.run_llm]) == 1


@pytest.mark.parametrize("receipt_first", [False, True])
async def test_new_topic_clarification_retires_the_previous_opening(receipt_first: bool) -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    narrator.begin_task_call("send_message", "formal-t1")
    if receipt_first:
        await receive_formal_task(playback, "t1", "ctx1", "working", "send_message")

    async def capture(result: object, *, properties: object = None) -> None:
        pass

    await narrator.handle_tool(
        FunctionCallParams(
            function_name="lecture_clarify",
            tool_call_id="clarify-next",
            arguments={"topic": "几何", "missing": "grade", "prepare": False},
            context=LLMContext(),
            llm=cast(Any, None),
            pipeline_worker=cast(Any, None),
            result_callback=capture,
        )
    )
    if not receipt_first:
        await receive_formal_task(playback, "t1", "ctx1", "working", "send_message")
    await playback.publish(1, LECTURE, complete=True)
    await playback.advance(12)
    assert playback.spoken() == ["你现在上几年级，或者多大了？"]
    assert not narrator.owns(("a", "t1"))


@pytest.mark.parametrize(
    ("language", "reply", "consent"),
    [
        ("zh", "", False),
        ("zh", "先不继续", False),
        ("zh", "好，那这个点为什么在这里？", False),
        ("en", "Not now.", False),
        ("en", "Yes, but why is that point here?", False),
        ("en", "Please don't continue the lesson.", False),
        ("en", "Yes, please continue the lesson.", True),
        ("zh", "好的，请继续讲这堂课。", True),
    ],
)
async def test_model_resume_requires_clear_consent(
    language: str, reply: str, consent: bool
) -> None:
    playback = BoardPlayback(cast(Any, None), language=language)
    invitation = "Shall I continue?" if language == "en" else RESUME_QUESTION
    narrator = playback.narrator
    await playback.publish(1, LECTURE)
    await playback.finish_step("开场。")
    for frame in (
        UserStartedSpeakingFrame(),
        UserStoppedSpeakingFrame(),
        LLMFullResponseStartFrame(),
        LLMFullResponseEndFrame(),
    ):
        await narrator.process_frame(frame, FrameDirection.DOWNSTREAM)
    await playback.advance(4)
    assert playback.spoken()[-1] == invitation
    if reply:
        await narrator.on_opening_reply(
            narrator, narrator_module.UserTurnMessageAddedMessage(reply, "2026-12-27")
        )

    async def capture(result: dict[str, Any], *, properties: object = None) -> None:
        playback.results.append(result)

    await narrator.handle_tool(
        FunctionCallParams(
            function_name="lecture_control",
            tool_call_id="resume",
            arguments={"action": "resume"},
            context=LLMContext(),
            llm=cast(Any, None),
            pipeline_worker=cast(Any, None),
            result_callback=capture,
        )
    )
    if consent:
        assert playback.results[-1]["status"] == "ok"
        await playback.advance(4)
        await playback.finish_step("第一点。")
        return
    assert playback.results[-1]["status"] == "ignored"
    await playback.advance(4)
    assert playback.spoken() == ["开场。", invitation]
    assert await narrator.command("继续讲")


@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize(
    ("failure", "notice"),
    [
        ({"task_id": "t2", "context_id": "ctx2", "task_state": "failed"}, "没能开讲"),
        ({"request_id": "unconfirmed"}, "尚未确认"),
    ],
)
async def test_failed_direct_switch_cancels_only_an_unheard_opening(
    started: bool, failure: dict[str, str], notice: str
) -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    narrator.begin_task_call("send_message", "formal-t1")
    await receive_formal_task(playback, "t1", "ctx1", "working", "send_message")
    if started:
        await playback.publish(1, LECTURE, complete=True)
        await playback.finish_step("开场。")

    narrator.begin_task_call("send_message", "formal-t2")
    await narrator.complete_task_call(
        "send_message", "formal-t2", {"agent": "a", "status": "error", **failure}
    )
    await playback.publish(2, LECTURE, complete=True)
    await playback.advance(12)
    assert notice in playback.spoken()[-1]
    if started:
        await playback.finish_step("第一点。")
        assert playback.spoken().count("开场。") == 1
    else:
        await playback.advance(12)
        assert len(playback.spoken()) == 1
        assert not narrator.owns(("a", "t1"))


@pytest.mark.parametrize("outcome", ["accepted", "failed", "unconfirmed"])
@pytest.mark.parametrize("arrival", ["script_first", "receipt_first", "while_switching"])
async def test_direct_switch_ignores_an_older_outstanding_opening(
    outcome: str, arrival: str
) -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    narrator.begin_task_call("send_message", "formal-t1")
    narrator.begin_task_call("send_message", "formal-t2")

    if arrival == "while_switching":
        await receive_formal_task(playback, "t1", "ctx1", "working", "send_message")
        await playback.publish(1, LECTURE, complete=True)
        await playback.advance(12)
        assert not playback.spoken()

    if outcome == "accepted":
        await receive_formal_task(playback, "t2", "ctx2", "working", "send_message")
        await playback.publish(
            2, [step("0", 0, "新课开场。")], task_id="t2", context_id="ctx2", html_id="new"
        )
    else:
        failure = (
            {"task_id": "t2", "context_id": "ctx2", "task_state": "failed"}
            if outcome == "failed"
            else {"request_id": "unconfirmed"}
        )
        await narrator.complete_task_call(
            "send_message", "formal-t2", {"agent": "a", "status": "error", **failure}
        )

    if arrival == "script_first":
        await playback.publish(3, LECTURE, complete=True)
    if arrival != "while_switching":
        await receive_formal_task(playback, "t1", "ctx1", "working", "send_message")
    if arrival == "receipt_first":
        await playback.publish(3, LECTURE, complete=True)

    assert not narrator.owns(("a", "t1"))
    if outcome == "accepted":
        await playback.finish_step("新课开场。")
        assert playback.spoken() == ["新课开场。"]
    else:
        await playback.advance(12)
        await playback.advance(12)
        assert len(playback.spoken()) == 1
        assert ("没能开讲" if outcome == "failed" else "尚未确认") in playback.spoken()[0]


@pytest.mark.parametrize("outcome", ["accepted", "failed", "unconfirmed"])
async def test_cancelled_tool_wait_does_not_release_a_superseded_opening(outcome: str) -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    narrator.begin_task_call("send_message", "formal-t1")
    await receive_formal_task(playback, "t1", "ctx1", "working", "send_message")

    call = FunctionCallFromLLM(
        "send_message", "formal-t2", {"agent": "a", "message": "直接讲新课"}, LLMContext()
    )
    await narrator.process_frame(FunctionCallsStartedFrame([call]), FrameDirection.DOWNSTREAM)
    narrator.begin_task_call("send_message", "formal-t2")
    await playback.publish(1, LECTURE, complete=True)
    await playback.advance(12)
    assert not playback.spoken()
    await narrator.process_frame(
        FunctionCallCancelFrame(function_name="send_message", tool_call_id="formal-t2"),
        FrameDirection.DOWNSTREAM,
    )
    await playback.advance(12)
    assert not playback.spoken()

    if outcome == "accepted":
        await receive_formal_task(playback, "t2", "ctx2", "working", "send_message")
        await playback.publish(
            2, [step("0", 0, "新课开场。")], task_id="t2", context_id="ctx2", html_id="new"
        )
        await playback.finish_step("新课开场。")
        assert playback.spoken() == ["新课开场。"]
    else:
        failure = (
            {"task_id": "t2", "context_id": "ctx2", "task_state": "failed"}
            if outcome == "failed"
            else {"request_id": "unconfirmed"}
        )
        await narrator.complete_task_call(
            "send_message", "formal-t2", {"agent": "a", "status": "error", **failure}
        )
        await playback.advance(12)
        await playback.advance(12)
        assert len(playback.spoken()) == 1
        assert ("没能开讲" if outcome == "failed" else "尚未确认") in playback.spoken()[0]
    assert not narrator.owns(("a", "t1"))


async def test_new_opening_does_not_wait_for_an_older_tool_receipt() -> None:
    playback = BoardPlayback(cast(Any, None))
    narrator = playback.narrator
    narrator.begin_task_call("send_message", "formal-t1")
    narrator.begin_task_call("send_message", "formal-t2")
    await receive_formal_task(playback, "t2", "ctx2", "working", "send_message")
    await playback.publish(
        1, [step("0", 0, "新课开场。")], task_id="t2", context_id="ctx2", html_id="new"
    )
    await playback.finish_step("新课开场。")
    await receive_formal_task(playback, "t1", "ctx1", "working", "send_message")
    await playback.publish(2, LECTURE, complete=True)
    await playback.advance(12)
    assert playback.spoken() == ["新课开场。"]


async def test_narrator_publishes_course_theme_and_propagates_to_fresh_interlude() -> None:
    session_context: dict[str, str | None] = {}
    playback = BoardPlayback(cast(Any, None))
    playback.narrator._set_session_context = session_context.__setitem__

    await playback.narrator._on_narration(
        NarrationUpdated(
            "a",
            "t1",
            "narration",
            1,
            data={
                "htmlId": HTML_ID,
                "steps": LECTURE,
                "complete": False,
                "courseTheme": "blueprint",
                "pages": [
                    {"pageId": page["pageId"], "title": page["pageTitle"]} for page in LECTURE
                ],
            },
        )
    )
    assert session_context.get("theme") is not None
    assert "【主题】blueprint【主题结束】" in (session_context["theme"] or "")

    await playback.finish_step("开场。")
    track = playback.narrator._tracks[("a", "t1")]
    settled_results: list[dict[str, Any]] = []

    async def settled(
        result: dict[str, Any], *, properties: FunctionCallResultProperties | None = None
    ) -> None:
        settled_results.append(result)

    await playback.narrator._board_interlude(
        FunctionCallParams(
            function_name=BOARD[0],
            tool_call_id="fresh-interlude",
            arguments={"request": "简短补充指针和引用的区别"},
            llm=cast(Any, None),
            pipeline_worker=cast(Any, None),
            context=LLMContext(),
            result_callback=settled,
        ),
        track,
        LECTURE[0]["pageId"],
        "【简短补充】讲一下指针和引用的区别",
        context_id=None,
        task_id=None,
        agent="a",
    )
    assert len(playback.sent) == 1
    assert "【主题】blueprint【主题结束】" in playback.sent[0].arguments["message"]

    await playback.narrator._on_narration(
        NarrationUpdated(
            "a",
            "t1",
            "narration",
            2,
            data={
                "htmlId": HTML_ID,
                "steps": LECTURE,
                "complete": True,
                "courseTheme": "studio",
                "pages": [
                    {"pageId": page["pageId"], "title": page["pageTitle"]} for page in LECTURE
                ],
            },
        )
    )
    assert "【主题】studio【主题结束】" in (session_context["theme"] or "")


async def test_narrator_ignores_out_of_order_older_html_version_theme_update() -> None:
    session_context: dict[str, str | None] = {}
    playback = BoardPlayback(cast(Any, None))
    playback.narrator._set_session_context = session_context.__setitem__

    # Newer version v9 with studio arrives first on task t2.
    await playback.narrator._on_narration(
        NarrationUpdated(
            "a",
            "t2",
            "narration",
            1,
            context_id="ctx-main",
            data={
                "htmlId": HTML_ID,
                "htmlVersion": 9,
                "steps": LECTURE,
                "complete": True,
                "courseTheme": "studio",
                "pages": [
                    {"pageId": page["pageId"], "title": page["pageTitle"]} for page in LECTURE
                ],
            },
        )
    )
    assert "【主题】studio【主题结束】" in (session_context["theme"] or "")

    # Stale out-of-order version v7 with blueprint arrives later on sibling task t1 of same deck.
    await playback.narrator._on_narration(
        NarrationUpdated(
            "a",
            "t1",
            "narration",
            1,
            context_id="ctx-main",
            data={
                "htmlId": HTML_ID,
                "htmlVersion": 7,
                "steps": LECTURE,
                "complete": True,
                "courseTheme": "blueprint",
                "pages": [
                    {"pageId": page["pageId"], "title": page["pageTitle"]} for page in LECTURE
                ],
            },
        )
    )
    assert "【主题】studio【主题结束】" in (session_context["theme"] or "")
    assert "blueprint" not in (session_context["theme"] or "")

    # Fresh interlude inherits the latest version's studio theme, not the stale v7 blueprint.
    await playback.finish_step("开场。")
    track = playback.narrator._tracks[("a", "t2")]

    async def settled(
        result: Any, *, properties: FunctionCallResultProperties | None = None
    ) -> None:
        del result, properties
        return None

    await playback.narrator._board_interlude(
        FunctionCallParams(
            function_name=BOARD[0],
            tool_call_id="interlude-after-ooo",
            arguments={"request": "简短补充一个例子"},
            llm=cast(Any, None),
            pipeline_worker=cast(Any, None),
            context=LLMContext(),
            result_callback=settled,
        ),
        track,
        LECTURE[0]["pageId"],
        "【简短补充】补充一个例子",
        context_id=None,
        task_id=None,
        agent="a",
    )
    assert len(playback.sent) == 1
    assert "【主题】studio【主题结束】" in playback.sent[0].arguments["message"]


async def test_narrator_publishes_custom_art_direction_and_propagates_to_fresh_interlude() -> None:
    session_context: dict[str, str | None] = {}
    playback = BoardPlayback(cast(Any, None))
    playback.narrator._set_session_context = session_context.__setitem__

    ocean_art = {
        "name": "深海生物发光图鉴",
        "mood": "幽暗海渊配合发光青与珊瑚红",
        "mode": "dark",
        "bg": "#061826",
        "surface": "#0d2638",
        "ink": "#e6f7ff",
        "muted": "#8cb8cc",
        "accent": "#00e5ff",
        "palette": ["#ff6b6b", "#5eead4"],
        "typography": "rounded",
        "motif": "水彩波纹与生物荧光微粒",
    }
    await playback.narrator._on_narration(
        NarrationUpdated(
            "a",
            "t1",
            "narration",
            1,
            context_id="ctx-main",
            data={
                "htmlId": HTML_ID,
                "htmlVersion": 1,
                "steps": LECTURE,
                "complete": True,
                "courseArtDirection": ocean_art,
                "pages": [
                    {"pageId": page["pageId"], "title": page["pageTitle"]} for page in LECTURE
                ],
            },
        )
    )
    assert session_context.get("theme") is not None
    assert "【设计】" in (session_context["theme"] or "")
    assert "深海生物发光图鉴" in (session_context["theme"] or "")

    await playback.finish_step("开场。")
    track = playback.narrator._tracks[("a", "t1")]

    async def settled(
        result: Any, *, properties: FunctionCallResultProperties | None = None
    ) -> None:
        del result, properties
        return None

    await playback.narrator._board_interlude(
        FunctionCallParams(
            function_name=BOARD[0],
            tool_call_id="interlude-custom-art",
            arguments={"request": "简短补充一个深海热泉例子"},
            llm=cast(Any, None),
            pipeline_worker=cast(Any, None),
            context=LLMContext(),
            result_callback=settled,
        ),
        track,
        LECTURE[0]["pageId"],
        "【简短补充】讲讲深海热泉例子",
        context_id=None,
        task_id=None,
        agent="a",
    )
    assert len(playback.sent) == 1
    sent_message = playback.sent[0].arguments["message"]
    assert "【设计】" in sent_message and "深海生物发光图鉴" in sent_message
    assert "【主题】" not in sent_message

    # Later switch to preset theme="chalkboard" clears custom art_direction and emits 【主题】.
    await playback.narrator._on_narration(
        NarrationUpdated(
            "a",
            "t2",
            "narration",
            2,
            context_id="ctx-main",
            data={
                "htmlId": HTML_ID,
                "htmlVersion": 2,
                "steps": LECTURE,
                "complete": True,
                "courseTheme": "chalkboard",
                "pages": [
                    {"pageId": page["pageId"], "title": page["pageTitle"]} for page in LECTURE
                ],
            },
        )
    )
    assert "【主题】chalkboard【主题结束】" in (session_context["theme"] or "")
    assert "【设计】" not in (session_context["theme"] or "")


@pytest.mark.parametrize("stop", [False, True])
async def test_new_lesson_clears_previous_visual_style(stop: bool) -> None:
    session_context: dict[str, str | None] = {}
    playback = BoardPlayback(cast(Any, None))
    playback.narrator._set_session_context = session_context.__setitem__
    await playback.narrator._on_narration(
        NarrationUpdated(
            "a",
            "t1",
            "narration",
            1,
            context_id="ctx1",
            data={"htmlId": HTML_ID, "steps": LECTURE, "courseTheme": "blueprint"},
        )
    )
    assert "blueprint" in (session_context["theme"] or "")
    if stop:
        await playback.narrator.control("stop")
    else:
        await playback.publish(1, LECTURE, task_id="t2", context_id="ctx2", html_id="new")
    assert session_context["theme"] is None
    assert playback.narrator._course_theme is None
