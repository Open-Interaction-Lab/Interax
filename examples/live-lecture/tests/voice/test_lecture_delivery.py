"""Replay scripted learner turns through Work, A2A, narration and the lecture browser."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast
from unittest.mock import Mock

import pytest

pytest.importorskip("pipecat")

from interax_live_lecture.application import lecture_application
from interax_live_lecture.config import LectureConfig
from interax_live_lecture.narration import NARRATION_EXTENSION
from interax_live_lecture.narrator import LectureNarrator, NarrationStepEndFrame
from interax_live_lecture.publisher import NarrationPublisher
from openai.types.responses import ResponseTextDeltaEvent
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import UserTurnMessageAddedMessage
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallParams, LLMService
from playwright.async_api import Page, expect

from interax_voice.application import VoiceSession
from interax_voice.backend.config import A2AConfig
from interax_voice.backend.interface import BackendInterface
from interax_voice.backend.processor import BackendTaskProcessor
from interax_voice.backend.protocol import TERMINAL
from interax_voice.backend.renderable_html import HTML_EXTENSION
from interax_voice.conversations import ConversationRecorder, ConversationStore, new_conversation
from interax_work.applications import AgentApplication, ApplicationRegistry
from interax_work.harness import SessionService
from interax_work.items import TResponseStreamEvent
from interax_work.streaming import SessionAgent
from interax_work.testing import ScriptedModel, assistant_message
from tests.test_skill_runtime import root_config
from tests.voice.delivery_helpers import (
    browser_delivery,
    completed_task,
    deliver_to_browser,
    serve_delivery,
)
from voice.test_narrator import Notes
from voice.test_transcript_browser import fresh_lecture_page as fresh_lecture_page

AGENT = "interax"
APP = "live-lecture"
LANG = Literal["zh", "en"]


@dataclass
class Lesson:
    backend: BackendInterface
    processor: BackendTaskProcessor
    narrator: LectureNarrator
    output: Notes
    events: list[dict[str, Any]]
    now: float = 100.0

    async def tick(self) -> None:
        await self.narrator.flush_task_events()
        self.now += 3
        await self.narrator._advance()

    def spoken(self) -> list[str]:
        return [frame.text for frame in self.output.frames if isinstance(frame, TTSSpeakFrame)]

    async def finish(self) -> None:
        end = self.output.frames[-1]
        assert isinstance(end, NarrationStepEndFrame)
        await self.narrator.process_frame(end, FrameDirection.DOWNSTREAM)


@asynccontextmanager
async def voice(
    config: A2AConfig, page: Page, recorder: ConversationRecorder, language: LANG
) -> AsyncIterator[Lesson]:
    events: list[dict[str, Any]] = []

    async def emit(event: dict[str, Any]) -> None:
        await deliver_to_browser(page, event)
        events.append(event)

    async with (
        BackendInterface(
            config=config, extensions=(HTML_EXTENSION, NARRATION_EXTENSION)
        ) as backend,
        browser_delivery(backend, emit, separate_extensions=(NARRATION_EXTENSION,)),
    ):
        await backend.describe()
        output = Notes()
        notes = cast(FrameProcessor, Notes())
        session = VoiceSession(
            backend=backend,
            conversation_language=language,
            recorder=recorder,
            tts=cast(FrameProcessor, output),
            llm=LLMService(),
            user_aggregator=Mock(spec=FrameProcessor),
            assistant_aggregator=Mock(spec=FrameProcessor),
            emit=emit,
            delegate=Mock(),
            context_of=lambda key: (backend.snapshot(*key) or {}).get("contextId"),
        )
        extension = lecture_application(LectureConfig(rejoin="playing")).create_session(session)
        narrator = extension.after_output[0]
        assert isinstance(narrator, LectureNarrator)
        processor = BackendTaskProcessor(
            backend=backend,
            user_aggregator=notes,
            context=LLMContext(),
            conversation_language=language,
            attachment=extension.attachment,
            on_task_call=extension.on_task_call,
            on_task_result=extension.on_task_result,
            task_is_spoken=extension.task_is_spoken,
            completion_ready=extension.completion_ready,
            flush_task_events=extension.flush_task_events,
        )
        lesson = Lesson(backend, processor, narrator, output, events)
        # Drive the scheduler clock and output markers explicitly, without a TTS provider.
        narrator._clock = lambda: lesson.now
        narrator._subscription = narrator._narration.subscribe(narrator._on_narration)
        assert extension.start and extension.close
        try:
            await processor.start()
            await extension.start()
            yield lesson
        finally:
            await processor.cleanup()
            await extension.close()


@pytest.mark.parametrize(
    ("language", "mode"),
    [
        ("zh", "interrupt"),
        ("en", "interrupt"),
        ("en", "direct"),
        ("zh", "failure"),
    ],
)
async def test_lecture_delivery(
    tmp_path: Path, fresh_lecture_page: Page, language: LANG, mode: str
) -> None:
    page = fresh_lecture_page
    english = language == "en"
    topic = "Linear regression" if english else "线性回归"
    grade = "Third grade." if english else "三年级"
    first = "Think about ice cream on a hot day." if english else "想想热天的冰淇淋。"
    second = "Each dot represents a day." if english else "一个点代表一天。"
    question = (
        "What grade are you in, and have you seen this idea before?"
        if english
        else ("你现在上几年级，之前接触过这个概念吗？")
    )
    interruption = "Why ice cream?" if english else "为什么用冰淇淋举例？"
    answer = "It sells more on hot days." if english else "热天通常卖得更多。"
    invitation = "Shall I continue?" if english else "需要我接着讲吗？"
    if not english:
        await page.locator("#language-toggle").click()
    await page.get_by_role("button", name="Start call" if english else "开始通话").click()
    await page.wait_for_function("window.finishConnection !== undefined")
    await page.evaluate("finishConnection()")

    release = asyncio.Event()
    pages = [
        {
            "page": {
                "title": topic if n == 0 else f"{topic} {n + 1}",
                "layout": "title",
                "sub": grade if mode == "interrupt" else topic + "!",
                "say": first if n == 0 else second if n == 1 else f"{n}.",
            }
        }
        for n in range(5)
    ]
    records = [json.dumps(record, ensure_ascii=False) + "\n" for record in pages]
    opening = '{"supersede":[]}\n' + records[0]
    plan = opening + "".join(records[1:])

    class PausedLecture(ScriptedModel):
        async def stream_response(
            self, *args: Any, **kwargs: Any
        ) -> AsyncIterator[TResponseStreamEvent]:
            source = super().stream_response(*args, **kwargs)
            assert isinstance(source, AsyncGenerator)
            async with aclosing(source) as stream:
                async for event in stream:
                    if isinstance(event, ResponseTextDeltaEvent) and event.delta == plan:
                        yield event.model_copy(update={"delta": opening})
                        await release.wait()
                        yield event.model_copy(update={"delta": "".join(records[1:])})
                    else:
                        yield event

    model = PausedLecture(
        [[assistant_message('{"supersede":[]}\n' if mode == "failure" else plan)]]
    )

    def configure(agent: SessionAgent) -> None:
        agent.model = model
        agent.max_planning_retries = 0

    registry = ApplicationRegistry()
    registry.register(AgentApplication(name=APP, skill=APP, configure=configure))
    service = SessionService(
        root_config(),
        skill_root=Path(__file__).resolve().parents[2] / "skills",
        workspace_parent=tmp_path / "work",
        application_registry=registry,
    )
    store = ConversationStore(tmp_path / "history")
    conversation = new_conversation()
    card = page.locator("#transcript .delegation-card .state")
    board = page.frame_locator("#html-board iframe").frame_locator('iframe[data-item-id="slide"]')
    async with serve_delivery(
        service,
        tmp_path / "tasks.sqlite3",
        application=APP,
        artifact_publishers=(NarrationPublisher(),),
    ) as config:
        async with voice(config, page, ConversationRecorder(store, conversation), language) as call:
            results: list[dict[str, Any]] = []

            async def capture(result: dict[str, Any], *, properties: object = None) -> None:
                results.append(result)

            def tool(name: str, arguments: dict[str, Any]) -> FunctionCallParams:
                return FunctionCallParams(
                    function_name=name,
                    tool_call_id=name,
                    arguments=arguments,
                    context=LLMContext(),
                    llm=LLMService(),
                    pipeline_worker=cast(Any, None),
                    result_callback=capture,
                )

            async def learner(text: str) -> None:
                await page.evaluate("text => callbacks.onUserInput({text, final: true})", text)
                await call.narrator.on_opening_reply(
                    call.narrator, UserTurnMessageAddedMessage(text, "2026-12-27")
                )

            request = f"Teach {topic} now." if english else f"直接讲{topic}。"
            if mode == "interrupt":
                await learner("Teach me linear regression." if english else "给我讲线性回归。")
                await call.narrator.handle_tool(
                    tool(
                        "lecture_clarify",
                        {
                            "topic": topic,
                            "missing": "both",
                            "prepare": False,
                        },
                    )
                )
                assert call.spoken() == [question]
                await learner(grade)
            else:
                await learner(request)
            await page.evaluate(
                """message => callbacks.onLLMFunctionCallInProgress({
                function_name: 'send_message', tool_call_id: 'send_message', arguments: {message}
            })""",
                request,
            )
            try:
                await call.processor.handle_tool(
                    tool(
                        "send_message",
                        {
                            "agent": AGENT,
                            "message": request,
                            "skill": APP,
                        },
                    )
                )
                receipt = results[-1]
                assert receipt["status"] == "accepted", receipt
                task_id = receipt["task_id"]
                await page.evaluate(
                    """result => callbacks.onLLMFunctionCallStopped({
                    function_name: 'send_message', tool_call_id: 'send_message', result
                })""",
                    receipt,
                )
                if mode == "failure":
                    async with asyncio.timeout(15):
                        while call.backend.task_state(AGENT, task_id) not in TERMINAL:
                            await asyncio.sleep(0.02)
                    assert call.backend.task_state(AGENT, task_id) == "failed"
                    await call.tick()
                    assert len(call.spoken()) == 1 and "没能开讲" in call.spoken()[0]
                    await expect(card).to_contain_text("失败")
                    assert not any(e["type"] == "lecture_cue" for e in call.events)
                    return
                await expect(board.get_by_text(topic, exact=True)).to_be_visible(timeout=15000)
                async with asyncio.timeout(10):
                    while first not in call.spoken():
                        await call.tick()
                        await asyncio.sleep(0.02)
                assert call.backend.task_state(AGENT, task_id) not in TERMINAL
                assert call.spoken() == ([question, first] if mode == "interrupt" else [first])
                await call.finish()
                (cue,) = [e for e in call.events if e["type"] == "lecture_cue"]
                assert cue["taskId"] == task_id and cue["pageId"] == "0"
            finally:
                release.set()

            task = await completed_task(call.backend, AGENT, task_id)
            await expect(card).to_contain_text("Completed" if english else "已完成")
            (session,) = await service.sessions()
            snapshot = await service.delivery_snapshot(session.session_id)
            (formal,) = snapshot.requests
            assert topic in formal.input and "[Start lesson]" in formal.input
            assert (grade in formal.input) == (mode == "interrupt")
            assert len(snapshot.renderboard.pages) == 5
            assert task["contextId"] == receipt["context_id"]
            model.assert_complete()
            if mode == "direct":
                await call.narrator.control("pause")
            else:
                await learner(interruption)
                assert not await call.narrator.command(interruption)
                for frame in (UserStartedSpeakingFrame(), UserStoppedSpeakingFrame()):
                    await call.narrator.process_frame(frame, FrameDirection.DOWNSTREAM)
                for frame in (
                    LLMFullResponseStartFrame(),
                    BotStartedSpeakingFrame(),
                    LLMTextFrame(answer),
                    LLMFullResponseEndFrame(),
                ):
                    await call.narrator.on_model_frame(call.narrator, frame)
                    await call.narrator.process_frame(frame, FrameDirection.DOWNSTREAM)
                await call.tick()
                assert invitation not in call.spoken()
                await call.narrator.process_frame(
                    BotStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM
                )
                await call.tick()
                assert call.spoken() == [question, first, invitation]
            await page.evaluate("client.cut()")
            await page.wait_for_function("connections.length === 2")
            assert (
                await page.evaluate("new URL(connections[1]).searchParams.get('rejoin')") == "held"
            )

        saved = store.load(conversation.id)
        assert saved is not None
        progress = saved.application_state[APP]
        assert isinstance(progress, dict) and progress[f"{AGENT} {task_id}"] == [cue["id"]]
        await page.evaluate("finishConnection()")
        async with voice(config, page, ConversationRecorder(store, saved), language) as rejoined:
            await rejoined.tick()
            await expect(board.get_by_text(topic, exact=True)).to_be_visible()
            assert rejoined.spoken() == []
            assert rejoined.backend.task_state(AGENT, task_id) == "completed"
            if mode == "direct":
                assert not await rejoined.narrator.command("yes")
                await rejoined.tick()
                assert rejoined.spoken() == []
                return
            assert await rejoined.narrator.command("yes" if english else "好的")
            await rejoined.tick()
            assert len(rejoined.spoken()) == 1 and rejoined.spoken()[0].endswith(second)
            await rejoined.finish()
            await expect(board.get_by_text(f"{topic} 2", exact=True)).to_be_visible()
            assert len(model.calls) == 1
