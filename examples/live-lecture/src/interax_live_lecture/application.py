"""Bind narration, lecture tools and playback scheduling to each voice session."""

from pathlib import Path

import httpx
from a2a.client.errors import A2AClientError
from loguru import logger
from pipecat.frames.frames import LLMMessagesAppendFrame
from pydantic import JsonValue, TypeAdapter

from interax_live_lecture.config import LectureConfig
from interax_live_lecture.course_routes import CatalogueClip
from interax_live_lecture.narration import NARRATION_EXTENSION, Narration
from interax_live_lecture.narrator import LECTURE_TOOLS, LectureCommands, LectureNarrator
from interax_live_lecture.prompt import (
    LEAKED_CALL_PROMPT,
    LEAKED_CALL_PROMPT_EN,
    LECTURE_CHARACTER_PROMPT,
    LECTURE_CHARACTER_PROMPT_EN,
    LECTURE_PROMPT,
    LECTURE_PROMPT_EN,
)
from interax_voice.application import SessionExtension, VoiceApplication, VoiceSession


def lecture_application(config: LectureConfig) -> VoiceApplication:
    # What each course holds, by the names a learner would say: read once, like the catalogue.
    catalogue = (
        TypeAdapter(list[CatalogueClip]).validate_json((config.clips / "index.json").read_bytes())
        if config.clips is not None
        else []
    )
    course_names = {
        course.id: [clip.title for clip in catalogue if clip.course == course.id]
        for course in config.courses
    }

    def create_session(session: VoiceSession) -> SessionExtension:
        if not config.narration:
            return SessionExtension()
        narration = Narration(session.backend)
        saved = (
            session.recorder.conversation.application_state.get("live-lecture", {})
            if session.recorder is not None
            else {}
        )
        progress = TypeAdapter(dict[str, list[str]]).validate_python(saved)
        said = {(key.split(" ", 1)[0], key.split(" ", 1)[1]): ids for key, ids in progress.items()}

        async def remember(said: dict[tuple[str, str], list[str]]) -> None:
            if session.recorder is not None:
                state: dict[str, JsonValue] = {
                    f"{agent} {task_id}": list(ids) for (agent, task_id), ids in said.items()
                }
                await session.recorder.save_application_state("live-lecture", state)

        narrator = LectureNarrator(
            narration=narration,
            conversation_language=session.conversation_language,
            tts=session.tts,
            user_aggregator=session.user_aggregator,
            emit=session.emit,
            llm=session.llm,
            delegate=session.delegate,
            context_of=session.context_of,
            duck=config.duck,
            lectures=lambda agent: session.backend.offers(agent, NARRATION_EXTENSION),
            said=said,
            held=config.rejoin == "held",
            remember=remember if session.recorder is not None else None,
            courses=[course.id for course in config.courses],
            course_names=course_names,
            course_titles={course.id: course.title for course in config.courses},
            notify_context_state=session.notify_context_state,
            observe_output=session.observe_output,
            set_session_context=session.set_session_context,
        )
        session.user_aggregator.add_event_handler(
            "on_before_process_frame", narrator.on_user_aggregator_frame
        )
        session.assistant_aggregator.add_event_handler(
            "on_before_process_frame", narrator.on_assistant_frame
        )
        session.assistant_aggregator.add_event_handler(
            "on_assistant_turn_stopped", narrator.on_assistant_turn_stopped
        )
        session.llm.add_event_handler("on_before_push_frame", narrator.on_model_frame)
        for tool in LECTURE_TOOLS:
            session.llm.register_function(tool.name, narrator.handle_tool)

        async def start() -> None:
            await narrator.take_courses([])
            await narration.start()
            for agent, task_id in said:
                try:
                    await session.backend.observe(agent, task_id)
                except (
                    A2AClientError,
                    httpx.HTTPError,
                    OSError,
                    RuntimeError,
                    ValueError,
                ) as error:
                    logger.warning(f"The lecture {task_id} could not be taken up again: {error}")

        async def recover() -> None:
            await session.user_aggregator.queue_frame(
                LLMMessagesAppendFrame(
                    messages=[
                        {
                            "role": "developer",
                            "content": LEAKED_CALL_PROMPT_EN
                            if session.conversation_language == "en"
                            else LEAKED_CALL_PROMPT,
                        }
                    ],
                    run_llm=True,
                )
            )

        return SessionExtension(
            before_llm=(LectureCommands(narrator),),
            after_output=(narrator,),
            artifact_reference=narration.reference,
            task_is_spoken=narrator.owns,
            completion_ready=narrator.finished,
            attachment=narrator.attachment,
            recover=recover,
            start=start,
            close=narration.close,
            context_busy=narrator.owns_context,
            flush_task_events=narrator.flush_task_events,
            application_attachment=narrator.course_attachment,
            on_task_call=narrator.begin_task_call,
            on_task_result=narrator.complete_task_call,
        )

    guidance = Path(__file__).resolve().parents[2] / "guidance"
    return VoiceApplication(
        create_session=create_session,
        prompt=LECTURE_PROMPT if config.narration else "",
        prompt_en=LECTURE_PROMPT_EN if config.narration else "",
        character_prompt_en=LECTURE_CHARACTER_PROMPT_EN if config.narration else None,
        tools=LECTURE_TOOLS if config.narration else [],
        extensions=(NARRATION_EXTENSION,) if config.narration else (),
        character_prompt=LECTURE_CHARACTER_PROMPT if config.narration else None,
        intent_preparation_guidance=(
            (guidance / "lecture-preparation.md",) if config.narration else ()
        ),
        intent_handoff_guidance=(guidance / "lecture-handoff.md",) if config.narration else (),
    )
