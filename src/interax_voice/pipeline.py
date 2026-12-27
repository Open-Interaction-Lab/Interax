"""Per-connection voice session: the Pipecat pipeline and its worker."""

import asyncio
import itertools
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

import aiohttp
from fastapi import WebSocket
from loguru import logger
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    Frame,
    FunctionCallInProgressFrame,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    ProposedUserStartedSpeakingFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
)
from pipecat.observers.user_bot_latency_observer import LatencyBreakdown, UserBotLatencyObserver
from pipecat.pipeline.parallel_pipeline import ParallelPipeline
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.filters.identity_filter import IdentityFilter
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.processors.frameworks.rtvi import (
    RTVIFunctionCallReportLevel,
    RTVIObserverParams,
    RTVIProcessor,
    RTVIServerMessageFrame,
)
from pipecat.serializers.protobuf import ProtobufFrameSerializer
from pipecat.services.llm_service import FunctionCallParams
from pipecat.transports.base_transport import BaseTransport
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.turns.user_start import BaseUserTurnStartStrategy
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies, UserTurnStrategies
from pipecat.workers.runner import WorkerRunner
from pydantic import JsonValue

from interax_voice.application import SessionExtension, VoiceApplication, VoiceSession
from interax_voice.audio_debug import AudioCapture
from interax_voice.backend.interface import BackendInterface
from interax_voice.backend.processor import TOOLS, BackendTaskProcessor
from interax_voice.backend.renderable_html import HTML_EXTENSION, RenderableHtml
from interax_voice.backend.timeline import PROFILE, TIMELINE, NotificationTimeline
from interax_voice.backend.ui import RtviBackendBridge
from interax_voice.bailian import BailianTTSService
from interax_voice.config import (
    TURN_TUNABLE,
    TurnConfig,
    VoiceConfig,
)
from interax_voice.conversations import ConversationRecorder, new_conversation, seed_messages
from interax_voice.harness.action_tags import ActionTagProcessor
from interax_voice.harness.prompt.total_prompt import (
    AUDIO_DUPLEX_INSTRUCTIONS,
    AUDIO_DUPLEX_INSTRUCTIONS_EN,
    LANGUAGE_PROMPT,
    LANGUAGE_PROMPT_EN,
    LIVE_CHARACTER_PROMPT,
    LIVE_CHARACTER_PROMPT_EN,
    LIVE_DELEGATION_INSTRUCTIONS,
    LIVE_DELEGATION_INSTRUCTIONS_EN,
    build_system_prompt,
)
from interax_voice.jobs import Job, JobStore
from interax_voice.jobs.tools import TOOLS as JOB_TOOLS
from interax_voice.jobs.tools import JobTools
from interax_voice.jobs.ui import job_view
from interax_voice.language import LanguagePreferences
from interax_voice.live import LiveTranscriptionBridge, OpenAILiveLLMService
from interax_voice.metrics import ClientMessages
from interax_voice.recording import SessionRecording
from interax_voice.search import SEARCH_TOOL, SEARCH_TOOL_EN, WebSearch
from interax_voice.services import AudioDuplexLLMConfig, OpenAILiveLLMConfig
from interax_voice.trace import SessionTrace, TraceObserver
from interax_voice.transport import AudioSink, SendAheadWebsocketTransport
from interax_voice.tts import QwenTTSService
from interax_voice.turn import (
    ChineseCharsUserTurnStartStrategy,
    ChineseTurnStopStrategy,
)
from interax_voice.voxturn import (
    VoxTurnAnalyzer,
    VoxTurnClient,
    VoxTurnError,
    VoxTurnStopStrategy,
    VoxTurnUserTurnStartStrategy,
)
from voice_intent.config import AgentGuidance
from voice_intent.engine import VoiceIntent
from voice_intent.model import IntentModel
from voice_intent.processor import IntentContextProcessor, IntentOutputProcessor
from voice_intent.prompt import handoff_prompt
from voice_mem.config import MemoryAudio, MemoryConfig
from voice_mem.processor import MemoryRecallProcessor
from voice_mem.store import MemoryStore

AUDIO_IN_SAMPLE_RATE = 16000  # the browser client records 16 kHz mono PCM (web/src/media.ts)
# The browser player's rate (web/src/media.ts); TTS providers resample to it.
AUDIO_OUT_SAMPLE_RATE = 24000
# Bot audio may lead playback by this much; covers the 0.2-0.4 s code-server proxy stalls
# that emptied the browser buffer once per reply when audio was paced in real time (2026-10-27).
BOT_AUDIO_SEND_AHEAD_S = 0.5
# Why a session's memory audio layer is unavailable, as the page is told.
AUDIO_LAYER_FAILED = "the audio layer failed to load, see the server log"
# The browser shows delegations and searches as cards: a delegation with its goal and result,
# a search with its query only, since results stay on the server.
FUNCTION_CALL_REPORT_LEVEL = {
    "*": RTVIFunctionCallReportLevel.NONE,
    "send_message": RTVIFunctionCallReportLevel.FULL,
    "get_task": RTVIFunctionCallReportLevel.FULL,
    "cancel_task": RTVIFunctionCallReportLevel.FULL,
    "web_search": RTVIFunctionCallReportLevel.ARGUMENTS,
}
# Fixed spoken fillers would override the user's conversation language.
TOOL_FILLERS: dict[str, tuple[str, ...]] = {}


class ToolFillers(FrameProcessor):
    """Speak a short filler as soon as the LLM calls a tool, while the tool runs.

    Place it between the LLM and the TTS. The filler goes right before the end of the LLM
    response that called the tool, so the TTS speaks it as part of that response and the
    assistant aggregator commits it with it. That end waits for the calls' in-progress frames:
    the TTS would hold them behind the filler's audio, and a barge-in during it would cancel
    the calls before the aggregator had them, leaving an unsettled call in the context. One
    filler per response, for the first call whose tool has fillers; each tool's fillers rotate.
    """

    def __init__(self, fillers: dict[str, tuple[str, ...]], **kwargs: Any):
        super().__init__(**kwargs)
        self.fillers = {name: itertools.cycle(texts) for name, texts in fillers.items()}
        self.tool: str | None = None
        # Calls of the response whose in-progress frames have not passed yet.
        self.calls: set[str] = set()
        self.held_end: LLMFullResponseEndFrame | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, FunctionCallsStartedFrame) and self.tool is None:
            names = [call.function_name for call in frame.function_calls]
            self.tool = next((name for name in names if name in self.fillers), None)
            if self.tool is not None:
                self.calls = {call.tool_call_id for call in frame.function_calls}
        elif isinstance(frame, FunctionCallInProgressFrame):
            await self.push_frame(frame, direction)
            self.calls.discard(frame.tool_call_id)
            if self.held_end is not None and not self.calls:
                await self.speak_filler()
            return
        elif isinstance(frame, LLMFullResponseEndFrame) and self.tool is not None:
            self.held_end = frame
            if not self.calls:
                await self.speak_filler()
            return
        elif isinstance(frame, InterruptionFrame):
            if self.held_end is not None:
                await self.push_frame(self.held_end)
            self.tool, self.calls, self.held_end = None, set(), None
        await self.push_frame(frame, direction)

    async def speak_filler(self) -> None:
        assert self.tool is not None and self.held_end is not None
        tool, end = self.tool, self.held_end
        self.tool, self.held_end = None, None
        await self.push_frame(TTSSpeakFrame(next(self.fillers[tool])))
        await self.push_frame(end)


@dataclass(frozen=True)
class TurnSchemes:
    """The end-of-turn and barge-in schemes a session runs.

    A ``*_fallback`` layer asked for ``voxturn`` but its service was not ready at the start.
    """

    eot: str
    barge_in: str
    eot_fallback: bool = False
    barge_in_fallback: bool = False

    @classmethod
    def requested(cls, turn: TurnConfig) -> "TurnSchemes":
        return cls(eot=turn.eot, barge_in=turn.barge_in)

    @classmethod
    def model_managed(cls) -> "TurnSchemes":
        return cls(eot="model", barge_in="model")

    def describe(self) -> str:
        """One line for the session log."""
        eot = "smartturn (voxturn unavailable)" if self.eot_fallback else self.eot
        barge_in = "lexicon (voxturn unavailable)" if self.barge_in_fallback else self.barge_in
        return f"end of turn {eot}, barge-in {barge_in}"

    def message(self, turn: TurnConfig) -> dict[str, Any]:
        """The ``turn-schemes`` server message the page shows, with ``turn``'s settings."""
        settings = (
            {}
            if self.eot == "model"
            else turn.model_dump(include=set(TURN_TUNABLE) - {"eot", "barge_in"})
        )
        return {
            "type": "turn-schemes",
            "settings": settings,
            "eot": {
                "scheme": self.eot,
                "requested": "voxturn" if self.eot_fallback else self.eot,
                "fallback": self.eot_fallback,
            },
            "barge_in": {
                "scheme": self.barge_in,
                "requested": "voxturn" if self.barge_in_fallback else self.barge_in,
                "fallback": self.barge_in_fallback,
            },
        }


@dataclass
class MemoryAudioStatus:
    """The memory audio layer a session chose and what it has so far.

    ``state`` is ``off`` (not chosen), ``loading`` (text-only memory until the layer is
    loaded), ``on``, or ``unavailable`` (text-only memory; ``error`` says why, without the
    exception: the store logs that).
    """

    requested: MemoryAudio
    state: Literal["off", "loading", "on", "unavailable"]
    error: str = ""

    @classmethod
    def at_start(cls, config: MemoryConfig, memory: MemoryStore | None) -> "MemoryAudioStatus":
        requested = config.memory_audio
        if requested == "off":
            return cls(requested, "off")
        if memory is None:
            return cls(requested, "unavailable", "memory is disabled")
        if memory.audio is not None:
            return cls(requested, "on")
        if memory.audio_error:
            return cls(requested, "unavailable", AUDIO_LAYER_FAILED)
        return cls(requested, "loading")

    async def load(self, memory: MemoryStore, session: str) -> None:
        """Wait for the shared audio layer and record whether this session got it."""
        if await memory.ensure_audio() is None:
            self.state, self.error = "unavailable", AUDIO_LAYER_FAILED
        else:
            self.state = "on"
        logger.info(f"Memory audio for session {session}: {self.describe()}")

    def describe(self) -> str:
        """One line for the session log."""
        if self.state == "unavailable":
            return f"{self.requested} unavailable, text only ({self.error})"
        if self.state == "loading":
            return f"{self.requested}, text only until the audio layer is loaded"
        return self.requested

    def message(self) -> dict[str, Any]:
        """The ``memory_audio`` part of the ``turn-schemes`` server message."""
        return {
            "requested": self.requested,
            "effective": self.requested if self.state == "on" else "off",
            "state": self.state,
            "error": self.error,
        }


async def resolve_turn_schemes(turn: TurnConfig) -> TurnSchemes:
    """The configured schemes, with a ``voxturn`` layer moved to its old scheme when the
    VoxTurn service does not answer its health check."""
    if "voxturn" not in (turn.eot, turn.barge_in):
        return TurnSchemes.requested(turn)
    client = VoxTurnClient(turn.voxturn_url, turn.voxturn_timeout_s)
    try:
        await asyncio.to_thread(client.health)
    except VoxTurnError as e:
        logger.warning(f"VoxTurn service unavailable, its layers use the old schemes: {e}")
        return TurnSchemes(
            eot="smartturn",
            barge_in="lexicon",
            eot_fallback=turn.eot == "voxturn",
            barge_in_fallback=turn.barge_in == "voxturn",
        )
    return TurnSchemes.requested(turn)


def create_stop_strategy(
    turn: TurnConfig, scheme: str | None = None, trace: SessionTrace | None = None
) -> ChineseTurnStopStrategy:
    """Build the end-of-turn strategy for ``scheme`` (default ``turn.eot``) from ``[turn]``."""
    scheme = scheme or turn.eot
    if scheme == "voxturn":
        voxturn = VoxTurnAnalyzer(
            client=VoxTurnClient(turn.voxturn_url, turn.voxturn_timeout_s, trace),
            threshold=turn.voxturn_eot_threshold,
            params=SmartTurnParams(stop_secs=turn.voxturn_incomplete_timeout_s),
        )
        return VoxTurnStopStrategy(
            turn_analyzer=voxturn,
            speculative_reply=turn.speculative_reply,
            recheck=voxturn.recheck,
            recheck_s=turn.voxturn_recheck_s,
            # Kept for verdicts its analyzer leaves to SmartTurn.
            question_min_score=turn.question_min_score,
            lexical_hold_min_score=turn.lexical_hold_min_score,
            trace=trace,
        )
    return ChineseTurnStopStrategy(
        turn_analyzer=LocalSmartTurnAnalyzerV3(
            params=SmartTurnParams(stop_secs=turn.incomplete_timeout_s)
        ),
        speculative_reply=turn.speculative_reply,
        question_min_score=turn.question_min_score,
        lexical_hold_min_score=turn.lexical_hold_min_score,
        trace=trace,
    )


def create_start_strategies(
    turn: TurnConfig, scheme: str | None = None, trace: SessionTrace | None = None
) -> list[BaseUserTurnStartStrategy] | None:
    """The barge-in gate for ``scheme`` (default ``turn.barge_in``); None: plain VAD barge-in."""
    scheme = scheme or turn.barge_in
    if scheme == "voxturn":
        return [
            VoxTurnUserTurnStartStrategy(
                client=VoxTurnClient(turn.voxturn_url, turn.voxturn_timeout_s, trace),
                threshold=turn.voxturn_barge_threshold,
                consecutive=turn.voxturn_barge_consecutive,
                interval_s=turn.voxturn_barge_interval_s,
                min_chars=turn.interrupt_min_chars,
                trace=trace,
            )
        ]
    # The character gate replaces both default start strategies; 0 keeps plain VAD barge-in.
    if turn.interrupt_min_chars > 0:
        return [ChineseCharsUserTurnStartStrategy(min_chars=turn.interrupt_min_chars, trace=trace)]
    return None


class VoicePipeline(Pipeline):
    def __init__(
        self,
        processors: Sequence[FrameProcessor],
        prepare_guidance: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        super().__init__(processors)
        self._prepare_guidance = prepare_guidance

    async def setup(self, setup: FrameProcessorSetup) -> None:
        # Realtime providers send their instructions when their connection opens.
        if self._prepare_guidance is not None:
            await self._prepare_guidance()
        await super().setup(setup)


def create_pipeline(
    config: VoiceConfig,
    transport: BaseTransport,
    http: aiohttp.ClientSession,
    session: str,
    memory: MemoryStore | None = None,
    recorder: ConversationRecorder | None = None,
    schemes: TurnSchemes | None = None,
    trace: SessionTrace | None = None,
    application: VoiceApplication | None = None,
    conversation_language: Literal["en", "zh"] = "en",
) -> Pipeline:
    """Build the session pipeline around ``transport``; ``http`` carries web search requests.

    ``session`` names the session in its per-session log lines. With ``memory``, each user
    turn is answered with recalled memory and written back once the reply ends. With
    ``recorder``, the context starts with the conversation's recent turns, delegations go to
    the selected A2A Context and every finished turn is saved to it. ``schemes`` defaults to the
    configured turn schemes, unchecked (see :func:`resolve_turn_schemes`). ``trace`` collects
    the session's trace events; without it they are kept unseen. ``conversation_language``
    sets the language for replies and synthesis independently of ASR.
    """
    schemes = schemes or (
        TurnSchemes.model_managed()
        if isinstance(config.llm, AudioDuplexLLMConfig)
        else TurnSchemes.requested(config.turn)
    )
    trace = trace or SessionTrace()
    search_key = config.search.resolve_key(config.llm) if config.search.enabled else None
    if search_key is None:
        reason = "disabled" if not config.search.enabled else "no API key"
        logger.info(f"Web search off for session {session}: {reason}")
    preferences = LanguagePreferences(conversation_language)
    english = preferences.language == "en"
    application_prompt = ""
    character_prompt = None
    if application is not None:
        application_prompt = (
            application.prompt_en
            if english and application.prompt_en is not None
            else application.prompt
        )
        character_prompt = (
            application.character_prompt_en
            if english and application.character_prompt_en is not None
            else application.character_prompt
        )
    if isinstance(config.llm, OpenAILiveLLMConfig):
        character = LIVE_CHARACTER_PROMPT_EN if english else LIVE_CHARACTER_PROMPT
        if character_prompt is not None:
            character = character_prompt.strip() + "\n\n"
        delegation = LIVE_DELEGATION_INSTRUCTIONS_EN if english else LIVE_DELEGATION_INSTRUCTIONS
        prompt = "\n\n".join((character, delegation))
        if application_prompt:
            prompt = f"{prompt}\n\n{application_prompt}"
        prompt = f"{prompt}\n\n{LANGUAGE_PROMPT_EN if english else LANGUAGE_PROMPT}"
    else:
        duplex = isinstance(config.llm, AudioDuplexLLMConfig)
        prompt = build_system_prompt(
            language=preferences.language,
            search_enabled=search_key is not None,
            action_tags_enabled=not duplex,
            application_prompt=application_prompt,
            character_prompt=character_prompt,
        )
        if duplex:
            instructions = AUDIO_DUPLEX_INSTRUCTIONS_EN if english else AUDIO_DUPLEX_INSTRUCTIONS
            prompt = f"{prompt}\n\n{instructions}"
    intent_config = config.intent
    application_guidance = (
        AgentGuidance(
            preparation=list(application.intent_preparation_guidance),
            handoff=list(application.intent_handoff_guidance),
        )
        if intent_config.enabled
        and application is not None
        and (application.intent_preparation_guidance or application.intent_handoff_guidance)
        else None
    )
    if intent_config.enabled and application_guidance is None:
        prompt = f"{prompt}\n\n{handoff_prompt(intent_config, preferences.language)}"
    # Without a recorder the session is an empty conversation that is not saved.
    conversation = recorder.conversation if recorder is not None else new_conversation()
    history = seed_messages(conversation.turns, config.conversation.seed_turns)
    llm = config.llm.build(f"{prompt}\n\n{preferences.instruction}")
    if isinstance(llm, OpenAILiveLLMService):
        llm.set_initial_history(history)

    async def emit_job(job: Job) -> None:
        await backend_tasks.push_frame(
            RTVIServerMessageFrame(data={"type": "job_updated", "job": job_view(job)})
        )

    if recorder is not None:
        jobs = recorder.jobs
        unsubscribe_jobs: Callable[[], None] | None = jobs.add_listener(emit_job)
    else:
        jobs = JobStore(conversation.jobs, on_change=emit_job)
        unsubscribe_jobs = None
    job_tools = JobTools(jobs)
    context = LLMContext(
        messages=history,
        tools=ToolsSchema(
            standard_tools=[
                *TOOLS,
                *JOB_TOOLS,
                *([SEARCH_TOOL_EN if english else SEARCH_TOOL] if search_key else []),
                *(application.tools if application is not None else []),
            ]
        ),
    )
    stt = None
    if isinstance(llm, OpenAILiveLLMService):
        llm.set_context(context)
    if isinstance(config.llm, AudioDuplexLLMConfig):
        if isinstance(config.llm, OpenAILiveLLMConfig):
            user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
                context,
                user_params=LLMUserAggregatorParams(
                    user_turn_strategies=ExternalUserTurnStrategies(enable_interruptions=False)
                ),
            )
        else:
            user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)
        recognition = []
        if isinstance(llm, OpenAILiveLLMService) and llm.use_external_asr:
            stt = config.asr.build(preferences.language)
            recognition = [
                ParallelPipeline(
                    [IdentityFilter()],
                    [
                        VADProcessor(
                            vad_analyzer=SileroVADAnalyzer(
                                params=VADParams(
                                    start_secs=config.turn.vad_start_secs,
                                    stop_secs=config.turn.vad_stop_secs,
                                )
                            )
                        ),
                        stt,
                        LiveTranscriptionBridge(),
                    ],
                )
            ]
    else:
        stt = config.asr.build(preferences.language)
        user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(
                    start=create_start_strategies(config.turn, schemes.barge_in, trace),
                    stop=[create_stop_strategy(config.turn, schemes.eot, trace)],
                )
            ),
        )
        recognition = [
            VADProcessor(
                vad_analyzer=SileroVADAnalyzer(
                    params=VADParams(
                        start_secs=config.turn.vad_start_secs, stop_secs=config.turn.vad_stop_secs
                    )
                )
            ),
            stt,
        ]

    backend = BackendInterface(
        config=config.a2a,
        extensions=(
            PROFILE,
            TIMELINE,
            HTML_EXTENSION,
            *(application.extensions if application else ()),
        ),
    )
    timeline = NotificationTimeline(backend)
    html = RenderableHtml(backend)
    tts = config.tts.build()

    async def emit_application(event: dict[str, JsonValue]) -> None:
        await backend_tasks.push_frame(RTVIServerMessageFrame(data=event))

    intent: VoiceIntent | None = None

    async def delegate(
        params: FunctionCallParams,
        *,
        metadata: Mapping[str, Any] | None = None,
        application_origin: bool = False,
    ) -> None:
        if not application_origin and await backend_tasks.reject_clarification_tool(params):
            return
        call = (
            partial(
                backend_tasks.handle_tool,
                params,
                metadata=metadata,
                application_origin=True,
            )
            if application_origin
            else partial(backend_tasks.handle_tool, params)
        )
        if intent is not None:
            await intent.main_operation(
                params.function_name,
                params.arguments,
                call,
                operation_id=params.tool_call_id,
            )
        else:
            await call()

    def observe_output(text: str) -> None:
        if intent is not None:
            intent.observe_output(text)

    def set_session_context(key: str, text: str | None) -> None:
        if intent is not None:
            intent.set_session_context(key, text)

    def notify_context_state(agent: str, context_id: str) -> None:
        if intent is not None:
            intent.notify_context_state(agent, context_id)

    def application_context(key: tuple[str, str]) -> str | None:
        view = backend_tasks.views.get(key)
        return view.task.get("contextId") if view is not None else None

    extension = (
        application.create_session(
            VoiceSession(
                backend=backend,
                conversation_language=preferences.language,
                llm=llm,
                tts=tts,
                user_aggregator=user_aggregator,
                assistant_aggregator=assistant_aggregator,
                recorder=recorder,
                emit=emit_application,
                delegate=partial(delegate, application_origin=True),
                context_of=application_context,
                observe_output=observe_output,
                set_session_context=set_session_context,
                notify_context_state=notify_context_state,
            )
        )
        if application is not None
        else SessionExtension()
    )
    control_prefixes = tuple(f"<{tool.name}" for tool in application.tools) if application else ()
    action_processing: list[FrameProcessor] = []
    if not isinstance(config.llm, AudioDuplexLLMConfig):
        action_processing.append(
            ActionTagProcessor(
                recover=extension.recover,
                conversation_language=lambda: preferences.language,
                control_prefixes=control_prefixes,
            )
        )
    backend_tasks = BackendTaskProcessor(
        conversation_language=preferences.language,
        backend=backend,
        timeline=timeline,
        html=html,
        artifact_reference=extension.artifact_reference,
        control_prefixes=control_prefixes,
        user_start_frame=(
            ProposedUserStartedSpeakingFrame
            if isinstance(llm, OpenAILiveLLMService)
            else UserStartedSpeakingFrame
        ),
        task_is_spoken=extension.task_is_spoken,
        completion_ready=extension.completion_ready,
        user_aggregator=user_aggregator,
        context=context,
        trace=trace,
        local_work=jobs.local_work,
        acknowledge_local=jobs.acknowledge,
        attachment=extension.attachment,
        flush_task_events=extension.flush_task_events,
        application_attachment=extension.application_attachment,
        on_task_call=extension.on_task_call,
        on_task_result=extension.on_task_result,
    )

    intent_model = (
        IntentModel(intent_config, language=preferences.language, trace=trace)
        if intent_config.enabled
        else None
    )
    intent = (
        VoiceIntent(
            intent_config,
            conversation_language=preferences.language,
            backend=BackendInterface(
                config=config.a2a,
                extensions=(
                    PROFILE,
                    TIMELINE,
                    HTML_EXTENSION,
                    *(application.extensions if application else ()),
                ),
                contexts=[],
            ),
            main_backend=backend,
            decide=intent_model,
            configure_agents=intent_model.set_agents,
            artifact_reference=extension.artifact_reference,
            context_busy=extension.context_busy,
            trace=trace,
        )
        if intent_model is not None
        else None
    )

    async def prepare_guidance() -> None:
        assert application is not None and application_guidance is not None
        assert intent_model is not None
        guidance = dict(intent_config.agent_guidance)
        if application.extensions:
            await backend.describe()
        for name in config.a2a.agents:
            if application.extensions and not any(
                backend.offers(name, extension) for extension in application.extensions
            ):
                continue
            configured = guidance.get(name, AgentGuidance())
            fields = configured.model_fields_set
            guidance[name] = AgentGuidance(
                preparation=(
                    configured.preparation
                    if "preparation" in fields
                    else application_guidance.preparation
                ),
                handoff=(
                    configured.handoff if "handoff" in fields else application_guidance.handoff
                ),
            )
        effective = intent_config.model_copy(update={"agent_guidance": guidance})
        llm.append_system_instruction(handoff_prompt(effective, preferences.language))
        intent_model.set_agent_guidance(guidance)

    intent_context = (
        [
            IntentContextProcessor(
                intent,
                user_aggregator=user_aggregator,
                context=context,
                live=llm if isinstance(llm, OpenAILiveLLMService) else None,
            )
        ]
        if intent is not None
        else []
    )

    intent_output = [IntentOutputProcessor(intent)] if intent is not None else []

    async def emit_backend_ui(event: dict[str, Any]) -> None:
        await backend_tasks.push_frame(RTVIServerMessageFrame(data=event))

    if intent is not None:
        intent.set_emitter(emit_backend_ui)
        for message in history:
            if isinstance(message, dict) and message.get("role") in {"user", "assistant"}:
                content = message.get("content")
                if isinstance(content, str):
                    intent.turn(str(message["role"]), content)

    backend_ui = RtviBackendBridge(
        backend,
        html=html,
        emit=emit_backend_ui,
        separate_extensions=application.extensions if application else (),
    )

    @backend_tasks.event_handler("on_ready")
    async def start_backend_consumers(processor: BackendTaskProcessor) -> None:
        if isinstance(llm, OpenAILiveLLMService):
            agents = await backend.describe()
            await llm.append_new_context(
                [
                    {
                        "role": "user",
                        "content": "Registered A2A agent capabilities: "
                        + json.dumps(agents, ensure_ascii=False),
                    }
                ]
            )
        await timeline.start()
        await html.start()
        await backend_ui.start()
        if intent is not None:
            await intent.start()
        if extension.start is not None:
            await extension.start()

    @backend_tasks.event_handler("on_closed")
    async def close_backend_consumers(processor: BackendTaskProcessor) -> None:
        if unsubscribe_jobs is not None:
            unsubscribe_jobs()
        if intent is not None:
            await intent.close()
        if intent_model is not None:
            await intent_model.close()
        await job_tools.close()
        await backend_ui.close()
        if extension.close is not None:
            await extension.close()
        await html.close()
        await timeline.close()
        await backend.close()

    assistant_aggregator.add_event_handler(
        "on_assistant_turn_stopped", backend_tasks.on_assistant_turn_stopped
    )
    llm.add_event_handler("on_before_push_frame", backend_tasks.on_llm_frame)
    if isinstance(tts, QwenTTSService):
        tts.trace = trace
    if isinstance(tts, (QwenTTSService, BailianTTSService)):
        tts.language_provider = lambda: preferences.language
    if recorder is not None:
        recorder.attach(user_aggregator, assistant_aggregator, backend_tasks)
    # A2A tool callbacks return the immediate acceptance or query result.
    for tool in TOOLS:
        llm.register_function(
            tool.name,
            delegate,
            cancel_on_interruption=False if isinstance(llm, OpenAILiveLLMService) else None,
        )
    for tool in JOB_TOOLS:
        llm.register_function(tool.name, job_tools.handle)
    if search_key is not None:
        search = WebSearch(
            config.search, search_key, http, user_aggregator, trace, language=preferences.language
        )
        llm.register_function("web_search", search.handle)
    memory_stage = (
        [
            MemoryRecallProcessor(
                memory,
                user_aggregator,
                assistant_aggregator,
                session=session,
                timeout_s=config.memory.recall_timeout_s,
                trace=trace,
                emotion=config.memory.emotion,
                voiceprint=config.memory.voiceprint,
            )
        ]
        if memory is not None
        else []
    )

    pipeline = VoicePipeline(
        [
            transport.input(),
            ClientMessages(session=session, trace=trace),
            *recognition,
            user_aggregator,
            *memory_stage,
            *extension.before_llm,
            *intent_context,
            llm,
            *intent_output,
            *action_processing,
            ToolFillers(TOOL_FILLERS),
            tts,
            transport.output(),
            *extension.after_output,
            backend_tasks,
            assistant_aggregator,
        ],
        prepare_guidance=prepare_guidance if application_guidance is not None else None,
    )

    pipeline.add_event_handler("on_before_process_frame", backend_tasks.on_pipeline_frame)
    return pipeline


async def log_latency_breakdown(
    observer: UserBotLatencyObserver, breakdown: LatencyBreakdown, *, session: str
) -> None:
    """Log one line splitting a turn's user silence to bot speech into named stages."""
    if not breakdown.contributions:
        return
    stages = ", ".join(
        f"{c.label} {c.duration_secs * 1000:.0f}ms [{c.owner}]" for c in breakdown.contributions
    )
    logger.info(
        f"Turn latency in session {session}: {stages}; total {breakdown.total_secs * 1000:.0f}ms"
    )


def create_worker(
    config: VoiceConfig,
    transport: BaseTransport,
    http: aiohttp.ClientSession,
    session: str,
    memory: MemoryStore | None = None,
    recorder: ConversationRecorder | None = None,
    schemes: TurnSchemes | None = None,
    trace: SessionTrace | None = None,
    recording: SessionRecording | None = None,
    application: VoiceApplication | None = None,
    conversation_language: Literal["en", "zh"] = "en",
) -> PipelineWorker:
    """Wrap the session pipeline in a worker that logs metrics and per-turn latency.

    The worker adds the RTVI processor and observer, so transcripts, bot output, errors,
    server messages and ``send_message`` calls reach the ``@pipecat-ai/client-js`` client.
    Once the client is ready it is told the session's turn schemes, memory audio layer and
    recording state, and told again when a layer that was still loading is ready or has
    failed, or when the recording fails. A :class:`TraceObserver` records the frames' trace
    events in ``trace``. With ``recording``, the microphone audio goes to it, and so do the
    effective settings, again once the memory audio layer has loaded.
    """
    schemes = schemes or (
        TurnSchemes.model_managed()
        if isinstance(config.llm, AudioDuplexLLMConfig)
        else TurnSchemes.requested(config.turn)
    )
    trace = trace or SessionTrace()
    memory_audio = MemoryAudioStatus.at_start(config.memory, memory)
    logger.info(f"Memory audio for session {session}: {memory_audio.describe()}")
    loading = (
        asyncio.ensure_future(memory_audio.load(memory, session))
        if memory is not None and memory_audio.state == "loading"
        else None
    )
    latency_observer = UserBotLatencyObserver()
    latency_observer.add_event_handler(
        "on_latency_breakdown", partial(log_latency_breakdown, session=session)
    )
    worker = PipelineWorker(
        create_pipeline(
            config,
            transport,
            http,
            session,
            memory,
            recorder,
            schemes,
            trace,
            application,
            conversation_language,
        ),
        params=PipelineParams(
            audio_in_sample_rate=AUDIO_IN_SAMPLE_RATE,
            audio_out_sample_rate=AUDIO_OUT_SAMPLE_RATE,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[
            latency_observer,
            TraceObserver(trace, recording.user if recording is not None else None),
        ],
        rtvi_observer_params=RTVIObserverParams(
            function_call_report_level=FUNCTION_CALL_REPORT_LEVEL
        ),
        # Delegations run for minutes without speech; the session ends when the client leaves.
        idle_timeout_secs=None,
    )

    def settings() -> dict[str, Any]:
        """The ``turn-schemes`` server message: everything in effect for this session."""
        recorded = recording is not None and not recording.error
        record = {
            "requested": config.recording.record,
            "effective": "on" if recorded else "off",
            "error": recording.error if recording is not None else "",
        }
        return {
            **schemes.message(config.turn),
            "memory_audio": memory_audio.message(),
            "record": record,
        }

    async def send_settings() -> None:
        await worker.queue_frame(RTVIServerMessageFrame(data=settings()))

    if recording is not None:
        loop = asyncio.get_running_loop()

        def write_meta(*_: Any) -> None:
            recording.write_meta({k: v for k, v in settings().items() if k != "type"})

        def report_failure() -> None:
            asyncio.run_coroutine_threadsafe(send_settings(), loop)

        write_meta()
        if loading is not None:
            loading.add_done_callback(write_meta)
        recording.on_error = report_failure

    @worker.rtvi.event_handler("on_client_ready")
    async def on_client_ready(rtvi: RTVIProcessor):
        if isinstance(config.llm, OpenAILiveLLMConfig):
            await worker.queue_frame(RTVIServerMessageFrame(data={"type": "live_output_stream"}))
        await send_settings()
        if recorder is not None:
            for job in recorder.conversation.jobs:
                await worker.queue_frame(
                    RTVIServerMessageFrame(data={"type": "job_updated", "job": job_view(job)})
                )
        if loading is not None and not loading.done():
            await loading
            await send_settings()

    return worker


async def run_session(
    websocket: WebSocket,
    config: VoiceConfig,
    http: aiohttp.ClientSession,
    memory: MemoryStore | None = None,
    recorder: ConversationRecorder | None = None,
    capture: AudioCapture | None = None,
    application: VoiceApplication | None = None,
    conversation_language: Literal["en", "zh"] = "en",
) -> None:
    """Run one voice session on an accepted WebSocket until the client disconnects.

    With ``recorder``, the session continues and saves that conversation; with ``capture``,
    the bot audio sent to the client is recorded for playback diagnosis. With
    ``config.recording.enabled``, the session is recorded under ``config.recording.dir``.
    """
    # The client address the server logs at connect and end, so the lines can be matched.
    client = websocket.client
    session = f"{client.host}:{client.port}" if client else "unknown"
    recording = (
        SessionRecording(
            Path(config.recording.dir),
            session,
            recorder.conversation.id if recorder is not None else None,
            user_sample_rate=AUDIO_IN_SAMPLE_RATE,
            bot_sample_rate=AUDIO_OUT_SAMPLE_RATE,
        )
        if config.recording.enabled
        else None
    )
    audio_sinks: list[AudioSink] = [capture] if capture is not None else []
    if recording is not None:
        logger.info(f"Recording session {session} into {recording.directory}")
        audio_sinks.append(recording.bot)
    try:
        transport = SendAheadWebsocketTransport(
            websocket=websocket,
            params=FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                add_wav_header=False,
                serializer=ProtobufFrameSerializer(),
            ),
            max_ahead_s=BOT_AUDIO_SEND_AHEAD_S,
            audio_sinks=audio_sinks,
        )
        if isinstance(config.llm, AudioDuplexLLMConfig):
            schemes = TurnSchemes.model_managed()
        else:
            schemes = await resolve_turn_schemes(config.turn)
        logger.info(f"Turn schemes for session {session}: {schemes.describe()}")
        trace = SessionTrace(sink=recording.event if recording is not None else None)
        worker = create_worker(
            config,
            transport,
            http,
            session,
            memory,
            recorder,
            schemes,
            trace,
            recording,
            application,
            conversation_language,
        )
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)

        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            await runner.cancel()

        await runner.run()
    finally:
        if recording is not None:
            await recording.close()
