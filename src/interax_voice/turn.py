"""User turn strategies for Chinese speech: barge-in gating and end-of-turn detection."""

import asyncio
import math
import re
import time
from typing import ClassVar, Literal

from loguru import logger
from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EagerEndOfTurnCancelFrame,
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import MetricsData, TurnMetricsData
from pipecat.turns.types import ProcessFrameResult, UserTurnSpeculation
from pipecat.turns.user_start.base_user_turn_start_strategy import BaseUserTurnStartStrategy
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy

from interax_voice.trace import SessionTrace

CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
LATIN_WORD_RE = re.compile(r"[A-Za-z0-9]+")
FILLER_CHARS_TABLE = str.maketrans("", "", "嗯啊哦噢呃额")

# Barge-in lexicon, applied only while the bot speaks. Backchannel words repeat and combine
# freely; fillers are stripped first, with a wider set than the character count uses.
BACKCHANNEL_FILLER_TABLE = str.maketrans("", "", "嗯啊哦噢呃额哎哇哈呀呢嘛吧啦嘞")
BACKCHANNEL_UNITS = (
    "对", "好", "是", "行", "懂", "好的", "好嘞", "是的", "对的", "是了", "没错", "不错", "可以",
    "行的", "就行", "明白", "明白了", "知道", "知道了", "懂了", "都懂", "了解", "理解",
    "收到", "这样", "这样子", "是这样", "是这样子", "如此", "原来如此", "原来是这样", "确实",
    "确实是", "也是", "倒也是", "真的", "当然", "当然了", "肯定", "绝对", "没问题", "有道理",
    "在理", "就是", "可不是", "那倒是", "这倒是", "这倒也是", "挺好", "挺好的", "很好", "很对",
    "继续", "继续说", "继续讲", "赞同", "认同", "同意",
    *(
        f"{subject}{verb}得{adverb}{praise}{ending}"
        for subject in ("", "你")
        for verb in "说讲"
        for adverb in ("", "太", "真", "很", "挺")
        for praise in ("对", "好", "棒", "不错", "没错", "在理")
        for ending in ("", "了")
    ),
)  # fmt: skip
BACKCHANNEL_WORDS = frozenset(
    lead + unit for lead in ("", "那", "我") for unit in BACKCHANNEL_UNITS
)
# Starts of a backchannel word, as in 原来 for 原来如此.
BACKCHANNEL_PREFIXES = frozenset(w[:i] for w in BACKCHANNEL_WORDS for i in range(1, len(w)))
BACKCHANNEL_WORD_MAX_CHARS = max(map(len, BACKCHANNEL_WORDS))
ENGLISH_CONTROL = re.compile(
    r"\s*(?:pause|stop|skip|repeat|resume|continue|next|previous|back)[.!。！,，\s]*", re.I
)
STOP_WORD_RE = re.compile(
    "停|停下|停一下|暂停|等一下|等一等|等等|稍等|不|不对|不是|不要|不用|不行|别说了|别讲了"
    "|别说话|别出声|打住|住口|住嘴|闭嘴|安静|换一个|换个|算了|够了"
)
# Words that steer what the bot is showing or saying. Said over the bot they
# are short and flat, and an acoustic judge takes them for a backchannel: the page is not
# turned and the speaker has to say it again.
STEERING_RE = re.compile(
    "下一[页步个]|上一[页步个]|第[零一二两三四五六七八九十百0-9]+页|最后一页|第一页"
    "|[翻跳回退][到回过]|往[前后回]翻|[再重][讲说放来]一[遍次]|重新?讲|重放"
)

# Lexical end-of-turn rules.
CJK_GAP_RE = re.compile(r"(?<=[\u4e00-\u9fff])[\s，,、]+(?=[\u4e00-\u9fff])")
# Trailing punctuation and modal particles; 吗 and 呢 stay since they close a question.
TRAILING_RE = re.compile(r"[\s，。！？、,.!?…；;：:~～啊呀吧嘛哦噢呃嗯额]+$")
UNFINISHED_ENDING_RE = re.compile(
    # Conjunctions and question leads.
    r"(?:然后|但是|可是|不过|因为|所以|而且|并且|或者|还是|如果|要是|虽然|比如|其实|关于|至于"
    r"|还有|以及|接着|就是)$"
    # A demonstrative on its own or after a filler, as in 嗯那个 or 因为这个; 选这个 is complete.
    r"|(?:^|[^\u4e00-\u9fff]|[嗯啊哦噢呃额])(?:因为|比如|关于|至于)?(?:那个|这个|这种)$"
    # Verbs that take a complement after a subject, as in 我想; a bare 要 answers a question.
    r"|(?:我|你|他|她|我们|你们|他们)(?:经常|总是|有时候|有时|偶尔|就|也|还)?"
    r"(?:觉得|感觉|认为|想说|想要|想|要|打算|准备|希望|需要|就)$"
    # Prefaces such as 我想问一下 / 跟你 / 我有个问题.
    r"|(?:想|要|准备)(?:问|说|讲|确认|了解|请教|补充|告诉)(?:你|我)?(?:一下|一件事|一个问题|个问题)?$"
    r"|(?:先|再)?(?:跟|给|对|向)(?:我|你|他|她|我们|他们)$"
    r"|(?:我)?(?:有|还有)(?:一个|个)(?:问题|事情|事)$"
    r"|\b(?:i (?:just|think|feel|want to)|because|and then|but|if)$",
    re.IGNORECASE,
)
# Complete phrases that end like an unfinished clause.
FINISHED_ENDING_RE = re.compile(
    r"(?:这么|这样|如此)(?:觉得|认为|想)$|(?:怎么|如何|怎样)想$"
    r"|(?:梦想|理想|感想|猜想|着想|将就|成就|迁就|造就|重要|主要)$"
    r"|不(?:想|要|觉得|认为|打算|准备|需要)$|^(?:那)?你(?:觉得|认为)$|(?:也|都)要$"
)
# Silence after the final transcript before a lexically complete turn ends despite SmartTurn.
LEXICAL_COMPLETE_HOLD_S = 0.7
# Extra wait for a turn SmartTurn calls complete that ends in an unfinished clause.
LEXICAL_UNFINISHED_EXTRA_S = 1.2
# A question closes with a question mark or a modal particle; the ASR may add a full stop.
QUESTION_ENDING_RE = re.compile(r"(?:[？?]|[吗呢吧嘛呗])[\s。]*$")
BARE_SUBJECTS = {"我", "你", "他", "她", "我们", "你们", "他们", "我是说", "我的意思是"}
# Ignored when comparing a speculated turn text with the final one.
SPECULATION_IGNORED_RE = re.compile(r"[\W_嗯啊哦噢呃额呀吧嘛]+")
Decision = Literal["end", "end_on_recheck", "wait_cap", "question_end", "hold"]


def classify_barge_in(text: str, *, min_chars: int, interim: bool) -> tuple[bool, str]:
    """Whether a transcript heard while the bot speaks interrupts it, and the rule that decided.

    The first matching rule wins: a backchannel does not interrupt; an interim that may still
    become one waits, even the stop word 不 (for 不错); a stop word interrupts; otherwise
    ``min_chars`` counted characters do.
    """
    spoken = "".join(CJK_CHAR_RE.findall(text))
    num_latin_words = len(LATIN_WORD_RE.findall(text))
    core = spoken.translate(BACKCHANNEL_FILLER_TABLE)
    if not num_latin_words:
        # splits[i]: core[:i] is a sequence of backchannel words.
        splits = [True] + [False] * len(core)
        for end in range(1, len(core) + 1):
            splits[end] = any(
                splits[start] and core[start:end] in BACKCHANNEL_WORDS
                for start in range(max(0, end - BACKCHANNEL_WORD_MAX_CHARS), end)
            )
        if splits[-1]:
            return False, "backchannel"
        if interim and any(
            splits[start] and core[start:] in BACKCHANNEL_PREFIXES
            for start in range(max(0, len(core) - BACKCHANNEL_WORD_MAX_CHARS), len(core))
        ):
            return False, "backchannel prefix"
    if STOP_WORD_RE.search(spoken) or (not interim and ENGLISH_CONTROL.fullmatch(text)):
        return True, "stop word"
    num_chars = len(spoken.translate(FILLER_CHARS_TABLE)) + num_latin_words
    return num_chars >= min_chars, f"chars {num_chars} (min {min_chars})"


def is_unfinished(text: str) -> bool:
    """Whether ``text`` ends in a clause the speaker has not finished, such as 然后 or 我想.

    Trailing punctuation is ignored, since the ASR closes every segment with a full stop.
    """
    tail = TRAILING_RE.sub("", CJK_GAP_RE.sub("", text))
    if not tail or FINISHED_ENDING_RE.search(tail):
        return False
    return tail in BARE_SUBJECTS or bool(UNFINISHED_ENDING_RE.search(tail))


def ends_as_question(text: str) -> bool:
    """Whether ``text`` ends like a question: ？ or 吗/呢/吧/嘛/呗, ignoring a trailing 。."""
    return bool(QUESTION_ENDING_RE.search(text))


class ChineseCharsUserTurnStartStrategy(BaseUserTurnStartStrategy):
    """Start the user turn on VAD while the bot is idle, on enough spoken characters otherwise.

    While the bot is idle this behaves like Pipecat's default start strategies: a
    VAD speech start or any transcription starts the turn. While the bot speaks,
    VAD is ignored and each interim or final transcription is judged on its own by
    :func:`classify_barge_in`: a backchannel such as 好的 or 原来如此 never starts
    the turn, nor does an interim that may still become one, so an interim 不
    waits for 不错; a stop word such as 停 or 等一下 starts it at once, whatever
    ``min_chars`` is; anything else needs ``min_chars`` counted
    characters, where CJK ideographs count one each, a Latin/digit run counts as
    one word, and punctuation, whitespace and the fillers 嗯啊哦噢呃额 do not
    count. A transcription that does not start the turn (a backchannel or echo)
    resets the user aggregation so it does not leak into the next turn.

    An utterance that began while the bot spoke keeps the bot-speaking rules until
    its first final transcript after the VAD stop, even if the bot stops first: a
    backchannel finalized just after the bot finished does not start a turn. The
    bot starting to speak again or a user turn starting also releases it.

    Each such utterance's decision is logged once at INFO and recorded in ``trace``, without the
    text: the interrupting transcript, or the backchannel final after the VAD stop, with the
    time since the VAD start.

    It replaces both default start strategies, so list it alone::

        UserTurnStrategies(start=[ChineseCharsUserTurnStartStrategy(min_chars=2)])

    Listing ``VADUserTurnStartStrategy`` or ``TranscriptionUserTurnStartStrategy``
    next to it would let them start the turn while the bot speaks and bypass the
    gate. To keep plain VAD barge-in, use ``default_user_turn_start_strategies()``
    instead of this strategy.
    """

    def __init__(self, *, min_chars: int = 2, trace: SessionTrace | None = None, **kwargs):
        """Initialize the strategy.

        Args:
            min_chars: Counted characters a transcription needs to interrupt the bot.
            trace: The session's trace, which gets each decision.
            **kwargs: Additional arguments passed to the parent.
        """
        super().__init__(**kwargs)
        if min_chars < 1:
            raise ValueError(f"min_chars must be at least 1, got {min_chars}")
        self._min_chars = min_chars
        self._trace = trace or SessionTrace()
        self._bot_speaking = False
        self._user_turn = False
        # The current utterance began while the bot spoke; its VAD stop has been seen.
        self._started_busy = False
        self._utterance_stopped = False
        # When the VAD heard the current utterance start while the bot spoke.
        self._busy_onset: float | None = None

    def barge_in_scheme(self) -> tuple[str, bool]:
        """The barge-in scheme that judged the utterance, and whether it fell back to lexicon."""
        return "lexicon", False

    def report_barge_in(
        self,
        decision: str,
        detail: str,
        *,
        rule: str,
        text: str,
        state: str | None = None,
        p_interrupt: float | None = None,
        num_calls: int | None = None,
    ):
        """Log one utterance's barge-in decision at INFO and trace it; ``text``, the transcript
        it was judged on, goes only in the event's content.

        ``rule`` names the rule that decided (see ``TRACK_KINDS``); VoxTurn decisions add the
        state, P(interrupt) and call count. An interruption belongs to the turn it opens, which
        the trace observer numbers next once the user turn starts.
        """
        onset = self._busy_onset
        elapsed_ms = None if onset is None else (time.monotonic() - onset) * 1000
        elapsed = "n/a" if elapsed_ms is None else f"{elapsed_ms:.0f} ms"
        scheme, fallback = self.barge_in_scheme()
        logged = f"{scheme}, fell back to lexicon" if fallback else scheme
        logger.info(f"{self} barge-in verdict: {decision} ({logged}, {detail}) after {elapsed}")
        turn = self._trace.turn
        if decision == "interrupt":
            turn = (turn or 0) + 1
        self._trace.record(
            "turn",
            "barge_in",
            turn=turn,
            content={"text": text},
            scheme=scheme,
            fallback=fallback,
            decision=decision,
            rule=rule,
            state=state,
            p_interrupt=p_interrupt,
            num_calls=num_calls,
            after_ms=elapsed_ms,
        )

    async def handle_user_turn_started(self):
        """Stop gating until the current user turn ends."""
        self._user_turn = True
        self._started_busy = False

    async def handle_user_turn_stopped(self):
        """Resume detecting the next user turn."""
        self._user_turn = False

    async def process_frame(self, frame: Frame) -> ProcessFrameResult:
        """Decide whether the frame starts a user turn.

        Args:
            frame: The frame to be analyzed.

        Returns:
            STOP if the user turn started, CONTINUE otherwise.
        """
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            self._started_busy = False
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
        elif self._user_turn:
            return ProcessFrameResult.CONTINUE
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            if not self._bot_speaking:
                await self.trigger_user_turn_started()
                return ProcessFrameResult.STOP
            self._started_busy = True
            self._utterance_stopped = False
            self._busy_onset = time.monotonic()
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._utterance_stopped = True
        elif isinstance(frame, (TranscriptionFrame, InterimTranscriptionFrame)):
            if not (self._bot_speaking or self._started_busy):
                await self.trigger_user_turn_started()
                return ProcessFrameResult.STOP

            # Interim results replace each other, so each frame is judged on its own.
            interrupts, rule = classify_barge_in(
                frame.text,
                min_chars=self._min_chars,
                interim=isinstance(frame, InterimTranscriptionFrame),
            )
            logger.debug(
                f"{self} bot speaking (or was at speech start), transcript {frame.text!r}: {rule}"
            )
            rule_name = "chars" if rule.startswith("chars") else rule.replace(" ", "_")
            if interrupts:
                self.report_barge_in("interrupt", rule, rule=rule_name, text=frame.text)
                await self.trigger_user_turn_started()
                return ProcessFrameResult.STOP
            await self.trigger_reset_aggregation()
            if isinstance(frame, TranscriptionFrame) and self._utterance_stopped:
                self.report_barge_in("backchannel", rule, rule=rule_name, text=frame.text)
                self._started_busy = False

        return ProcessFrameResult.CONTINUE


class ChineseTurnStopStrategy(TurnAnalyzerUserTurnStopStrategy):
    """Turn-model end-of-turn detection, corrected by Chinese lexical rules, with speculation.

    The turn analyzer's verdict at the VAD stop is combined with the turn's final
    transcript, accumulated over all its segments:

    - verdict incomplete, text a question (see :func:`ends_as_question`) but not unfinished,
      and probability at least ``question_min_score``: the turn ends at once;
    - verdict incomplete, text complete: the turn ends ``LEXICAL_COMPLETE_HOLD_S`` after
      the final transcript, unless the analyzer's own silence cap ends it first or the
      probability is below ``lexical_hold_min_score``, which leaves it to the cap;
    - verdict complete, text unfinished (see :func:`is_unfinished`): the turn ends
      ``LEXICAL_UNFINISHED_EXTRA_S`` after the final transcript;
    - otherwise the parent strategy decides.

    The user speaking again cancels a pending hold. Each verdict is logged once at INFO and
    recorded in ``trace`` with its scheme, probability and the decision taken, without the
    user's text. This is the ``smartturn`` scheme; ``interax_voice.voxturn.VoxTurnStopStrategy``
    (``voxturn``) replaces :meth:`decide_on_verdict` and keeps these rules for its fallbacks.

    With ``speculative_reply``, an incomplete verdict with a final transcript starts the
    LLM reply on the text so far while the turn stays open; Pipecat holds that reply
    back until the turn ends. The turn ending on the same text (ignoring punctuation and
    fillers) keeps it; the user speaking again or a changed text discards it. A
    speculative reply that calls a tool is withdrawn by the LLM service and not retried
    on the same text; the turn then ends normally so the tool runs once.

    This builds on the parent's private state (``_text``, ``_turn_complete``,
    ``_transcript_finalized`` and the hooks it overrides), which
    ``tests/voice/test_turn.py`` pins for the locked Pipecat version.
    """

    scheme: ClassVar[str] = "smartturn"

    def __init__(
        self,
        *,
        turn_analyzer: BaseTurnAnalyzer,
        speculative_reply: bool = False,
        question_min_score: float = math.inf,
        lexical_hold_min_score: float = 0.0,
        trace: SessionTrace | None = None,
        **kwargs,
    ):
        """Initialize the strategy.

        Args:
            turn_analyzer: End-of-turn model; its silence cap bounds an incomplete verdict.
            speculative_reply: Start the reply while an incomplete verdict is waited out.
            question_min_score: Probability from which an incomplete verdict on a question
                ends the turn at once; above 1 disables it.
            lexical_hold_min_score: Probability below which an incomplete verdict on
                lexically complete text waits for the cap instead of the hold; 0 disables it.
            trace: The session's trace, which gets each verdict.
            **kwargs: Additional arguments passed to the parent.
        """
        super().__init__(turn_analyzer=turn_analyzer, **kwargs)
        self._trace = trace or SessionTrace()
        self._speculative_reply = speculative_reply
        self._question_min_score = question_min_score
        self._lexical_hold_min_score = lexical_hold_min_score
        # When the verdict at the last VAD stop was given; VoxTurn rechecks are timed from it.
        self._verdict_at = 0.0
        self._speculation: UserTurnSpeculation | None = None
        # Text of a speculation the LLM withdrew; not speculated on again.
        self._withdrawn_text: str | None = None
        self._user_turn = False
        self._turn_text = ""
        self._analyzing = False
        # The analyzer's verdict at the last VAD stop; None before one or once speech resumes.
        self._model_complete: bool | None = None
        # Probability of a complete turn at the last VAD stop, when the analyzer reports one.
        self._probability: float | None = None
        # Model behind that verdict, when the analyzer names it ("voxturn" or "smartturn").
        self._verdict_model: str | None = None
        # Decision last logged for the current verdict, as logged.
        self._decision: str | None = None
        self._hold_task: asyncio.Task | None = None

    async def handle_user_turn_started(self):
        """Arm for the turn now starting."""
        self._user_turn = True
        await super().handle_user_turn_started()

    async def handle_user_turn_stopped(self):
        """Disarm until the next turn."""
        self._user_turn = False
        await super().handle_user_turn_stopped()

    async def _reset(self):
        """Clear turn-scoped state at both turn boundaries."""
        self._turn_text = ""
        self._withdrawn_text = None
        # A turn ended some other way (stop watchdog, session end) leaves nothing to confirm.
        await self.cancel_speculation()
        await super()._reset()

    async def process_frame(self, frame: Frame) -> ProcessFrameResult:
        """Track speculation withdrawals, then let the parent analyze the frame."""
        if isinstance(frame, EagerEndOfTurnCancelFrame):
            # The LLM service withdrew the speculative reply, e.g. to run a tool call.
            if self._speculation:
                self._withdrawn_text = self._speculation.text
            self._speculation = None
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            await self.cancel_speculation()
        return await super().process_frame(frame)

    async def trigger_user_turn_stopped(self, *, enable_user_speaking_frames: bool | None = None):
        """End the turn, keeping a speculative reply made on the same text."""
        speculation, self._speculation = self._speculation, None
        if speculation:
            if SPECULATION_IGNORED_RE.sub("", speculation.text) == SPECULATION_IGNORED_RE.sub(
                "", self._turn_text
            ):
                logger.debug(f"{self} keeping the speculative reply to {speculation.text!r}")
                await self.trigger_user_turn_finalized(
                    enable_user_speaking_frames=enable_user_speaking_frames,
                    confirms_speculation=True,
                )
                return
            logger.debug(f"{self} discarding the speculative reply to {speculation.text!r}")
            await self.trigger_user_turn_speculation_cancelled()
        await super().trigger_user_turn_stopped(
            enable_user_speaking_frames=enable_user_speaking_frames
        )

    async def _discard_pending_end_of_turn(self):
        """Drop the verdict and any pending hold once speech resumes or the turn ends."""
        await super()._discard_pending_end_of_turn()
        self._model_complete = None
        self._probability = None
        self._verdict_model = None
        self._decision = None
        self.cancel_hold()

    async def cleanup(self):
        """Cancel a pending hold."""
        await super().cleanup()
        self.cancel_hold()

    async def _handle_transcription(self, frame: TranscriptionFrame):
        """Accumulate the turn text; a new final segment restarts any hold."""
        self._turn_text += frame.text
        self.cancel_hold()
        await super()._handle_transcription(frame)

    async def _handle_prediction_result(self, result: MetricsData | None):
        """Keep the probability of the analyzer's prediction, then report it as the parent does."""
        turn_result = result if isinstance(result, TurnMetricsData) else None
        self._probability = turn_result.probability if turn_result else None
        self._verdict_model = turn_result.model if turn_result else None
        await super()._handle_prediction_result(result)

    async def _handle_vad_user_stopped_speaking(self, frame: VADUserStoppedSpeakingFrame):
        """Record the analyzer's verdict, then decide with it."""
        # The parent triggers from inside; hold that back until the verdict is recorded.
        self._analyzing = True
        await super()._handle_vad_user_stopped_speaking(frame)
        self._analyzing = False
        self._model_complete = self._turn_complete
        self._verdict_at = time.monotonic()
        await self._maybe_trigger_user_turn_stopped()

    async def _maybe_trigger_user_turn_stopped(self):
        """End the turn, start a lexical hold, or keep waiting."""
        if self._analyzing:
            return
        capped = self._model_complete is False and self._turn_complete
        finalized = bool(self._text) and self._transcript_finalized
        if self._model_complete is None or capped or not finalized:
            if capped:
                self.cancel_hold()
            await super()._maybe_trigger_user_turn_stopped()
            return
        if self._hold_task:
            return
        await self.decide_on_verdict()

    async def decide_on_verdict(self):
        """Correct the verdict with the lexical rules once the final transcript is in."""
        probability = self._probability
        if not self._model_complete:
            if (
                probability is not None
                and probability >= self._question_min_score
                and ends_as_question(self._turn_text)
                and not is_unfinished(self._turn_text)
            ):
                self.report_verdict("question_end")
                await self.trigger_user_turn_stopped()
                return
            await self.maybe_speculate()
            below_floor = probability is not None and probability < self._lexical_hold_min_score
            if is_unfinished(self._turn_text) or below_floor:
                self.report_verdict("wait_cap")
            else:
                self.report_verdict("hold", hold_s=LEXICAL_COMPLETE_HOLD_S)
                self.start_hold(LEXICAL_COMPLETE_HOLD_S)
            return
        if is_unfinished(self._turn_text):
            self.report_verdict("hold", hold_s=LEXICAL_UNFINISHED_EXTRA_S)
            self.start_hold(LEXICAL_UNFINISHED_EXTRA_S)
            return
        self.report_verdict("end")
        await self.end_on_verdict()

    async def end_on_verdict(self):
        """End the turn as the parent does on a complete verdict."""
        await super()._maybe_trigger_user_turn_stopped()

    def fell_back(self) -> bool:
        """Whether the verdict came from another model than the scheme's own."""
        return False

    async def maybe_speculate(self):
        """Start a speculative reply on the turn text, unless one runs or was withdrawn."""
        if (
            self._speculative_reply
            and self._user_turn
            and not self._speculation
            and self._turn_text != self._withdrawn_text
        ):
            self._speculation = UserTurnSpeculation(text=self._turn_text)
            logger.debug(f"{self} speculating a reply to {self._turn_text!r}")
            await self.trigger_user_turn_inference_triggered(speculation=self._speculation)

    def report_verdict(
        self, decision: Decision, *, hold_s: float | None = None, recheck_ms: float | None = None
    ):
        """Log and trace the verdict and ``decision`` once per verdict and decision; the turn
        text goes only in the event's content."""
        if decision == "end_on_recheck":
            assert recheck_ms is not None
            logged = f"end on recheck {recheck_ms:.0f}ms"
        elif decision == "hold":
            logged = f"hold {hold_s}s"
        else:
            logged = decision.replace("_", " ")
        if logged == self._decision:
            return
        self._decision = logged
        verdict = "complete" if self._model_complete else "incomplete"
        probability = "n/a" if self._probability is None else f"{self._probability:.2f}"
        fallback = self.fell_back()
        scheme = f"{self.scheme}, fell back to smartturn" if fallback else self.scheme
        logger.info(f"{self} end of turn verdict: {verdict} p={probability} -> {logged} ({scheme})")
        self._trace.record(
            "turn",
            "eot",
            content={"text": self._turn_text},
            scheme=self.scheme,
            fallback=fallback,
            verdict=verdict,
            probability=self._probability,
            decision=decision,
            hold_s=hold_s,
            recheck_ms=recheck_ms,
        )

    def start_hold(self, delay: float):
        """End the turn after ``delay`` seconds unless the hold is cancelled first."""
        logger.debug(f"{self} holding {self._turn_text!r} for {delay}s")
        self._hold_task = self.create_task(self.end_turn_after(delay), f"{self}::hold")

    async def end_turn_after(self, delay: float):
        """Sleep ``delay`` seconds, then end the turn."""
        await asyncio.sleep(delay)
        self._hold_task = None
        await self.trigger_user_turn_stopped()

    def cancel_hold(self):
        """Cancel a pending hold."""
        # Cancelled without awaiting: yielding here would let the parent's STT timeout
        # end the turn while the caller is about to end it too.
        if self._hold_task:
            self._hold_task.cancel()
            self._hold_task = None

    async def cancel_speculation(self):
        """Withdraw the speculative reply in flight, if any."""
        if self._speculation:
            self._speculation = None
            await self.trigger_user_turn_speculation_cancelled()
