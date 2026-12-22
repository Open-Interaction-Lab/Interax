"""VoxTurn turn-taking service (`src/omni_serving/voxturn_server.py`): client and strategies."""

import asyncio
import base64
import http.client
import json
import time
import urllib.request
from collections import deque
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Any, ClassVar, Literal

import numpy as np
from loguru import logger
from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import MetricsData, TurnMetricsData
from pipecat.turns.types import ProcessFrameResult

from interax_voice.trace import SessionTrace
from interax_voice.turn import (
    ENGLISH_CONTROL,
    STEERING_RE,
    ChineseCharsUserTurnStartStrategy,
    ChineseTurnStopStrategy,
)
from interax_voice.upstream_auth import inf_auth_headers

# VoxTurn was evaluated on audio carrying -60 dBFS white noise; browser noise suppression leaves
# near-zero silence, on which P(eot) of a finished sentence falls towards 0 as the pause grows.
NOISE_FLOOR_DBFS = -60.0
# A session's first fallback is logged, then every this-many-th, so an outage does not flood.
FALLBACK_WARNING_EVERY = 20
AUDIO_BYTES_PER_S = 16000 * 2  # the pipeline's 16 kHz mono PCM16 input
# Audio kept before the VAD start: Silero reports a start 0.2 s (start_secs) into the speech.
PRE_ROLL_S = 0.5
WINDOW_S = 8.0  # VoxTurn hears the last 8 s

Answers = dict[str, dict[str, float]]
# What a call asks: the end of turn at the VAD stop, again while silent, or a barge-in.
Purpose = Literal["eot", "recheck", "barge"]


class VoxTurnError(RuntimeError):
    """The service could not answer: unreachable, an error status, a timeout or a bad reply."""


def interrupts(answers: Answers, threshold: float) -> bool:
    """Whether a barge-in answer interrupts: speech, and P(interrupt) at least ``threshold``
    or the state "wait"."""
    state4 = answers["state4"]
    return answers["invalid"]["yes"] < 0.5 and (
        answers["intent"]["interrupt"] >= threshold or max(state4, key=state4.__getitem__) == "wait"
    )


class VoxTurnClient:
    """Blocking client; call it from a worker thread, never on the event loop.

    Each ``ask`` is recorded in ``trace`` with its duration and answer; the text sent goes
    only in the event's content.
    """

    def __init__(self, url: str, timeout_s: float, trace: SessionTrace | None = None):
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s
        self.trace = trace or SessionTrace()
        self._rng = np.random.default_rng(0)
        # The service is local; an http_proxy in the environment must not route to it.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def ask(
        self,
        audio: np.ndarray,
        *,
        purpose: Purpose,
        speaker: Literal["user", "agent"] = "user",
        text: str | None = None,
        barge_threshold: float | None = None,
    ) -> Answers:
        """Every question's answer about ``audio`` (16 kHz mono, int16 or float in [-1, 1]),
        sent with a ``NOISE_FLOOR_DBFS`` noise floor added.

        A ``barge`` call needs ``barge_threshold``, the P(interrupt) its answer is traced as
        interrupting at.
        """
        samples = audio.astype(np.float64) / (32768 if audio.dtype == np.int16 else 1)
        samples += self._rng.normal(0.0, 10 ** (NOISE_FLOOR_DBFS / 20), len(samples))
        audio = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
        item = {
            "audio": base64.b64encode(audio.astype("<i2").tobytes()).decode("ascii"),
            "speaker": speaker,
            "text": text,
        }
        started = time.time()
        try:
            body = self.request("/v1/turn", {"items": [item]}, self.timeout_s)
            try:
                answers = body["results"][0]
                if purpose == "barge":
                    assert barge_threshold is not None
                    state4 = answers["state4"]
                    attrs = {
                        "p_interrupt": answers["intent"]["interrupt"],
                        "state4": max(state4, key=state4.__getitem__),
                        "invalid": answers["invalid"]["yes"],
                        "interrupts": interrupts(answers, barge_threshold),
                    }
                else:
                    attrs = {"p_eot": answers["eot"]["yes"]}
            except (KeyError, IndexError, TypeError, ValueError) as e:
                raise VoxTurnError(f"bad reply from {self.url}: {body!r:.200}") from e
        except VoxTurnError:
            self.trace.record(
                "voxturn", purpose, started, time.time(), content={"text": text}, ok=False
            )
            raise
        self.trace.record(
            "voxturn", purpose, started, time.time(), content={"text": text}, ok=True, **attrs
        )
        return answers

    def health(self, timeout_s: float = 1.0) -> dict[str, Any]:
        """The service's ``/health`` reply; raises ``VoxTurnError`` when it is not ready."""
        return self.request("/health", None, timeout_s)

    def request(self, path: str, payload: dict[str, Any] | None, timeout_s: float) -> Any:
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(
            self.url + path,
            data=data,
            headers={"Content-Type": "application/json", **inf_auth_headers()},
        )
        try:
            with self.opener.open(request, timeout=timeout_s) as response:
                return json.load(response)
        # OSError covers URLError (refused, HTTP error status), timeouts and dropped connections;
        # ValueError a body that is not JSON.
        except (OSError, http.client.HTTPException, ValueError) as e:
            raise VoxTurnError(f"{self.url}{path}: {e}") from e


class FallbackWarnings:
    """Rate-limited WARNINGs for one session's fallbacks to the old scheme."""

    def __init__(self) -> None:
        self.count = 0

    def warn(self, message: str) -> None:
        self.count += 1
        if self.count % FALLBACK_WARNING_EVERY == 1:
            logger.warning(f"{message} (fallback {self.count} in this session)")


class VoxTurnAnalyzer(LocalSmartTurnAnalyzerV3):
    """End of turn from VoxTurn's P(eot) over the turn's audio, without a transcript.

    A failed call is answered by the bundled SmartTurn model instead, for that verdict only.
    The verdict's metrics name the model that gave it (``model`` = "voxturn" or "smartturn"),
    so ``VoxTurnStopStrategy`` can keep the lexical rules for SmartTurn verdicts.
    """

    def __init__(self, *, client: VoxTurnClient, threshold: float, **kwargs: Any):
        """Initialize the analyzer.

        Args:
            client: VoxTurn service client.
            threshold: P(eot) from which the turn is complete.
            **kwargs: Passed to the SmartTurn analyzer (e.g. ``params`` with ``stop_secs``).
        """
        super().__init__(**kwargs)
        self._client = client
        self._threshold = threshold
        self._warnings = FallbackWarnings()
        # Model behind the last verdict; set on the executor thread before the verdict returns.
        self.last_source = "smartturn"
        # What the model thread's current call asks; it runs one call at a time.
        self._purpose: Purpose = "eot"

    def _predict_endpoint(self, audio_array: np.ndarray) -> dict[str, Any]:
        try:
            p_eot = self._client.ask(audio_array, purpose=self._purpose)["eot"]["yes"]
        except VoxTurnError as e:
            self._warnings.warn(f"VoxTurn end-of-turn call failed, SmartTurn decides: {e}")
            self.last_source = "smartturn"
            return super()._predict_endpoint(audio_array)
        self.last_source = "voxturn"
        return {"prediction": int(p_eot >= self._threshold), "probability": p_eot}

    async def recheck(self) -> TurnMetricsData | None:
        """VoxTurn's verdict on the turn's audio so far, silence included, on the model's thread;
        None when VoxTurn did not answer (SmartTurn did) or no audio is buffered."""
        loop = asyncio.get_running_loop()
        _, result = await loop.run_in_executor(
            self._model_executor, self.process_recheck, list(self._audio_buffer)
        )
        if self.last_source != "voxturn" or not isinstance(result, TurnMetricsData):
            return None
        return result.model_copy(update={"model": "voxturn"})

    def process_recheck(self, audio_buffer: list[Any]) -> tuple[EndOfTurnState, MetricsData | None]:
        """``_process_speech_segment`` for a recheck, on the model's thread."""
        self._purpose = "recheck"
        try:
            return self._process_speech_segment(audio_buffer)
        finally:
            self._purpose = "eot"

    async def analyze_end_of_turn(self) -> tuple[EndOfTurnState, MetricsData | None]:
        state, result = await super().analyze_end_of_turn()
        if isinstance(result, TurnMetricsData):
            result = result.model_copy(update={"model": self.last_source})
        return state, result


class VoxTurnStopStrategy(ChineseTurnStopStrategy):
    """The ``voxturn`` end-of-turn scheme: a VoxTurn verdict decides alone.

    Once the final transcript is in, a complete verdict ends the turn and an incomplete one
    waits for the analyzer's silence cap, without the lexical rules; speculation is the
    parent's. A verdict VoxTurn did not give (``VoxTurnAnalyzer`` fell back to SmartTurn)
    keeps the parent's lexical rules. Meanwhile an incomplete verdict is asked again every
    ``recheck_s`` while the user stays silent, and the first complete answer ends the turn
    before the cap.
    """

    scheme: ClassVar[str] = "voxturn"

    def __init__(
        self,
        *,
        recheck: Callable[[], Awaitable[TurnMetricsData | None]],
        recheck_s: float = 0.0,
        **kwargs: Any,
    ):
        """Initialize the strategy.

        Args:
            recheck: Asks the turn model again about the audio so far; None when it
                could not answer (a fallback), which stops the rechecks.
            recheck_s: Time between rechecks; 0 disables them.
            **kwargs: Additional arguments passed to the parent.
        """
        super().__init__(**kwargs)
        self._recheck = recheck
        self._recheck_s = recheck_s
        self._recheck_task: asyncio.Task | None = None
        # Milliseconds after the verdict at which a recheck found the turn complete.
        self._rechecked_ms: float | None = None

    async def _discard_pending_end_of_turn(self):
        """Drop the verdict, a pending hold and the rechecks."""
        await super()._discard_pending_end_of_turn()
        self._rechecked_ms = None
        self.cancel_recheck()

    async def cleanup(self):
        """Cancel a pending hold and rechecks."""
        await super().cleanup()
        self.cancel_recheck()

    def fell_back(self) -> bool:
        """Whether SmartTurn gave the verdict because VoxTurn did not answer."""
        return self._verdict_model != "voxturn"

    async def decide_on_verdict(self):
        """End on a complete VoxTurn verdict, otherwise wait for the cap while rechecking."""
        if self.fell_back():
            await super().decide_on_verdict()
            return
        if self._model_complete:
            rechecked = self._rechecked_ms
            if rechecked is None:
                self.report_verdict("end")
            else:
                self.report_verdict("end_on_recheck", recheck_ms=rechecked)
            await self.end_on_verdict()
            return
        await self.maybe_speculate()
        self.report_verdict("wait_cap")
        if self._recheck_s > 0 and not self._recheck_task:
            self._recheck_task = self.create_task(self.recheck_while_silent(), "recheck")

    async def recheck_while_silent(self):
        """Ask the turn model again every ``recheck_s`` until it calls the turn complete."""
        while True:
            await asyncio.sleep(self._recheck_s)
            result = await self._recheck()
            if result is None:
                logger.debug(f"{self} recheck: no VoxTurn answer, leaving the turn to the cap")
                self._recheck_task = None
                return
            logger.debug(f"{self} recheck: p={result.probability:.2f}")
            if self._turn_complete:
                # The silence cap ended the turn while this recheck ran.
                self._recheck_task = None
                return
            if result.is_complete:
                # Cleared first: ending the turn resets the strategy, which cancels the task.
                self._recheck_task = None
                self._rechecked_ms = (time.monotonic() - self._verdict_at) * 1000
                self._model_complete = self._turn_complete = True
                self._probability = result.probability
                self._verdict_model = result.model
                await self._maybe_trigger_user_turn_stopped()
                return

    def cancel_recheck(self):
        """Stop rechecking; not awaited, as for a hold."""
        if self._recheck_task:
            self._recheck_task.cancel()
            self._recheck_task = None


class VoxTurnUserTurnStartStrategy(ChineseCharsUserTurnStartStrategy):
    """While the bot speaks, VoxTurn decides whether the user's utterance interrupts it.

    From the VAD start of an utterance begun while the bot speaks, its audio so far (from
    ``PRE_ROLL_S`` before the start) and latest transcript are sent to VoxTurn every
    ``interval_s``, one call at a time. ``consecutive`` answers in a row that interrupt - on
    audio not judged non-speech, P(interrupt) at least ``threshold``, or the state "wait"
    (让助手等一下, where VoxTurn files 等一下) - interrupt the bot. Polling stops at
    the VAD stop; the utterance's final transcript is then judged once more inside
    ``process_frame``, so a short 停 still interrupts, and does so before the stop strategy
    sees that final. Otherwise it was a backchannel: the aggregation is reset, the bot goes on.

    The bot-idle start and the latch are the parent's. A failed call, or a transcript without
    a VAD start, leaves the rest of that utterance to the parent's word lists.
    """

    def __init__(
        self,
        *,
        client: VoxTurnClient,
        threshold: float,
        consecutive: int,
        interval_s: float,
        min_chars: int,
        **kwargs: Any,
    ):
        """Initialize the strategy.

        Args:
            client: VoxTurn service client.
            threshold: P(interrupt) from which an answer counts as interrupting.
            consecutive: Interrupting answers in a row that interrupt the bot.
            interval_s: Time between calls while the user speaks.
            min_chars: The parent's char gate, used when a call fails.
            **kwargs: Additional arguments passed to the parent.
        """
        super().__init__(min_chars=min_chars, **kwargs)
        self._client = client
        self._threshold = threshold
        self._consecutive = consecutive
        self._interval_s = interval_s
        self._warnings = FallbackWarnings()
        self._pre_roll: deque[bytes] = deque()
        self._pre_roll_bytes = 0
        # Audio of the utterance being judged; None when none is.
        self._utterance: bytearray | None = None
        self._finals = ""
        self._interim = ""
        self._num_calls = 0
        self._num_interrupting = 0
        # Highest P(interrupt) of the utterance, logged with a backchannel verdict.
        self._max_interrupt = 0.0
        # Bumped whenever the utterance ends or stops being polled, so late answers are dropped.
        self._generation = 0
        self._poll_task: asyncio.Task | None = None
        self._fallback = False

    def barge_in_scheme(self) -> tuple[str, bool]:
        """``voxturn``, falling back when the parent's word lists judged this utterance."""
        return "voxturn", self._fallback or self._utterance is None

    async def handle_user_turn_started(self):
        """Stop judging; the user turn has started."""
        self.end_utterance()
        await super().handle_user_turn_started()

    async def cleanup(self):
        """Stop polling."""
        self.end_utterance()
        await super().cleanup()

    async def process_frame(self, frame: Frame) -> ProcessFrameResult:
        """Judge utterances begun while the bot speaks with VoxTurn; leave the rest to the parent.

        Args:
            frame: The frame to be analyzed.

        Returns:
            STOP if the user turn started, CONTINUE otherwise.
        """
        if isinstance(frame, InputAudioRawFrame):
            self.buffer_audio(frame.audio)
            return ProcessFrameResult.CONTINUE
        if self._user_turn:
            return await super().process_frame(frame)
        if isinstance(frame, VADUserStartedSpeakingFrame) and self._bot_speaking:
            # Without the latch the last utterance was decided; a new one gets VoxTurn again.
            if self._fallback or not self._started_busy:
                self.end_utterance()
                self._fallback = False
            await super().process_frame(frame)
            self.begin_utterance()
            return ProcessFrameResult.CONTINUE
        if self._fallback or self._utterance is None:
            return await super().process_frame(frame)
        if isinstance(frame, VADUserStoppedSpeakingFrame):
            self.stop_polling()
            return await super().process_frame(frame)
        if isinstance(frame, InterimTranscriptionFrame):
            self._interim = frame.text
            return ProcessFrameResult.CONTINUE
        if isinstance(frame, TranscriptionFrame):
            self._finals += frame.text
            self._interim = ""
            if self._utterance_stopped:
                return await self.judge_final(frame)
            return ProcessFrameResult.CONTINUE
        return await super().process_frame(frame)

    def buffer_audio(self, audio: bytes):
        """Keep the pre-roll, and the current utterance's last ``WINDOW_S``."""
        self._pre_roll.append(audio)
        self._pre_roll_bytes += len(audio)
        while self._pre_roll_bytes - len(self._pre_roll[0]) >= PRE_ROLL_S * AUDIO_BYTES_PER_S:
            self._pre_roll_bytes -= len(self._pre_roll.popleft())
        if self._utterance is not None:
            self._utterance += audio
            excess = len(self._utterance) - int(WINDOW_S * AUDIO_BYTES_PER_S)
            if excess > 0:
                del self._utterance[:excess]

    def begin_utterance(self):
        """Start judging the utterance the VAD just heard start, or resume polling it."""
        if self._utterance is None:
            self._utterance = bytearray(b"".join(self._pre_roll))
            self._finals = self._interim = ""
            self._num_calls = self._num_interrupting = 0
            self._max_interrupt = 0.0
        self.stop_polling()
        self._poll_task = self.create_task(self.poll(self._generation), "voxturn_barge_in")

    def stop_polling(self):
        """Stop polling the utterance and drop any answer still in flight."""
        self._generation += 1
        if self._poll_task:
            # Not awaited: the caller may be the polling task itself.
            self._poll_task.cancel()
            self._poll_task = None

    def end_utterance(self):
        """Stop judging the current utterance."""
        self.stop_polling()
        self._utterance = None

    async def ask(self) -> Answers | None:
        """VoxTurn's answers about the utterance so far; None after a failed call (fallback)."""
        assert self._utterance is not None
        audio = np.frombuffer(bytes(self._utterance), dtype="<i2")
        text = (self._finals + self._interim) or None
        try:
            answers = await asyncio.to_thread(
                partial(
                    self._client.ask,
                    audio,
                    purpose="barge",
                    speaker="agent",
                    text=text,
                    barge_threshold=self._threshold,
                )
            )
        except VoxTurnError as e:
            self._warnings.warn(f"VoxTurn barge-in call failed, the word lists decide: {e}")
            return None
        self._num_calls += 1
        self._max_interrupt = max(self._max_interrupt, answers["intent"]["interrupt"])
        state4 = answers["state4"]
        logger.debug(
            f"{self} barge-in call {self._num_calls}: p_interrupt="
            f"{answers['intent']['interrupt']:.2f} invalid={answers['invalid']['yes']:.2f} "
            f"state4={max(state4, key=state4.__getitem__)} text={text!r}"
        )
        return answers

    async def poll(self, generation: int):
        """Ask every ``interval_s`` until enough answers in a row interrupt, or polling stops."""
        next_at = time.monotonic()
        while True:
            next_at = max(next_at + self._interval_s, time.monotonic())
            await asyncio.sleep(next_at - time.monotonic())
            answers = await self.ask()
            if generation != self._generation:
                return
            if answers is None:
                self._fallback = True
                return
            self._num_interrupting = (
                self._num_interrupting + 1 if interrupts(answers, self._threshold) else 0
            )
            if self._num_interrupting >= self._consecutive:
                self._poll_task = None
                await self.interrupt(answers)
                return

    async def judge_final(self, frame: TranscriptionFrame) -> ProcessFrameResult:
        """Decide on the utterance's final transcript after the VAD stop, before returning."""
        self.stop_polling()
        answers = await self.ask()
        if answers is None:
            self._fallback = True
            return await super().process_frame(frame)
        transcript = self._finals + self._interim
        if (
            interrupts(answers, self._threshold)
            or STEERING_RE.search("".join(transcript.split()))
            or ENGLISH_CONTROL.fullmatch(transcript)
        ):
            await self.interrupt(answers)
            return ProcessFrameResult.STOP
        self.report_barge_in(
            "backchannel",
            f"max p={self._max_interrupt:.2f}, {self._num_calls} calls",
            rule="voxturn",
            text=self._finals + self._interim,
            p_interrupt=self._max_interrupt,
            num_calls=self._num_calls,
        )
        self.end_utterance()
        await self.trigger_reset_aggregation()
        self._started_busy = False
        return ProcessFrameResult.CONTINUE

    async def interrupt(self, answers: Answers):
        state4 = answers["state4"]
        reason = "wait" if max(state4, key=state4.__getitem__) == "wait" else "interrupt"
        p_interrupt = answers["intent"]["interrupt"]
        self.report_barge_in(
            "interrupt",
            f"p={p_interrupt:.2f}, state {reason}, {self._num_calls} calls",
            rule="voxturn",
            text=self._finals + self._interim,
            state=reason,
            p_interrupt=p_interrupt,
            num_calls=self._num_calls,
        )
        self.end_utterance()
        await self.trigger_user_turn_started()
