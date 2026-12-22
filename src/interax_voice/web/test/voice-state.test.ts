import assert from "node:assert/strict";
import { test } from "node:test";
import {
  INITIAL_VOICE_STATE,
  THINKING_TIMEOUT_MS,
  type VoiceEvent,
  type VoiceState,
  nextVoiceState,
  pcmLevel,
} from "../src/voice-state.ts";

function run(events: [VoiceEvent, number][], state: VoiceState = INITIAL_VOICE_STATE) {
  const phases: string[] = [];
  for (const [event, now] of events) {
    state = nextVoiceState(state, event, now);
    phases.push(state.phase);
  }
  return { state, phases };
}

test("one exchange goes connecting, listening, thinking, speaking, listening", () => {
  const { phases } = run([
    [{ type: "transport", state: "connecting" }, 0],
    [{ type: "transport", state: "ready" }, 100],
    [{ type: "userStarted" }, 200],
    [{ type: "userStopped" }, 900],
    [{ type: "botLlmStarted" }, 1000],
    [{ type: "botStarted" }, 1500],
    [{ type: "botStopped" }, 3000],
  ]);
  assert.deepEqual(phases, [
    "connecting",
    "listening",
    "listening",
    "thinking",
    "thinking",
    "speaking",
    "listening",
  ]);
});

test("a barge-in while speaking returns to listening", () => {
  const { phases } = run([
    [{ type: "transport", state: "ready" }, 0],
    [{ type: "botStarted" }, 10],
    [{ type: "userStarted" }, 20],
    [{ type: "botStopped" }, 30],
  ]);
  assert.deepEqual(phases, ["listening", "speaking", "listening", "listening"]);
});

test("thinking falls back to listening when no reply follows", () => {
  const thinking = run([
    [{ type: "transport", state: "ready" }, 0],
    [{ type: "userStopped" }, 1000],
  ]).state;
  const deadline = 1000 + THINKING_TIMEOUT_MS;
  assert.equal(nextVoiceState(thinking, { type: "tick" }, deadline - 1).phase, "thinking");
  assert.equal(nextVoiceState(thinking, { type: "tick" }, deadline).phase, "listening");
});

test("the bot's LLM starting renews the thinking timeout", () => {
  const { state } = run([
    [{ type: "transport", state: "ready" }, 0],
    [{ type: "userStopped" }, 1000],
    [{ type: "botLlmStarted" }, 2500],
    [{ type: "tick" }, 1000 + THINKING_TIMEOUT_MS],
  ]);
  assert.equal(state.phase, "thinking");
});

test("disconnecting returns to offline and ignores late bot events", () => {
  const { phases } = run([
    [{ type: "transport", state: "ready" }, 0],
    [{ type: "botStarted" }, 10],
    [{ type: "transport", state: "disconnecting" }, 20],
    [{ type: "botStopped" }, 30],
    [{ type: "transport", state: "disconnected" }, 40],
  ]);
  assert.deepEqual(phases, ["listening", "speaking", "offline", "offline", "offline"]);
});

test("mute is tracked apart from the phase", () => {
  const { state, phases } = run([
    [{ type: "transport", state: "ready" }, 0],
    [{ type: "muteChanged", muted: true }, 10],
    [{ type: "botStarted" }, 20],
    [{ type: "transport", state: "disconnected" }, 30],
  ]);
  assert.deepEqual(phases, ["listening", "listening", "speaking", "offline"]);
  assert.equal(state.muted, true);
  assert.equal(nextVoiceState(state, { type: "muteChanged", muted: false }, 40).muted, false);
});

test("pcm level is 0 for silence and close to 1 for a full-scale square wave", () => {
  assert.equal(pcmLevel(new Int16Array(320)), 0);
  const square = Int16Array.from({ length: 320 }, (_, i) => (i % 2 ? 0x7fff : -0x8000));
  assert.ok(pcmLevel(square) > 0.99);
  assert.ok(pcmLevel(square) <= 1);
  assert.equal(pcmLevel(new Int16Array(0)), 0);
});
