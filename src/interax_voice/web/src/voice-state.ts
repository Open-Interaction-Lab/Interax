import type { TransportState } from "@pipecat-ai/client-js";

/**
 * Voice phase shown in the conversation header.
 *
 * "thinking" is inferred: the user stopped or the bot's LLM started, and no bot audio yet.
 */
export type VoicePhase = "offline" | "connecting" | "listening" | "thinking" | "speaking";

export interface VoiceState {
  phase: VoicePhase;
  muted: boolean;
  /** When the current "thinking" phase was entered or last renewed by the bot's LLM. */
  thinkingSince: number;
}

export type VoiceEvent =
  | { type: "transport"; state: TransportState }
  | { type: "userStarted" }
  | { type: "userStopped" }
  | { type: "botLlmStarted" }
  | { type: "botStarted" }
  | { type: "botStopped" }
  | { type: "muteChanged"; muted: boolean }
  | { type: "tick" };

// A backchannel or a withdrawn speculative reply produces no bot audio; give up on it after this.
export const THINKING_TIMEOUT_MS = 3000;

const CONNECTING_STATES: TransportState[] = [
  "initializing",
  "initialized",
  "authenticating",
  "authenticated",
  "connecting",
  "connected",
];

export const INITIAL_VOICE_STATE: VoiceState = { phase: "offline", muted: false, thinkingSince: 0 };

/** Applies `event`, received at `now` (ms), to `state`. */
export function nextVoiceState(state: VoiceState, event: VoiceEvent, now: number): VoiceState {
  const live = state.phase !== "offline" && state.phase !== "connecting";
  switch (event.type) {
    case "transport": {
      if (event.state === "ready") return { ...state, phase: "listening" };
      const connecting = CONNECTING_STATES.includes(event.state);
      return { ...state, phase: connecting ? "connecting" : "offline" };
    }
    case "muteChanged":
      return { ...state, muted: event.muted };
    case "userStarted":
      // Speech from the user while the bot talks is a barge-in.
      return live ? { ...state, phase: "listening" } : state;
    case "userStopped":
    case "botLlmStarted":
      return live && state.phase !== "speaking"
        ? { ...state, phase: "thinking", thinkingSince: now }
        : state;
    case "botStarted":
      return live ? { ...state, phase: "speaking" } : state;
    case "botStopped":
      return live ? { ...state, phase: "listening" } : state;
    case "tick":
      return state.phase === "thinking" && now - state.thinkingSince >= THINKING_TIMEOUT_MS
        ? { ...state, phase: "listening" }
        : state;
  }
}

/** Root mean square of a PCM16 chunk, from 0 (silence) to 1 (full scale). */
export function pcmLevel(samples: Int16Array): number {
  if (samples.length === 0) return 0;
  let sum = 0;
  for (const sample of samples) sum += sample * sample;
  return Math.min(1, Math.sqrt(sum / samples.length) / 0x7fff);
}
