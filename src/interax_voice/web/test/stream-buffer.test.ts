import assert from "node:assert/strict";
import { test } from "node:test";
import {
  COMFORT_NOISE_AMPLITUDE,
  ComfortNoise,
  deviceGlitches,
  reportUnderrun,
  StreamBuffer,
  type UnderrunReport,
} from "../src/stream-buffer.ts";

const RATE = 24000;
const QUANTUM = 128;
const LEAD = 0.2 * RATE;
const FADE = 0.005 * RATE;

function tone(length: number, amplitude = 0.5): Float32Array {
  return Float32Array.from({ length }, (_, i) => amplitude * Math.sin((2 * Math.PI * 440 * i) / RATE));
}

/** Render `frames` samples in 128-frame quanta starting at `from`, like the audio thread. */
function play(buffer: StreamBuffer, from: number, frames: number): Float32Array {
  const out = new Float32Array(frames);
  for (let at = 0; at < frames; at += QUANTUM) {
    buffer.render(out.subarray(at, at + QUANTUM), from + at);
  }
  return out;
}

function maxStep(samples: Float32Array): number {
  let step = 0;
  for (let i = 1; i < samples.length; i++) step = Math.max(step, Math.abs(samples[i] - samples[i - 1]));
  return step;
}

test("plays the chunks unchanged after the lead, apart from the opening fade", () => {
  const buffer = new StreamBuffer(RATE);
  const audio = tone(960 * 10);
  for (let i = 0; i < audio.length; i += 960) buffer.push(audio.slice(i, i + 960), 0);
  const out = play(buffer, 0, LEAD + audio.length + 256);
  assert.ok(out.subarray(0, LEAD).every((v) => v === 0));
  assert.deepEqual(out.subarray(LEAD + FADE, LEAD + audio.length), audio.subarray(FADE));
  assert.ok(Math.abs(out[LEAD + 1]) < Math.abs(audio[1]));
});

test("an underrun decays and fades back in instead of cutting the waveform", () => {
  const buffer = new StreamBuffer(RATE);
  const first = tone(960 * 5, 0.8);
  buffer.push(first, 0);
  // The playhead runs past the end of the queued audio: a dropout mid-reply.
  const dropout = play(buffer, 0, LEAD + first.length + 1280);
  const late = tone(960 * 5, 0.8);
  const underrun = buffer.push(late, LEAD + first.length + 1280);
  assert.equal(underrun?.count, 1);
  assert.ok(Math.abs((underrun?.leadSeconds ?? 0) - 0.3) < 1e-9);
  const resumed = play(buffer, LEAD + first.length + 1280, 0.3 * RATE + late.length);
  const whole = new Float32Array([...dropout, ...resumed]);
  // A 440 Hz tone at 0.8 moves at most ~0.093 per sample; a hard cut would jump by up to 0.8.
  assert.ok(maxStep(whole) < 0.1, `max step ${maxStep(whole)}`);
});

test("an interruption decays to silence and is not counted as an underrun", () => {
  const buffer = new StreamBuffer(RATE);
  buffer.push(tone(960 * 20, 0.8), 0);
  const before = play(buffer, 0, LEAD + 960);
  buffer.clear();
  const after = play(buffer, LEAD + 960, 2048);
  assert.ok(maxStep(new Float32Array([...before, ...after])) < 0.1);
  assert.ok(Math.abs(after[after.length - 1]) < 1e-3);
  assert.equal(buffer.push(tone(960), LEAD + 960 + 2048), null);
});

test("the lead grows on each underrun up to 600 ms, and a new reply is not an underrun", () => {
  const buffer = new StreamBuffer(RATE);
  let frame = 0;
  const leads: number[] = [];
  for (let i = 0; i < 6; i++) {
    const underrun = buffer.push(tone(960), frame);
    if (underrun) leads.push(Math.round(underrun.leadSeconds * 1000));
    frame += 0.7 * RATE;
    play(buffer, frame - 0.7 * RATE, 0.7 * RATE);
  }
  assert.deepEqual(leads, [300, 400, 500, 600, 600]);
  play(buffer, frame, 2 * RATE);
  assert.equal(buffer.push(tone(960), frame + 2 * RATE), null);
});

test("an underrun is reported to the server as a playback_underrun client message", (t) => {
  t.mock.method(console, "warn", () => {});
  const sent: [string, UnderrunReport][] = [];
  reportUnderrun({ count: 2, gapSeconds: 0.1204, leadSeconds: 0.4 }, (type, data) => {
    sent.push([type, data]);
  });
  assert.deepEqual(sent, [["playback_underrun", { count: 2, gap_ms: 120, lead_ms: 400 }]]);
});

/** Push 960-sample chunks 0.7 s apart, playing in between; returns the underrun leads in ms. */
function underrunLeads(buffer: StreamBuffer, from: number, count: number): number[] {
  const leads: number[] = [];
  for (let i = 0; i < count; i++) {
    const frame = from + i * 0.7 * RATE;
    const underrun = buffer.push(tone(960), frame);
    if (underrun) leads.push(Math.round(underrun.leadSeconds * 1000));
    play(buffer, frame, 0.7 * RATE);
  }
  return leads;
}

function firstAudible(samples: Float32Array): number {
  return samples.findIndex((v) => Math.abs(v) > 1e-6);
}

test("a new reply starts from the initial lead after underruns in the last one", () => {
  const buffer = new StreamBuffer(RATE);
  assert.deepEqual(underrunLeads(buffer, 0, 3), [300, 400]);
  const replyAt = 2.1 * RATE + 3 * RATE;
  play(buffer, 2.1 * RATE, 3 * RATE);
  assert.equal(buffer.push(tone(960), replyAt), null);
  // The opening fade starts at zero, so the first audible sample follows the lead by one.
  assert.equal(firstAudible(play(buffer, replyAt, LEAD + 2 * 960)), LEAD + 1);
  // Underruns later in this reply grow the lead again from 200 ms.
  assert.deepEqual(underrunLeads(buffer, replyAt + 0.7 * RATE, 2), [300, 400]);
});

test("an interruption resets the lead", () => {
  const buffer = new StreamBuffer(RATE);
  assert.deepEqual(underrunLeads(buffer, 0, 3), [300, 400]);
  buffer.clear();
  const replyAt = 2.1 * RATE;
  assert.equal(buffer.push(tone(960), replyAt), null);
  assert.equal(firstAudible(play(buffer, replyAt, LEAD + 960)), LEAD + 1);
});

/** Deterministic stand-in for Math.random (a 32-bit LCG). */
function seededRandom(seed: number): () => number {
  let state = seed;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

function rmsDbfs(samples: Float32Array): number {
  let sum = 0;
  for (const v of samples) sum += v * v;
  return 20 * Math.log10(Math.sqrt(sum / samples.length));
}

test("comfort noise plays at about -55 dBFS RMS while the bot is silent", () => {
  const buffer = new StreamBuffer(RATE, true);
  const db = rmsDbfs(play(buffer, 0, RATE));
  assert.ok(db > -58 && db < -50, `RMS ${db.toFixed(1)} dBFS`);
});

test("comfort noise fades in linearly over the first 50 ms", () => {
  const fadeFrames = 0.05 * RATE;
  const out = new Float32Array(2 * fadeFrames);
  new ComfortNoise(RATE, seededRandom(7)).add(out);
  const reference = new ComfortNoise(RATE, seededRandom(7));
  for (let i = 0; i < out.length; i++) {
    const expected = reference.next() * COMFORT_NOISE_AMPLITUDE * Math.min(1, i / fadeFrames);
    assert.ok(Math.abs(out[i] - expected) < 1e-9, `sample ${i}`);
  }
  assert.equal(out[0], 0);
});

test("without comfort noise the silence between replies is digital silence", () => {
  const buffer = new StreamBuffer(RATE, false);
  assert.ok(play(buffer, 0, RATE).every((v) => v === 0));
});

test("device glitches read either Chrome stats API and are null without one", () => {
  assert.deepEqual(deviceGlitches({ playbackStats: { underrunEvents: 3, underrunDuration: 0.02 } }), {
    events: 3,
    durationMs: 20,
  });
  assert.deepEqual(
    deviceGlitches({ playoutStats: { fallbackFramesEvents: 2, fallbackFramesDuration: 15 } }),
    { events: 2, durationMs: 15 },
  );
  assert.equal(deviceGlitches({}), null);
});

test("the queue and state are exposed and the bot audio renders without comfort noise", () => {
  const buffer = new StreamBuffer(RATE, true);
  assert.equal(buffer.queuedFrames, 0);
  assert.equal(buffer.stateCode, 0);
  buffer.push(tone(960), 0);
  assert.equal(buffer.queuedFrames, 960);
  assert.equal(buffer.stateCode, 1);
  const out = new Float32Array(QUANTUM);
  buffer.renderBot(out, LEAD);
  assert.equal(buffer.stateCode, 2);
  assert.equal(buffer.queuedFrames, 960 - QUANTUM);
  // The fade-in starts at exact silence; comfort noise would make it non-zero.
  assert.equal(out[0], 0);
  buffer.clear();
  assert.equal(buffer.queuedFrames, 0);
});

test("a new reply reports its start once, after waiting its lead", () => {
  const buffer = new StreamBuffer(RATE);
  buffer.push(tone(960 * 5), 0);
  play(buffer, 0, LEAD / 2);
  assert.equal(buffer.takePlaybackStart(), null);
  play(buffer, LEAD / 2, LEAD);
  assert.equal(buffer.takePlaybackStart(), 0.2);
  assert.equal(buffer.takePlaybackStart(), null);
});

test("playback resuming after an underrun is not a start", () => {
  const buffer = new StreamBuffer(RATE);
  const first = tone(960 * 5);
  buffer.push(first, 0);
  play(buffer, 0, LEAD + first.length + 1280);
  assert.equal(buffer.takePlaybackStart(), 0.2);
  const resumeAt = LEAD + first.length + 1280;
  assert.ok(buffer.push(tone(960 * 5), resumeAt));
  play(buffer, resumeAt, RATE);
  assert.equal(buffer.takePlaybackStart(), null);
  // A reply interrupted before it played reports nothing either.
  buffer.push(tone(960), 10 * RATE);
  buffer.clear();
  play(buffer, 10 * RATE, RATE);
  assert.equal(buffer.takePlaybackStart(), null);
});
