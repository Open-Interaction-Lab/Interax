import assert from "node:assert/strict";
import { test } from "node:test";
import { type CaptureBatch, PlaybackCapture, toBase64 } from "../src/playback-capture.ts";

const RATE = 24000;
const QUANTUM = 128;

function quantum(value: number): Float32Array {
  return new Float32Array(QUANTUM).fill(value);
}

/** Feed `count` quanta from `from`; returns the batches the capture closed. */
function feed(
  capture: PlaybackCapture,
  from: number,
  count: number,
  state: 0 | 1 | 2,
  value = 0.25,
): CaptureBatch[] {
  const batches: CaptureBatch[] = [];
  for (let i = 0; i < count; i++) {
    const batch = capture.quantum(from + i * QUANTUM, quantum(value), 960, state);
    if (batch) batches.push(batch);
  }
  return batches;
}

test("nothing is recorded while the player has been idle", () => {
  const capture = new PlaybackCapture(RATE);
  assert.deepEqual(feed(capture, 0, 100, 0), []);
});

test("rendered samples become 16-bit PCM in batches of about a second", () => {
  const capture = new PlaybackCapture(RATE);
  capture.push(0, 960);
  const batches = feed(capture, 0, 200, 2, 0.5);
  // 187 quanta fit in one second of frames; the 188th starts the next batch.
  assert.equal(batches.length, 1);
  const [batch] = batches;
  assert.equal(batch.start_frame, 0);
  assert.equal(batch.sample_rate, RATE);
  const pcm = new Int16Array(batch.pcm);
  assert.equal(pcm.length, 187 * QUANTUM);
  assert.equal(pcm[0], 0x4000);
  assert.deepEqual(batch.quanta[1], [QUANTUM, 960, 2]);
  assert.deepEqual(batch.pushes, [[0, 960]]);
});

test("samples are clamped and keep their exact 16-bit values", () => {
  const capture = new PlaybackCapture(RATE, QUANTUM / RATE);
  const out = quantum(0);
  out[0] = 1.5;
  out[1] = -1.5;
  out[2] = 12345 / 0x8000;
  capture.quantum(0, out, 0, 2);
  const batch = capture.quantum(QUANTUM, quantum(0), 0, 2);
  assert.ok(batch);
  assert.deepEqual(Array.from(new Int16Array(batch.pcm).slice(0, 3)), [0x7fff, -0x8000, 12345]);
});

test("recording continues for a short tail after the player goes idle, then the batch closes", () => {
  const capture = new PlaybackCapture(RATE);
  feed(capture, 0, 10, 2);
  // 0.3 s of tail is 56.25 quanta, so 57 idle quanta start inside it.
  const tail = feed(capture, 10 * QUANTUM, 57, 0);
  assert.deepEqual(tail, []);
  const [batch] = feed(capture, 67 * QUANTUM, 2, 0);
  assert.equal(new Int16Array(batch.pcm).length, 67 * QUANTUM);
  assert.equal(batch.quanta.at(-1)?.[2], 0);
});

test("a gap in the frame clock closes the open batch", () => {
  const capture = new PlaybackCapture(RATE);
  feed(capture, 0, 4, 2);
  const [batch] = feed(capture, 100 * QUANTUM, 1, 2);
  assert.equal(batch.start_frame, 0);
  assert.equal(new Int16Array(batch.pcm).length, 4 * QUANTUM);
});

test("a mark made between replies is uploaded without audio", () => {
  const capture = new PlaybackCapture(RATE);
  capture.mark(5000);
  const [batch] = feed(capture, 6000, 1, 0);
  assert.deepEqual(batch.marks, [5000]);
  assert.equal(batch.pcm.byteLength, 0);
  assert.equal(batch.start_frame, 6000);
});

test("base64 encodes bytes for the upload", () => {
  assert.equal(toBase64(new Uint8Array([1, 0, 255, 127]).buffer), "AQD/fw==");
  const large = new Uint8Array(100_000).fill(65);
  assert.equal(atob(toBase64(large.buffer)).length, 100_000);
});
