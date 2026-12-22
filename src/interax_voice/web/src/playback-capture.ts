/**
 * Opt-in recording of what the bot audio player rendered (`?debug=audio`), uploaded to the
 * server in batches of about a second so playback glitches can be analysed offline.
 */

/** Player state per render quantum, as uploaded: 0 idle, 1 waiting, 2 playing. */
export type PlayerState = 0 | 1 | 2;

/** One upload: rendered bot audio and the player's bookkeeping around it. */
export interface CaptureBatch {
  start_frame: number;
  sample_rate: number;
  /** Rendered samples as little-endian 16-bit PCM, before comfort noise. */
  pcm: ArrayBuffer;
  /** `[frame, queued_frames, state]` per render quantum. */
  quanta: [number, number, PlayerState][];
  /** `[frame, num_frames]` per bot audio chunk reaching the player. */
  pushes: [number, number][];
  /** Frames at which the user marked a glitch. */
  marks: number[];
}

// Keep recording this long after the player goes idle, to catch its fade-out.
const TAIL_SECONDS = 0.3;

/** Collects rendered quanta while bot audio plays and cuts them into batches. */
export class PlaybackCapture {
  private readonly sampleRate: number;
  private readonly batchFrames: number;
  private readonly tailFrames: number;
  private samples: Int16Array;
  private length = 0;
  private startFrame = 0;
  private nextFrame = -1;
  private idleSince = Number.NEGATIVE_INFINITY;
  private quanta: [number, number, PlayerState][] = [];
  private pushes: [number, number][] = [];
  private marks: number[] = [];

  constructor(sampleRate: number, batchSeconds = 1) {
    this.sampleRate = sampleRate;
    this.batchFrames = Math.round(batchSeconds * sampleRate);
    this.tailFrames = Math.round(TAIL_SECONDS * sampleRate);
    this.samples = new Int16Array(this.batchFrames);
  }

  /** A bot audio chunk of `numFrames` reached the player at `frame`. */
  push(frame: number, numFrames: number): void {
    this.pushes.push([frame, numFrames]);
  }

  /** The user heard a glitch at `frame`. */
  mark(frame: number): void {
    this.marks.push(frame);
  }

  /** Record one rendered quantum; returns a batch when one is complete. */
  quantum(
    frame: number,
    out: Float32Array,
    queued: number,
    state: PlayerState,
  ): CaptureBatch | null {
    if (state !== 0) this.idleSince = Number.POSITIVE_INFINITY;
    else if (this.idleSince === Number.POSITIVE_INFINITY) this.idleSince = frame;
    const active = state !== 0 || frame < this.idleSince + this.tailFrames;
    let done: CaptureBatch | null = null;
    // A gap in the frame clock (an idle stretch) or a full batch closes the open batch.
    if (this.length > 0 && (!active || frame !== this.nextFrame || this.full(out.length))) {
      done = this.take(frame);
    }
    if (!active) {
      // Marks made between replies still reach the server, in a batch without audio.
      return done ?? (this.marks.length > 0 ? this.take(frame) : null);
    }
    if (this.length === 0) this.startFrame = frame;
    for (let i = 0; i < out.length; i++) {
      const sample = Math.round(out[i] * 0x8000);
      this.samples[this.length + i] = Math.max(-0x8000, Math.min(0x7fff, sample));
    }
    this.length += out.length;
    this.nextFrame = frame + out.length;
    this.quanta.push([frame, queued, state]);
    return done;
  }

  private full(incoming: number): boolean {
    return this.length + incoming > this.samples.length;
  }

  private take(frame: number): CaptureBatch {
    const batch: CaptureBatch = {
      start_frame: this.length > 0 ? this.startFrame : frame,
      sample_rate: this.sampleRate,
      pcm: this.samples.slice(0, this.length).buffer,
      quanta: this.quanta,
      pushes: this.pushes,
      marks: this.marks,
    };
    this.length = 0;
    this.quanta = [];
    this.pushes = [];
    this.marks = [];
    return batch;
  }
}

/** Base64 of `buffer`, for a JSON upload. */
export function toBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  // Chunked: String.fromCharCode cannot take a whole second of audio as arguments.
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}
