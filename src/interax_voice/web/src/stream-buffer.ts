import type { PlayerState } from "./playback-capture";

// Jitter buffer: the server sends bot audio up to 0.5 s ahead of real time
// (BOT_AUDIO_SEND_AHEAD_S), so a reply soon holds about 0.7 s; a network stall (the reverse
// proxy) longer than what is buffered still empties it. Each reply starts with a 200 ms lead,
// which grows by 100 ms (up to 600 ms) each time playback runs dry in the middle of the reply.
const LEAD_START_SECONDS = 0.2;
const LEAD_STEP_SECONDS = 0.1;
const LEAD_MAX_SECONDS = 0.6;
// Audio arriving this soon after playback ran dry continues the same reply (an underrun).
const UNDERRUN_WINDOW_SECONDS = 1.0;
// Dropouts and interruptions decay to silence and playback fades back in over about this long,
// so a waveform cut mid-swing never reaches the speaker as a step (an audible pop).
const FADE_SECONDS = 0.005;
// Comfort noise keeps the line sounding open between replies: pink noise with a -48 dBFS
// amplitude coefficient (about -55 dBFS RMS), faded in over 50 ms. This level
// was validated for speakers and headphones.
export const COMFORT_NOISE_AMPLITUDE = 10 ** (-48 / 20);
const COMFORT_NOISE_FADE_SECONDS = 0.05;

export interface Underrun {
  count: number;
  gapSeconds: number;
  leadSeconds: number;
}

/** Data of the `playback_underrun` client message the server logs. */
export interface UnderrunReport {
  count: number;
  gap_ms: number;
  lead_ms: number;
}

/** Warn about an underrun in the console and report it to the server through `send`. */
export function reportUnderrun(
  underrun: Underrun,
  send: (type: string, data: UnderrunReport) => void,
): void {
  const report: UnderrunReport = {
    count: underrun.count,
    gap_ms: Math.round(underrun.gapSeconds * 1000),
    lead_ms: Math.round(underrun.leadSeconds * 1000),
  };
  console.warn(
    `bot audio underrun #${report.count} (${report.gap_ms} ms); ` +
      `jitter buffer now ${report.lead_ms} ms`,
  );
  send("playback_underrun", report);
}

/** Glitch counters of Chrome's `AudioContext.playbackStats`, or `playoutStats` in older builds. */
interface DeviceStats {
  underrunEvents?: number;
  underrunDuration?: number;
  fallbackFramesEvents?: number;
  fallbackFramesDuration?: number;
}

/** Device-level glitches: audio the output device needed but the audio thread did not render. */
export interface DeviceGlitches {
  events: number;
  durationMs: number;
}

/** Read the glitch counters of `context`, or null where the browser does not expose them. */
export function deviceGlitches(context: object): DeviceGlitches | null {
  const { playbackStats, playoutStats } = context as {
    playbackStats?: DeviceStats;
    playoutStats?: DeviceStats;
  };
  if (playbackStats?.underrunEvents !== undefined) {
    // The standard API reports seconds; the older Chrome one milliseconds.
    return {
      events: playbackStats.underrunEvents,
      durationMs: (playbackStats.underrunDuration ?? 0) * 1000,
    };
  }
  if (playoutStats?.fallbackFramesEvents !== undefined) {
    return {
      events: playoutStats.fallbackFramesEvents,
      durationMs: playoutStats.fallbackFramesDuration ?? 0,
    };
  }
  return null;
}

/** Pink noise from Paul Kellett's economy filter, faded in when it starts. */
export class ComfortNoise {
  private readonly fadeFrames: number;
  private readonly random: () => number;
  private rendered = 0;
  private b0 = 0;
  private b1 = 0;
  private b2 = 0;

  constructor(sampleRate: number, random: () => number = Math.random) {
    this.fadeFrames = Math.round(COMFORT_NOISE_FADE_SECONDS * sampleRate);
    this.random = random;
  }

  /** Next pink noise sample at full scale, before the amplitude and fade are applied. */
  next(): number {
    const white = this.random() * 2 - 1;
    this.b0 = 0.99765 * this.b0 + white * 0.099046;
    this.b1 = 0.963 * this.b1 + white * 0.2965164;
    this.b2 = 0.57 * this.b2 + white * 1.0526913;
    return (this.b0 + this.b1 + this.b2 + white * 0.1848) / 4;
  }

  /** Mix the noise into `out`. */
  add(out: Float32Array): void {
    for (let i = 0; i < out.length; i++) {
      const fade = Math.min(1, this.rendered / this.fadeFrames);
      this.rendered += 1;
      out[i] += this.next() * COMFORT_NOISE_AMPLITUDE * fade;
    }
  }
}

/** Bot audio queue for the playback worklet; time is counted in sample frames. */
export class StreamBuffer {
  private readonly sampleRate: number;
  private readonly fadeFrames: number;
  private readonly decay: number;
  private chunks: Float32Array[] = [];
  private offset = 0;
  private state: "idle" | "waiting" | "playing" = "idle";
  private startFrame = 0;
  private dryFrame = Number.NEGATIVE_INFINITY;
  private fadeInLeft = 0;
  private lastSample = 0;
  private leadFrames: number;
  private underruns = 0;
  private queued = 0;
  // Where the current reply's first audio arrived while waiting for its lead; null otherwise.
  private replyArrivedFrame: number | null = null;
  private playbackStartWait: number | null = null;
  private readonly noise: ComfortNoise | null;

  /** `comfortNoise` mixes {@link ComfortNoise} into everything rendered. */
  constructor(sampleRate: number, comfortNoise = false) {
    this.sampleRate = sampleRate;
    this.noise = comfortNoise ? new ComfortNoise(sampleRate) : null;
    this.fadeFrames = Math.max(1, Math.round(FADE_SECONDS * sampleRate));
    this.decay = Math.exp(-1 / this.fadeFrames);
    this.leadFrames = Math.round(LEAD_START_SECONDS * sampleRate);
  }

  /** Queue samples that arrived at `frame`; returns the underrun this arrival revealed, if any. */
  push(samples: Float32Array, frame: number): Underrun | null {
    if (samples.length === 0) return null;
    this.chunks.push(samples);
    this.queued += samples.length;
    if (this.state !== "idle") return null;
    let underrun: Underrun | null = null;
    const gap = frame - this.dryFrame;
    if (gap >= UNDERRUN_WINDOW_SECONDS * this.sampleRate) {
      // A new reply: jitter in an earlier one does not delay it.
      this.leadFrames = Math.round(LEAD_START_SECONDS * this.sampleRate);
      this.replyArrivedFrame = frame;
    } else {
      this.underruns += 1;
      this.leadFrames = Math.min(
        this.leadFrames + Math.round(LEAD_STEP_SECONDS * this.sampleRate),
        Math.round(LEAD_MAX_SECONDS * this.sampleRate),
      );
      underrun = {
        count: this.underruns,
        gapSeconds: gap / this.sampleRate,
        leadSeconds: this.leadFrames / this.sampleRate,
      };
    }
    this.state = "waiting";
    this.startFrame = frame + this.leadFrames;
    return underrun;
  }

  /** Drop queued audio for an interruption; what is playing decays instead of stopping dead. */
  clear(): void {
    this.chunks = [];
    this.queued = 0;
    this.offset = 0;
    this.state = "idle";
    this.dryFrame = Number.NEGATIVE_INFINITY;
    this.leadFrames = Math.round(LEAD_START_SECONDS * this.sampleRate);
    this.replyArrivedFrame = null;
  }

  /**
   * Seconds the last reply waited from its first audio to playing, once per reply; null when
   * no reply started playing since the last call. Playback resuming after an underrun is not
   * a start.
   */
  takePlaybackStart(): number | null {
    const wait = this.playbackStartWait;
    this.playbackStartWait = null;
    return wait;
  }

  /** Bot audio frames queued and not yet played. */
  get queuedFrames(): number {
    return this.queued;
  }

  /** The player's state as a number: 0 idle, 1 waiting for its lead, 2 playing. */
  get stateCode(): PlayerState {
    return this.state === "idle" ? 0 : this.state === "waiting" ? 1 : 2;
  }

  /** Fill `out` with the samples due from `frame` on, comfort noise included. */
  render(out: Float32Array, frame: number): void {
    this.renderBot(out, frame);
    this.addNoise(out);
  }

  /** Mix comfort noise, if enabled, into `out`. */
  addNoise(out: Float32Array): void {
    this.noise?.add(out);
  }

  /** Fill `out` with the bot audio due from `frame` on, without comfort noise. */
  renderBot(out: Float32Array, frame: number): void {
    for (let i = 0; i < out.length; i++) {
      if (this.state === "waiting" && frame + i >= this.startFrame) {
        this.state = "playing";
        this.fadeInLeft = this.fadeFrames;
        if (this.replyArrivedFrame !== null) {
          this.playbackStartWait = (frame + i - this.replyArrivedFrame) / this.sampleRate;
          this.replyArrivedFrame = null;
        }
      }
      const chunk = this.chunks[0];
      if (this.state === "playing" && chunk) {
        let sample = chunk[this.offset];
        if (this.fadeInLeft > 0) {
          sample *= 1 - this.fadeInLeft / this.fadeFrames;
          this.fadeInLeft -= 1;
        }
        this.offset += 1;
        this.queued -= 1;
        if (this.offset === chunk.length) {
          this.chunks.shift();
          this.offset = 0;
        }
        out[i] = sample;
        this.lastSample = sample;
        continue;
      }
      if (this.state === "playing") {
        this.state = "idle";
        this.dryFrame = frame + i;
      }
      this.lastSample *= this.decay;
      out[i] = this.lastSample;
    }
  }
}
