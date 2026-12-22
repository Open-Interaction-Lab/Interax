import { type CaptureBatch, PlaybackCapture } from "./playback-capture";
import { StreamBuffer } from "./stream-buffer";

// Globals of AudioWorkletGlobalScope, which the DOM lib does not declare.
declare const sampleRate: number;
declare const currentFrame: number;
declare class AudioWorkletProcessor {
  constructor(options: AudioWorkletNodeOptions);
  readonly port: MessagePort;
}
declare function registerProcessor(name: string, processor: typeof AudioWorkletProcessor): void;

/** A finished capture batch, posted to the page next to underrun reports. */
export interface CaptureMessage {
  kind: "capture";
  batch: CaptureBatch;
}

/** A reply started playing `waitSeconds` after its first audio arrived. */
export interface PlaybackStartedMessage {
  kind: "playback_started";
  waitSeconds: number;
}

/**
 * Plays bot audio posted as Float32Array chunks; posts "clear" to interrupt.
 * `processorOptions.comfortNoise` adds comfort noise to the output;
 * `processorOptions.capture` records what is rendered and accepts "mark" for a heard glitch.
 */
class StreamPlayer extends AudioWorkletProcessor {
  private readonly buffer: StreamBuffer;
  private readonly capture: PlaybackCapture | null;

  constructor(options: AudioWorkletNodeOptions) {
    super(options);
    this.buffer = new StreamBuffer(sampleRate, options.processorOptions.comfortNoise);
    this.capture = options.processorOptions.capture ? new PlaybackCapture(sampleRate) : null;
    this.port.onmessage = (event: MessageEvent<Float32Array | "clear" | "mark">) => {
      if (event.data === "clear") {
        this.buffer.clear();
        return;
      }
      if (event.data === "mark") {
        this.capture?.mark(currentFrame);
        return;
      }
      this.capture?.push(currentFrame, event.data.length);
      const underrun = this.buffer.push(event.data, currentFrame);
      if (underrun) this.port.postMessage(underrun);
    };
  }

  process(_inputs: Float32Array[][], outputs: Float32Array[][]): boolean {
    const out = outputs[0][0];
    this.buffer.renderBot(out, currentFrame);
    const waitSeconds = this.buffer.takePlaybackStart();
    if (waitSeconds !== null) {
      const message: PlaybackStartedMessage = { kind: "playback_started", waitSeconds };
      this.port.postMessage(message);
    }
    const batch = this.capture?.quantum(
      currentFrame,
      out,
      this.buffer.queuedFrames,
      this.buffer.stateCode,
    );
    if (batch) {
      const message: CaptureMessage = { kind: "capture", batch };
      this.port.postMessage(message, [batch.pcm]);
    }
    this.buffer.addNoise(out);
    return true;
  }
}

registerProcessor("stream-player", StreamPlayer);
