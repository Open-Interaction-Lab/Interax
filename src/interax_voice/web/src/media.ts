import type {
  MediaSupport,
  PipecatClientOptions,
  RTVIEventCallbacks,
  Tracks,
} from "@pipecat-ai/client-js";
import type { CaptureBatch } from "./playback-capture";
import type { CaptureMessage, PlaybackStartedMessage } from "./player-worklet";
import { type DeviceGlitches, deviceGlitches, type Underrun } from "./stream-buffer";
import { pcmLevel } from "./voice-state";

export const RECORDER_SAMPLE_RATE = 16000;
export const PLAYER_SAMPLE_RATE = 24000;
// How often the player's device glitch counters are read.
const PLAYBACK_STATS_POLL_MS = 2000;

/** Data of the `playback_stats` client message: the player's device setup, then each glitch. */
export type PlaybackStats =
  | {
      kind: "start";
      sample_rate: number;
      base_latency_ms: number;
      output_latency_ms: number;
      glitch_counters: boolean;
    }
  | { kind: "glitch"; events: number; duration_ms: number; total_events: number };
const RECORDER_CHUNK_SAMPLES = 320; // 20 ms at 16 kHz
// Bot audio plays through an AudioWorklet jitter buffer (src/player-worklet.ts, built next to
// main.js), resolved against the page so it also works behind a path prefix.
const PLAYER_WORKLET_URL = new URL("player-worklet.js", location.href).href;

const MIC_CONSTRAINTS: MediaTrackConstraints = {
  echoCancellation: true,
  noiseSuppression: true,
  autoGainControl: true,
  channelCount: 1,
};

const RECORDER_WORKLET_URL = URL.createObjectURL(
  new Blob(
    [
      `class PcmRecorder extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.chunkSamples = options.processorOptions.chunkSamples;
    this.chunk = new Int16Array(this.chunkSamples);
    this.length = 0;
  }
  process(inputs) {
    const samples = inputs[0][0];
    if (samples) {
      for (let i = 0; i < samples.length; i++) {
        const s = Math.max(-1, Math.min(1, samples[i]));
        this.chunk[this.length++] = s < 0 ? s * 0x8000 : s * 0x7fff;
        if (this.length === this.chunkSamples) {
          this.port.postMessage(this.chunk.buffer, [this.chunk.buffer]);
          this.chunk = new Int16Array(this.chunkSamples);
          this.length = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor("pcm-recorder", PcmRecorder);`,
    ],
    { type: "application/javascript" },
  ),
);

/**
 * Media manager for WebSocketTransport: 16 kHz PCM16 microphone capture and 24 kHz playback.
 *
 * The bundled managers cannot pass getUserMedia constraints, and the Daily one loads code
 * from Daily's CDN; this one requests echo cancellation, noise suppression and AGC.
 */
/** How loud the system plays while the user is heard over it, and how fast it gets there. */
export const DUCKED_VOLUME = 0.3;
const DUCK_RAMP_S = 0.04;

export class MicMediaManager {
  private readonly onUnderrun: (underrun: Underrun) => void;
  private readonly onPlaybackStats: (stats: PlaybackStats) => void;
  private readonly onPlaybackStarted: (waitMs: number) => void;
  private readonly onCapture: ((batch: CaptureBatch) => void) | null;
  private statsTimer: number | undefined;
  private glitches: DeviceGlitches = { events: 0, durationMs: 0 };
  private callbacks: RTVIEventCallbacks = {};
  private userAudioCallback: (data: ArrayBuffer) => void = () => {};
  private micEnabled = true;
  private recording = false;
  private stream: MediaStream | null = null;
  private recorderContext: AudioContext | null = null;
  private playerContext: AudioContext | null = null;
  private player: AudioWorkletNode | null = null;
  private volume: GainNode | null = null;
  private mic: MediaDeviceInfo | Record<string, never> = {};

  /**
   * `onUnderrun` receives each bot audio underrun the playback jitter buffer reports;
   * `onPlaybackStats` the player's device setup on connect and each device-level glitch;
   * `onPlaybackStarted` how long each reply waited from its first audio to playing;
   * `onCapture`, when given, about a second at a time of what the player rendered.
   */
  constructor(
    onUnderrun: (underrun: Underrun) => void,
    onPlaybackStats: (stats: PlaybackStats) => void,
    onPlaybackStarted: (waitMs: number) => void,
    onCapture: ((batch: CaptureBatch) => void) | null,
    private readonly lifetime: AbortSignal,
  ) {
    this.onUnderrun = onUnderrun;
    this.onPlaybackStats = onPlaybackStats;
    this.onPlaybackStarted = onPlaybackStarted;
    this.onCapture = onCapture;
  }

  setUserAudioCallback(callback: (data: ArrayBuffer) => void): void {
    this.userAudioCallback = callback;
  }

  setClientOptions(options: PipecatClientOptions): void {
    this.callbacks = options.callbacks ?? {};
    this.micEnabled = options.enableMic ?? true;
  }

  async initialize(): Promise<void> {
    this.lifetime.throwIfAborted();
    if (this.stream) return;
    await this.openMic(undefined);
    this.lifetime.throwIfAborted();
    const context = new AudioContext({ sampleRate: PLAYER_SAMPLE_RATE });
    this.playerContext = context;
    await context.audioWorklet.addModule(PLAYER_WORKLET_URL);
    this.lifetime.throwIfAborted();
    // `?noise=off` plays digital silence between replies.
    const comfortNoise = new URLSearchParams(location.search).get("noise") !== "off";
    const player = new AudioWorkletNode(context, "stream-player", {
      numberOfInputs: 0,
      outputChannelCount: [1],
      processorOptions: { comfortNoise, capture: this.onCapture !== null },
    });
    player.port.onmessage = (
      event: MessageEvent<Underrun | CaptureMessage | PlaybackStartedMessage>,
    ) => {
      const data = event.data;
      if (!("kind" in data)) this.onUnderrun(data);
      else if (data.kind === "capture") this.onCapture?.(data.batch);
      else this.onPlaybackStarted(Math.round(data.waitSeconds * 1000));
    };
    // Everything played passes one volume, which is turned down while the user is being heard.
    const volume = context.createGain();
    player.connect(volume);
    volume.connect(context.destination);
    this.player = player;
    this.volume = volume;
    const mics = await this.getAllMics();
    this.lifetime.throwIfAborted();
    this.callbacks.onAvailableMicsUpdated?.(mics);
  }

  /** Play quietly while it is being settled whether the user is interrupting, or as before. */
  duck(on: boolean): void {
    const context = this.playerContext;
    if (!this.volume || !context) return;
    this.volume.gain.cancelScheduledValues(context.currentTime);
    this.volume.gain.setTargetAtTime(on ? DUCKED_VOLUME : 1, context.currentTime, DUCK_RAMP_S);
  }

  async connect(): Promise<void> {
    this.lifetime.throwIfAborted();
    if (!this.stream) await this.initialize();
    this.lifetime.throwIfAborted();
    this.recording = true;
    await Promise.all([this.recorderContext?.resume(), this.playerContext?.resume()]);
    this.lifetime.throwIfAborted();
    const context = this.playerContext;
    if (!context) return;
    this.glitches = deviceGlitches(context) ?? { events: 0, durationMs: 0 };
    // Reported from the first poll: the transport is not ready to send while connecting.
    let started = false;
    clearInterval(this.statsTimer);
    this.statsTimer = window.setInterval(() => {
      if (!started) {
        started = true;
        this.onPlaybackStats({
          kind: "start",
          sample_rate: context.sampleRate,
          base_latency_ms: Math.round(context.baseLatency * 1000),
          output_latency_ms: Math.round(context.outputLatency * 1000),
          glitch_counters: deviceGlitches(context) !== null,
        });
      }
      const now = deviceGlitches(context);
      if (!now || now.events <= this.glitches.events) return;
      this.onPlaybackStats({
        kind: "glitch",
        events: now.events - this.glitches.events,
        duration_ms: Math.round(now.durationMs - this.glitches.durationMs),
        total_events: now.events,
      });
      this.glitches = now;
    }, PLAYBACK_STATS_POLL_MS);
  }

  async disconnect(): Promise<void> {
    this.recording = false;
    clearInterval(this.statsTimer);
    await this.interruptBotAudio();
    await this.closeMic();
    const player = this.playerContext;
    this.playerContext = null;
    this.player = null;
    this.volume = null;
    await player?.close();
  }

  /** Mark a glitch the user heard at the current playback position (capture only). */
  markGlitch(): void {
    this.player?.port.postMessage("mark");
  }

  async interruptBotAudio(): Promise<void> {
    this.player?.port.postMessage("clear");
  }

  bufferBotAudio(data: Int16Array): void {
    if (!this.player || data.length === 0) return;
    const samples = new Float32Array(data.length);
    for (let i = 0; i < data.length; i++) samples[i] = data[i] / 0x8000;
    this.player.port.postMessage(samples, [samples.buffer]);
  }

  async getAllMics(): Promise<MediaDeviceInfo[]> {
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices.filter((device) => device.kind === "audioinput");
  }

  async getAllCams(): Promise<MediaDeviceInfo[]> {
    return [];
  }

  async getAllSpeakers(): Promise<MediaDeviceInfo[]> {
    return [];
  }

  async updateMic(micId: string): Promise<void> {
    await this.closeMic();
    await this.openMic(micId);
  }

  updateCam(): void {}

  /** Playback always uses the default output device. */
  updateSpeaker(): void {}

  get selectedMic(): MediaDeviceInfo | Record<string, never> {
    return this.mic;
  }

  get selectedSpeaker(): Record<string, never> {
    return {};
  }

  enableMic(enable: boolean): void {
    this.micEnabled = enable;
    for (const track of this.stream?.getAudioTracks() ?? []) track.enabled = enable;
  }

  get isMicEnabled(): boolean {
    return this.micEnabled;
  }

  tracks(): Tracks {
    return { local: { audio: this.stream?.getAudioTracks()[0] } };
  }

  get mediaSupport(): MediaSupport {
    return { mic: true, cam: false, screenShare: false };
  }

  private async openMic(deviceId: string | undefined): Promise<void> {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: deviceId ? { ...MIC_CONSTRAINTS, deviceId: { exact: deviceId } } : MIC_CONSTRAINTS,
    });
    if (this.lifetime.aborted) {
      for (const track of stream.getTracks()) track.stop();
      this.lifetime.throwIfAborted();
    }
    this.stream = stream;
    const track = stream.getAudioTracks()[0];
    track.enabled = this.micEnabled;
    const context = new AudioContext({ sampleRate: RECORDER_SAMPLE_RATE });
    this.recorderContext = context;
    await context.audioWorklet.addModule(RECORDER_WORKLET_URL);
    this.lifetime.throwIfAborted();
    const recorder = new AudioWorkletNode(context, "pcm-recorder", {
      numberOfOutputs: 0,
      processorOptions: { chunkSamples: RECORDER_CHUNK_SAMPLES },
    });
    recorder.port.onmessage = (event: MessageEvent<ArrayBuffer>) => {
      const live = this.recording && this.micEnabled;
      // One level per 20 ms chunk; a muted or idle mic reads as silence.
      this.callbacks.onLocalAudioLevel?.(live ? pcmLevel(new Int16Array(event.data)) : 0);
      if (live) this.userAudioCallback(event.data);
    };
    context.createMediaStreamSource(stream).connect(recorder);
    const selectedId = track.getSettings().deviceId;
    const mic = (await this.getAllMics()).find((device) => device.deviceId === selectedId);
    this.lifetime.throwIfAborted();
    this.mic = mic ?? {};
    if (mic) this.callbacks.onMicUpdated?.(mic);
    this.callbacks.onTrackStarted?.(track, { id: "local", name: "", local: true });
  }

  private async closeMic(): Promise<void> {
    for (const track of this.stream?.getTracks() ?? []) track.stop();
    const recorder = this.recorderContext;
    this.stream = null;
    this.recorderContext = null;
    await recorder?.close();
  }
}
