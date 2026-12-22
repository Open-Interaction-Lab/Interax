import { PipecatClient, RTVIEvent, type RTVIEventCallbacks } from "@pipecat-ai/client-js";
import { WebSocketTransport } from "@pipecat-ai/websocket-transport";
import { MicMediaManager, PLAYER_SAMPLE_RATE, RECORDER_SAMPLE_RATE } from "./media";
import type { CaptureBatch } from "./playback-capture";
import { reportUnderrun } from "./stream-buffer";

type GuardCallback = <Args extends unknown[]>(
  callback: (...args: Args) => void,
) => (...args: Args) => void;

/** Each retired client can finish clearing its own devices without publishing UI events. */
export function createVoiceClient(
  callbacks: (guard: GuardCallback) => RTVIEventCallbacks,
  uploadCapture: ((id: string, batch: CaptureBatch) => void) | null,
) {
  const lifetime = new AbortController();
  const guard: GuardCallback = (callback) => (...args) => {
    if (!lifetime.signal.aborted) callback(...args);
  };
  let captureId = "";
  const media = new MicMediaManager(
    guard((underrun) => reportUnderrun(underrun, (type, data) => client.sendClientMessage(type, data))),
    guard((stats) => client.sendClientMessage("playback_stats", stats)),
    guard((waitMs) => client.sendClientMessage("playback_started", { wait_ms: waitMs })),
    uploadCapture ? guard((batch) => uploadCapture(captureId, batch)) : null,
    lifetime.signal,
  );
  const client = new PipecatClient({
    transport: new WebSocketTransport({
      mediaManager: media,
      recorderSampleRate: RECORDER_SAMPLE_RATE,
      playerSampleRate: PLAYER_SAMPLE_RATE,
    }),
    enableMic: true,
    enableCam: false,
    callbacks: callbacks(guard),
  });

  let cleanup = Promise.resolve();

  function retire(): Promise<void> {
    lifetime.abort();
    cleanup = cleanup.then(() => disconnectVoiceClient(client)).catch((error: unknown) => {
      console.warn("disconnect after failed connect", error);
    });
    return cleanup;
  }

  return {
    client,
    media,
    retire,
    async initDevices(): Promise<void> {
      const { signal } = lifetime;
      signal.throwIfAborted();
      const devices = client.initDevices().finally(async () => {
        if (signal.aborted) await retire();
      });
      // The permission prompt may stay open after the attempt has ended.
      let cancelled!: () => void;
      const cancellation = new Promise<never>((_, reject) => {
        cancelled = () => reject(signal.reason);
        signal.addEventListener("abort", cancelled, { once: true });
      });
      try {
        await Promise.race([devices, cancellation]);
      } finally {
        signal.removeEventListener("abort", cancelled);
      }
    },
    async connect(wsUrl: string): Promise<void> {
      try {
        await client.connect({ wsUrl });
      } finally {
        if (lifetime.signal.aborted) await retire();
      }
    },
    setCaptureId: (id: string) => { captureId = id; },
  };
}

export async function disconnectVoiceClient(client: PipecatClient): Promise<void> {
  if (client.state === "disconnecting") {
    await new Promise<void>((resolve) => client.once(RTVIEvent.Disconnected, resolve));
  } else if (client.state !== "disconnected") {
    await client.disconnect();
  }
}
