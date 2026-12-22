/** The per-session options the page offers before connecting, and how it shows a session's. */

export const MEMORY_AUDIO = ["off", "emotion", "voiceprint", "both"] as const;
export type MemoryAudio = (typeof MEMORY_AUDIO)[number];
export const MEMORY_AUDIO_NAMES: Record<MemoryAudio, string> = {
  off: "关",
  emotion: "情绪",
  voiceprint: "声纹",
  both: "都开",
};

export const RECORD = ["on", "off"] as const;
export type RecordChoice = (typeof RECORD)[number];

export function isOneOf<T extends string>(values: readonly T[], value: string): value is T {
  return (values as readonly string[]).includes(value);
}

// Each option's URL parameter and its name in error messages.
const OPTION_NAMES = { memory_audio: "语音记忆", record: "录制" } as const;

/**
 * The value of an option to connect with: `?<param>=` in the page URL wins over the page's
 * choice (its control, stored for the next visit), which wins over `serverDefault`. An
 * unknown URL value is an error; an unknown stored value is ignored. Null when there is
 * neither a choice nor a known `serverDefault`: the connection leaves the option to the server.
 */
export function pickOption<T extends string>(
  search: string,
  param: keyof typeof OPTION_NAMES,
  values: readonly T[],
  chosen: string | null,
  serverDefault: T | null,
): T | null | { error: string } {
  const fromUrl = new URLSearchParams(search).get(param);
  if (fromUrl !== null) {
    return isOneOf(values, fromUrl)
      ? fromUrl
      : { error: `地址里的${OPTION_NAMES[param]} ${param}=${fromUrl} 不存在` };
  }
  return chosen !== null && isOneOf(values, chosen) ? chosen : serverDefault;
}

/** A session's `memory_audio` report in the server's `turn-schemes` message. */
export interface MemoryAudioReport {
  requested: MemoryAudio;
  effective: MemoryAudio;
  state: "off" | "loading" | "on" | "unavailable";
  // Why the audio layer is unavailable; empty otherwise.
  error: string;
}

/** The report as part of the status line, or null for a message without one. */
export function memoryAudioLabel(report: MemoryAudioReport | undefined): string | null {
  if (report === undefined) return null;
  const name = MEMORY_AUDIO_NAMES[report.requested] ?? report.requested;
  if (report.state === "loading") return `语音记忆 ${name}（加载中，暂用纯文字）`;
  if (report.state === "unavailable") return `语音记忆 ${name} 不可用，已用纯文字`;
  return `语音记忆 ${MEMORY_AUDIO_NAMES[report.effective] ?? report.effective}`;
}

/** A session's `record` report in the server's `turn-schemes` message. */
export interface RecordReport {
  requested: RecordChoice;
  effective: RecordChoice;
  // Why a requested recording is not running; empty otherwise.
  error: string;
}

/** The report as part of the status line, or null for a message without one. */
export function recordLabel(report: RecordReport | undefined): string | null {
  if (report === undefined) return null;
  if (report.effective === "on") return "录制中";
  return report.requested === "on" ? "录制失败，未录制" : "未录制";
}
