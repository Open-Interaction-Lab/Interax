/** The VAD and VoxTurn settings a session may override, and how the page picks them. */

export interface SettingSpec {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  integer?: boolean;
}

// Bounds match TurnConfig's; the server checks them again.
export const SETTINGS: SettingSpec[] = [
  { key: "vad_start_secs", label: "VAD 开口时长 (s)", min: 0.05, max: 1, step: 0.05 },
  { key: "vad_stop_secs", label: "VAD 静音时长 (s)", min: 0.05, max: 2, step: 0.05 },
  { key: "voxturn_eot_threshold", label: "判停阈值", min: 0, max: 1, step: 0.05 },
  { key: "voxturn_recheck_s", label: "静音重判间隔 (s)", min: 0, max: 2, step: 0.05 },
  { key: "voxturn_incomplete_timeout_s", label: "没说完最多等 (s)", min: 0.2, max: 10, step: 0.1 },
  { key: "voxturn_barge_interval_s", label: "打断询问间隔 (s)", min: 0.05, max: 1, step: 0.05 },
  { key: "voxturn_barge_threshold", label: "打断阈值", min: 0, max: 1, step: 0.05 },
  { key: "voxturn_barge_consecutive", label: "打断连续次数", min: 1, max: 10, step: 1, integer: true },
];

export type Settings = Record<string, number>;

/**
 * The settings to connect with. Only overrides are sent: a value in the page URL
 * (`?vad_stop_secs=0.1`) wins over the stored one; settings without either follow the
 * server's configuration. A URL value that is not a number in range is an error.
 */
export function pickSettings(
  search: string,
  stored: Record<string, string | null>,
): { overrides: Settings } | { error: string } {
  const params = new URLSearchParams(search);
  const overrides: Settings = {};
  for (const spec of SETTINGS) {
    const fromUrl = params.get(spec.key);
    if (fromUrl !== null) {
      const value = Number(fromUrl);
      if (!inRange(spec, value)) {
        const range = spec.integer ? `${spec.min}–${spec.max} 的整数` : `${spec.min}–${spec.max} 之间`;
        return { error: `地址里的 ${spec.key}=${fromUrl} 不在 ${range}` };
      }
      overrides[spec.key] = value;
      continue;
    }
    const fromStore = stored[spec.key];
    if (fromStore !== null && fromStore !== undefined && inRange(spec, Number(fromStore))) {
      overrides[spec.key] = Number(fromStore);
    }
  }
  return { overrides };
}

export function inRange(spec: SettingSpec, value: number): boolean {
  return Number.isFinite(value) && value >= spec.min && value <= spec.max &&
    (!spec.integer || Number.isInteger(value));
}

/** The settings a session reports it runs with, as one line. */
export function settingsLine(settings: Settings): string {
  return SETTINGS.filter((spec) => spec.key in settings)
    .map((spec) => `${spec.label.replace(/ \(s\)$/, "")} ${settings[spec.key]}${spec.label.endsWith("(s)") ? " s" : ""}`)
    .join(" · ");
}
