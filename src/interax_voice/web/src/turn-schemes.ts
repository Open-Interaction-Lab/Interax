/** The end-of-turn and barge-in schemes a URL asks for, and how the page shows a session's. */

export const EOT_SCHEMES = ["smartturn", "voxturn"] as const;
export const BARGE_IN_SCHEMES = ["lexicon", "voxturn"] as const;
export type EotScheme = (typeof EOT_SCHEMES)[number];
export type BargeInScheme = (typeof BARGE_IN_SCHEMES)[number];

export interface TurnSchemes {
  eot: EotScheme;
  barge_in: BargeInScheme;
}

export const SCHEME_NAMES: Record<EotScheme | BargeInScheme | "model", string> = {
  smartturn: "SmartTurn",
  lexicon: "词表",
  voxturn: "VoxTurn",
  model: "实时模型",
};

const ENGLISH_SCHEME_NAMES: Record<keyof typeof SCHEME_NAMES, string> = {
  smartturn: "SmartTurn",
  lexicon: "Lexicon",
  voxturn: "VoxTurn",
  model: "Realtime model",
};

export function englishSchemeNames(status: string): string {
  for (const key of Object.keys(SCHEME_NAMES) as (keyof typeof SCHEME_NAMES)[]) {
    status = status.replaceAll(SCHEME_NAMES[key], ENGLISH_SCHEME_NAMES[key]);
  }
  return status;
}

/**
 * The schemes to ask for: `?eot=` / `?barge_in=` in the page URL, for comparing schemes. A
 * scheme the URL leaves out is not sent, so the session gets the server's configured one. An
 * unknown URL value is an error, so the page never connects with a scheme the user did not
 * ask for.
 */
export function pickSchemes(search: string): Partial<TurnSchemes> | { error: string } {
  const params = new URLSearchParams(search);
  const eot = params.get("eot");
  const bargeIn = params.get("barge_in");
  if (eot !== null && !isEot(eot)) return { error: `地址里的判停方案 eot=${eot} 不存在` };
  if (bargeIn !== null && !isBargeIn(bargeIn)) {
    return { error: `地址里的打断方案 barge_in=${bargeIn} 不存在` };
  }
  const schemes: Partial<TurnSchemes> = {};
  if (eot !== null) schemes.eot = eot;
  if (bargeIn !== null) schemes.barge_in = bargeIn;
  return schemes;
}

function isEot(value: string): value is EotScheme {
  return (EOT_SCHEMES as readonly string[]).includes(value);
}

function isBargeIn(value: string): value is BargeInScheme {
  return (BARGE_IN_SCHEMES as readonly string[]).includes(value);
}

interface LayerReport {
  scheme: string;
  requested: string;
  fallback: boolean;
}

/** The server's `turn-schemes` message as one status line, or null for another message. */
export function schemesLabel(message: unknown): string | null {
  const data = message as Record<string, unknown> | null;
  if (data?.type !== "turn-schemes") return null;
  const eot = data.eot as LayerReport;
  const bargeIn = data.barge_in as LayerReport;
  return `判停 ${layerLabel(eot)} · 打断 ${layerLabel(bargeIn)}`;
}

function layerLabel(layer: LayerReport): string {
  const name = (scheme: string) => SCHEME_NAMES[scheme as EotScheme | BargeInScheme] ?? scheme;
  if (layer.fallback) return `${name(layer.requested)} 不可用，已用 ${name(layer.scheme)}`;
  return name(layer.scheme);
}
