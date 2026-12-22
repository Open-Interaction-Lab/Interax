/**
 * View model of the memory panel: the `memory_hits` server message and the `GET memory`
 * list turned into rows. No DOM, so it runs under `node --test`.
 */

export type MemoryStatus = "disabled" | "starting" | "ready" | "clearing" | "error";

/** Present on facts only while the memory's audio layer is on. */
export interface FactAudio {
  /** The enrolled speaker (`speaker_<n>`) the fact belongs to; `null` when it is shared. */
  speaker?: string | null;
  /** The turn's emotion label; empty when it sounded neutral. */
  emotion?: string;
}

/** A left-brain fact as listed by `GET memory`. */
export interface MemoryFact extends FactAudio {
  id: string;
  text: string;
  date: string;
  slot: string;
  hit: boolean;
}

/** A right-brain profile note as listed by `GET memory`. */
export interface ProfileNote {
  id: string;
  content: string;
  slot: string;
  hit: boolean;
}

export interface MemoryList {
  status: MemoryStatus;
  space?: string;
  left?: MemoryFact[];
  right?: ProfileNote[];
}

/** The `memory_hits` server message sent once the bot starts speaking. */
export interface MemoryHits {
  type: "memory_hits";
  route: string;
  left: ({ id: string; text: string; date: string; score: number } & FactAudio)[];
  right: { content: string; slot: string }[];
  /** With voiceprint on: the speaker recognized in this turn's voice, `null` when unknown. */
  speaker?: string | null;
}

export interface Row {
  key: string;
  text: string;
  detail: string;
  highlighted: boolean;
}

export interface MemoryView {
  /** Shown instead of the lists when memory is not ready, or when the space is empty. */
  notice: string | null;
  /** Delete and clear are offered only while the space is ready. */
  editable: boolean;
  hits: Row[];
  facts: Row[];
  notes: Row[];
  summary: string;
}

const SLOT_LABELS: Record<string, string> = {
  work: "工作",
  finance: "财务",
  relationships: "人际",
  health: "健康",
  goals: "目标",
  daily_life: "日常",
  knowledge: "知识",
};

const STATUS_NOTICES: Record<Exclude<MemoryStatus, "ready">, string> = {
  disabled: "记忆未启用",
  starting: "记忆正在加载",
  clearing: "正在清空记忆",
  error: "记忆不可用",
};

/** Returns the message when `data` is a `memory_hits` server message, otherwise `null`. */
export function parseMemoryHits(data: unknown): MemoryHits | null {
  const message = data as Partial<MemoryHits> | null;
  return message?.type === "memory_hits" ? (message as MemoryHits) : null;
}

function joinDetail(...parts: string[]): string {
  return parts.filter(Boolean).join(" · ");
}

/** `speaker_2` → `说话人 2`; a shared fact gets no label. */
function speakerLabel(speaker: string | null | undefined): string {
  return speaker ? `说话人 ${speaker.replace(/^speaker_/, "")}` : "";
}

function audioDetail(fact: FactAudio): string {
  return joinDetail(speakerLabel(fact.speaker), fact.emotion ?? "");
}

/** Builds the panel rows; `hits` highlights this turn's facts in the full list too. */
export function memoryView(list: MemoryList | null, hits: MemoryHits | null): MemoryView {
  const hitIds = new Set(hits?.left.map((fact) => fact.id) ?? []);
  const hitRows: Row[] = [
    ...(hits?.left ?? []).map((fact) => ({
      key: `fact:${fact.id}`,
      text: fact.text,
      detail: joinDetail(fact.date, `相关度 ${fact.score.toFixed(2)}`, audioDetail(fact)),
      highlighted: true,
    })),
    ...(hits?.right ?? []).map((note, index) => ({
      key: `note:${index}`,
      text: note.content,
      detail: note.slot,
      highlighted: true,
    })),
  ];
  const status = list?.status ?? "starting";
  const facts: Row[] = (list?.left ?? []).map((fact) => ({
    key: fact.id,
    text: fact.text,
    detail: joinDetail(fact.date, SLOT_LABELS[fact.slot] ?? fact.slot, audioDetail(fact)),
    highlighted: fact.hit || hitIds.has(fact.id),
  }));
  const notes: Row[] = (list?.right ?? []).map((note) => ({
    key: note.id,
    text: note.content,
    detail: note.slot,
    highlighted: note.hit,
  }));
  let notice: string | null = null;
  if (status !== "ready") notice = STATUS_NOTICES[status];
  else if (!facts.length && !notes.length) notice = "还没有记忆";
  const speaker =
    hits && "speaker" in hits ? `（${speakerLabel(hits.speaker) || "未认出说话人"}）` : "";
  const summary =
    status === "disabled"
      ? "记忆未启用"
      : joinDetail(`${facts.length} 条事实`, `${notes.length} 条画像`) +
        (hitRows.length ? `，本轮用到 ${hitRows.length} 条${speaker}` : "");
  return { notice, editable: status === "ready", hits: hitRows, facts, notes, summary };
}
