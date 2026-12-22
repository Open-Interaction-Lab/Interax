/**
 * View model of saved conversations: record turns as transcript entries, history times, the
 * main button label and the session URL, and the search cards of a live one. No DOM, so it runs
 * under `node --test`.
 */

import type { JobView } from "./job-view";
import type { StateView } from "./task-view";

export interface Turn {
  role: "user" | "assistant" | "delegation";
  /** What was said, or a delegation's goal. */
  text: string;
  a2a_result?: {agent: string; task_id?: string; context_id?: string} | null;
}

/** A record as returned by `GET conversations/{id}`. */
export interface ConversationRecord {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  turns: Turn[];
  jobs?: JobView[];
}

/** One entry of `GET conversations`, most recently updated first. */
export interface ConversationSummary {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  num_turns: number;
}

export type TranscriptEntry =
  | { kind: "user" | "bot"; text: string }
  | { kind: "delegation"; goal: string; a2a?: Turn["a2a_result"] };

/** The transcript lines and delegation cards that show a saved conversation's turns. */
export function transcriptEntries(turns: readonly Turn[]): TranscriptEntry[] {
  return turns.map((turn) => {
    if (turn.role === "delegation") {
      return { kind: "delegation", goal: turn.text, ...(turn.a2a_result ? {a2a: turn.a2a_result} : {}) };
    }
    return { kind: turn.role === "user" ? "user" : "bot", text: turn.text };
  });
}

/** `ws-client?conversation=<id>` resolved against the page URL, so a path prefix is kept. */
export function conversationSocketUrl(pageUrl: string, id: string): string {
  const url = new URL("ws-client", pageUrl);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  url.searchParams.set("conversation", id);
  return url.href;
}

function twoDigits(value: number): string {
  return String(value).padStart(2, "0");
}

/** "今天 14:03" for a time today, "10-28 14:03" otherwise; local time. */
export function historyTime(iso: string, now: Date): string {
  const time = new Date(iso);
  const clock = `${twoDigits(time.getHours())}:${twoDigits(time.getMinutes())}`;
  if (time.toDateString() === now.toDateString()) return `今天 ${clock}`;
  return `${twoDigits(time.getMonth() + 1)}-${twoDigits(time.getDate())} ${clock}`;
}

/** The main button: 结束 while connected, 继续 for a started conversation, 连接 for a new one. */
export function connectLabel(connected: boolean, started: boolean): string {
  if (connected) return "结束";
  return started ? "继续" : "连接";
}

/**
 * A search the bot made: opened by the call's in-progress event, settled by its stop and the
 * server's `web-search` message, which may come in either order. Times are page milliseconds.
 */
export interface SearchCard {
  startedAt: number;
  stoppedAt: number | null;
  cancelled: boolean;
  /** The server's outcome: `ok`, `empty`, `timeout` or `failed`; null until it arrives. */
  outcome: string | null;
}

/** The badge of a search card: searching, done with its time, nothing found, failed or cancelled. */
export function searchCardView(card: SearchCard): StateView {
  if (card.cancelled) return { label: "已取消", tone: "neutral", icon: "–" };
  if (card.stoppedAt === null) return { label: "搜索中", tone: "running", icon: "◔" };
  if (card.outcome === "empty") return { label: "没找到", tone: "neutral", icon: "–" };
  if (card.outcome === "timeout" || card.outcome === "failed") {
    return { label: "失败", tone: "fail", icon: "✕" };
  }
  const seconds = (card.stoppedAt - card.startedAt) / 1000;
  return { label: `完成 ${seconds.toFixed(1)} s`, tone: "ok", icon: "✓" };
}
