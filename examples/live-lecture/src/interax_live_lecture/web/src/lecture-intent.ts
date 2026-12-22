import {
  intentStatusPill, intentView, type IntentView,
} from "../../../../../../src/interax_voice/web/src/intent-view.ts";
import { translateUi } from "../../../../../../src/interax_voice/web/src/language.ts";
import type { mountVoiceShell } from "../../../../../../src/interax_voice/web/src/shell/shell-view";

const DEFAULT_TITLE = "提前准备";
const STATUS_FALLBACKS = new Map([
  ["正在准备", "正在后台准备补充内容，就绪后可随时上板讲解。"],
  ["资料已备好", "后台补充内容已准备好，需要时可直接放到黑板上讲。"],
  ["主对话已接手", "已交由当前课堂主对话处理，后台继续观察后续需求。"],
  ["准备已停止", "此前后台预备已停止，不再占用当前课堂。"],
  ["准备未完成", "刚才的后台预备未能完成，需要时可重新生成。"],
  ["准备未被接收", "后台未能接收本次预备请求。"],
  ["等待补充信息", "后台预备正在等待更多上下文信息。"],
  ["等待授权", "后台预备正在等待确认或授权。"],
  ["委托尚未确认", "后台预备请求已发出，正在等待确认。"],
  ["停止尚未确认", "已请求停止后台预备，正在等待确认。"],
  ["整理意图", "正在观察对话，按需提前准备补充材料。"],
]);

const INTERNAL_MEMO_SIGNAL =
  /yielded_contexts|main_operations|session_context|live-lecture|\b(?:Context|Task|revision|narration|state=)\b|[0-9a-f]{8,}(?:…|\.\.\.)?|【课程】/i;

const INTERNAL_CLAUSE_NOISE =
  /yielded_contexts|禁止写入|让位|勿操作|不操作|不重复汇报|不新开|不重复预备|内置课程未启用|【课程】|session_context|main_operations|工作快照|narration|revision|archive/i;

function summarizeMemo(raw: string, status: string, english: boolean): string {
  const trimmed = raw.trim();
  const fallback = english ? translateUi(status, "en") : STATUS_FALLBACKS.get(status) ?? STATUS_FALLBACKS.get("整理意图") ?? "";
  if (!trimmed) return fallback;
  if (!INTERNAL_MEMO_SIGNAL.test(trimmed)) return trimmed;

  if (english) {
    return trimmed.split(/(?<=[.!?\n])\s+/)
      .filter((part) => !INTERNAL_CLAUSE_NOISE.test(part))
      .join(" ")
      .replace(/\b(?:Context|Task)\s+[0-9a-f]{6,}(?:…|\.\.\.)?/gi, "")
      .replace(/\b[0-9a-f]{12,}\b/gi, "")
      .trim() || fallback;
  }
  const kept: string[] = [];
  for (const sentence of trimmed.split(/(?<=[。！？；\n])/)) {
    const cleanSentence = sentence.trim();
    if (!cleanSentence) continue;
    const parts = cleanSentence
      .split(/[，,]/)
      .map((part) => part.trim())
      .filter((part) => part && !INTERNAL_CLAUSE_NOISE.test(part))
      .map((part) =>
        part
          .replace(/[（(][^）)]*(?:[0-9a-f]{8,}|Context|Task|working|completed|canceled)[^）)]*[）)]/gi, "")
          .replace(/\b(?:Context|Task)\s*[0-9a-f]{6,}(?:…|\.\.\.)?/gi, "")
          .replace(/\b[0-9a-f]{12,}\b/gi, "")
          .replace(/仍\s*working\b/gi, "仍在生成中")
          .replace(/\bworking\b/gi, "生成中")
          .replace(/\bcompleted\b/gi, "已完成")
          .replace(/\bcanceled\b/gi, "已取消")
          .replace(/在独立\s*Context\s*/gi, "在后台")
          .replace(/另起独立\s*Context\s*/gi, "在后台")
          .replace(/\s+/g, " ")
          .replace(/([\u4e00-\u9fff])\s+([\u4e00-\u9fff])/g, "$1$2")
          .replace(/^[，、；：。]+|[，、；：]+$/g, "")
          .trim(),
      )
      .filter((part) => part && part.length >= 2 && !/^(?:已|仍|均|的|在|与|及|和)$/.test(part));
    if (!parts.length) continue;
    const joined = parts.join("，").replace(/[。！？]+$/g, "");
    if (joined) kept.push(`${joined}。`);
  }
  const text = kept.join("").trim();
  return text || fallback;
}

function preparationKey(preparation: Record<string, unknown> | null): string | null {
  if (!preparation) return null;
  return JSON.stringify(["agent", "context_id", "task_id", "owner", "state"].map((field) => {
    const value = preparation[field];
    return typeof value === "string" ? value : "";
  }));
}

export function createLectureIntentController(
  shell: Pick<ReturnType<typeof mountVoiceShell>, "dispatch">,
  language = () => globalThis.document?.documentElement.lang ?? "zh",
) {
  let stickyKey: string | null = null;
  let stickySummary = "";

  function publish(view: IntentView | null): void {
    shell.dispatch({ type: "pill", id: "intent", item: intentStatusPill(view) });
  }

  function clear(): void {
    stickyKey = null;
    stickySummary = "";
    publish(null);
  }

  return {
    receive(data: unknown): IntentView | null {
      const event = data && typeof data === "object" && !Array.isArray(data)
        ? data as Record<string, unknown> : null;
      if (event?.type !== "voice_intent") {
        clear();
        return null;
      }
      const record = event.preparation;
      const preparation = record && typeof record === "object" && !Array.isArray(record)
        ? record as Record<string, unknown> : null;
      const key = preparationKey(preparation);
      const english = language() === "en";
      const view = intentView({
        ...event,
        submission_uncertain: event.submission_uncertain === true,
        preparation: preparation && {
          ...preparation,
          state: typeof preparation.state === "string" ? preparation.state.trim() || "working" : "working",
          error: preparation.error === true,
        },
      }, ({ title, summary, status }) => {
        let displaySummary: string;
        if (summary) {
          displaySummary = summarizeMemo(summary, status, english);
          stickyKey = key;
          stickySummary = displaySummary;
        } else if (key !== null && key === stickyKey && stickySummary) {
          displaySummary = stickySummary;
        } else {
          displaySummary = summarizeMemo("", status, english);
          stickyKey = key;
          stickySummary = "";
        }
        return {
          title: title === summary || title === displaySummary || INTERNAL_MEMO_SIGNAL.test(title)
            ? DEFAULT_TITLE : title,
          summary: displaySummary,
        };
      });
      if (view && english) {
        view.status = translateUi(view.status, "en");
        if (view.title === DEFAULT_TITLE) view.title = translateUi(DEFAULT_TITLE, "en");
      }
      if (view) publish(view);
      else clear();
      return view;
    },
    clear,
  };
}
