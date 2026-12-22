import type { StatusPillItem } from "./shell/shell-state";

export interface IntentView {
  title: string;
  summary: string;
  status: string;
  tone: StatusPillItem["tone"];
}

export type IntentFormatter = (
  view: Readonly<IntentView>,
) => Partial<Pick<IntentView, "title" | "summary">>;

const preparing: Pick<IntentView, "status" | "tone"> = { status: "正在准备", tone: "active" };
const preparationStates = new Map<string, Pick<IntentView, "status" | "tone">>([
  ["completed", { status: "资料已备好", tone: "ready" }],
  ["canceled", { status: "准备已停止", tone: "warning" }],
  ["failed", { status: "准备未完成", tone: "warning" }],
  ["rejected", { status: "准备未被接收", tone: "warning" }],
  ["input_required", { status: "等待补充信息", tone: "active" }],
  ["auth_required", { status: "等待授权", tone: "active" }],
]);

export function intentView(data: unknown, format?: IntentFormatter): IntentView | null {
  if (!data || typeof data !== "object") return null;
  const value = data as Record<string, unknown>;
  if (value.type !== "voice_intent") return null;
  const preparation = value.preparation && typeof value.preparation === "object"
    ? value.preparation as Record<string, unknown> : undefined;
  const state = typeof preparation?.state === "string" ? preparation.state.trim() : "";
  const request = typeof preparation?.request === "string" ? preparation.request.trim() : "";
  const summary = (typeof value.summary === "string" ? value.summary.trim() : "") || request;
  const uncertain = Boolean(value.submission_uncertain);
  if (!state && !summary && !preparation?.task_id && !preparation?.owner &&
      !preparation?.error && !uncertain) return null;

  let status: Pick<IntentView, "status" | "tone">;
  if (uncertain) {
    status = { status: "委托尚未确认", tone: "warning" };
  } else if (preparation?.owner === "main") {
    status = { status: "主对话已接手", tone: "ready" };
  } else if (preparation?.error) {
    status = { status: "停止尚未确认", tone: "warning" };
  } else if (preparation) {
    status = preparationStates.get(state) ?? preparing;
  } else {
    status = { status: "整理意图", tone: "active" };
  }
  const view = {
    title: (typeof value.intent === "string" ? value.intent.trim() : "") || "提前准备",
    summary,
    ...status,
  };
  return { ...view, ...format?.(view) };
}

export function intentStatusPill(
  view: IntentView | null,
  { targetDrawer = false }: { targetDrawer?: boolean } = {},
): StatusPillItem | null {
  if (!view) return null;
  const detail = view.summary.trim();
  return {
    id: "intent", priority: 10, tone: view.tone, label: view.status,
    detail: detail || undefined, targetDrawer: targetDrawer || !detail,
  };
}

export function renderIntent(container: HTMLElement, data: unknown, format?: IntentFormatter): void {
  const view = intentView(data, format);
  container.hidden = !view;
  container.replaceChildren();
  if (!view) return;
  const document = container.ownerDocument;
  const label = document.createElement("div");
  label.className = "intent-label";
  label.textContent = `意图准备 · ${view.status}`;
  const title = document.createElement("strong");
  title.textContent = view.title;
  const summary = document.createElement("p");
  summary.textContent = view.summary;
  container.append(label, title, summary);
}
