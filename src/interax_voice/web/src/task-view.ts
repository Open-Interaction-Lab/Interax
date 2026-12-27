export type Tone = "pending" | "running" | "ok" | "fail" | "neutral";

/** How a task state reads on screen. */
export interface StateView {
  label: string;
  tone: Tone;
  icon: string;
}

const STATE_VIEWS: Record<string, StateView> = {
  working: {label: "执行中", tone: "neutral", icon: "·"},
  canceled: {label: "已取消", tone: "neutral", icon: "·"},
  unconfirmed: {label: "未确认", tone: "neutral", icon: "?"},
  rejected: {label: "已拒绝", tone: "neutral", icon: "·"},
  input_required: {label: "等待补充信息", tone: "neutral", icon: "·"},
  auth_required: {label: "等待授权", tone: "neutral", icon: "·"},
  historical: {label: "历史记录", tone: "neutral", icon: "·"},

  submitted: { label: "已提交", tone: "pending", icon: "○" },
  received: { label: "已接收", tone: "pending", icon: "○" },
  pending: { label: "待执行", tone: "pending", icon: "○" },
  planning: { label: "规划中", tone: "running", icon: "◔" },
  processing: { label: "执行中", tone: "running", icon: "◔" },
  running: { label: "运行中", tone: "running", icon: "◔" },
  completed: { label: "已完成", tone: "ok", icon: "✓" },
  done: { label: "已完成", tone: "ok", icon: "✓" },
  failed: { label: "失败", tone: "fail", icon: "✕" },
  attention: { label: "需要重试", tone: "fail", icon: "!" },
  cancelled: { label: "已取消", tone: "neutral", icon: "–" },
  superseded: { label: "已调整", tone: "neutral", icon: "↻" },
};

/** The label, tone and icon of a task state. */
export function stateView(state: string): StateView {
  return STATE_VIEWS[state] ?? { label: state, tone: "neutral", icon: "·" };
}

export interface A2ASubmission {
  status?: string;
  agent?: string;
  task_id?: string;
  task_state?: string;
  request_id?: string;
  message?: string;
}

const TERMINAL_STATES = new Set(["completed", "failed", "rejected", "canceled"]);

/** Task snapshots may precede the tool's buffered submission receipt. */
export class TaskStates {
  private readonly states = new Map<string, string>();

  clear(): void {
    this.states.clear();
  }

  update(agent: string, taskId: string, state: string): string {
    const key = JSON.stringify([agent, taskId]);
    const current = this.states.get(key);
    if (current && TERMINAL_STATES.has(current)) return current;
    const normalized = state.toLowerCase().replace(/^task_state_/, "");
    this.states.set(key, normalized);
    return normalized;
  }

  submission(result: A2ASubmission): string | undefined {
    const { agent, task_id, task_state } = result;
    const current = this.states.get(JSON.stringify([agent, task_id]));
    if (current && TERMINAL_STATES.has(current)) return current;
    if (result.status === "error" && result.request_id) return "unconfirmed";
    if (agent && task_id && task_state) {
      const reported = task_state.toLowerCase().replace(/^task_state_/, "");
      if (TERMINAL_STATES.has(reported)) return this.update(agent, task_id, reported);
      return current ?? reported;
    }
    if (result.status === "error") return "failed";
    return current ?? (result.status === "result" ? "completed" : undefined);
  }
}
