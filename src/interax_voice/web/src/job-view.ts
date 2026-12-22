import type { StateView } from "./task-view";

export interface JobView {
  id: string;
  title: string;
  goal: string;
  status: "pending" | "active" | "archived";
  notes: string;
  created_at: string;
  updated_at: string;
  remind_at: string | null;
}

const JOB_STATES: Record<JobView["status"], StateView> = {
  pending: { label: "待决定", tone: "pending", icon: "○" },
  active: { label: "持续跟进", tone: "neutral", icon: "·" },
  archived: { label: "已归档", tone: "neutral", icon: "–" },
};

export function jobStateView(status: JobView["status"]): StateView {
  return JOB_STATES[status];
}

function updateTime(iso: string): number {
  const fraction = iso.match(/\.(\d+)(?:Z|[+-]\d{2}:\d{2})$/)?.[1] ?? "";
  return Date.parse(iso) * 1000 + Number(fraction.padEnd(6, "0").slice(3, 6));
}

/** Accept validated, newer snapshots from either live events or history. */
export class JobSnapshots {
  readonly entries = new Map<string, JobView>();

  update(value: unknown): JobView | null {
    if (!value || typeof value !== "object") return null;
    const job = value as JobView;
    if (![job.id, job.title, job.goal, job.status, job.notes, job.created_at, job.updated_at]
      .every(field => typeof field === "string")) return null;
    if (!job.id || !Object.hasOwn(JOB_STATES, job.status)) return null;
    if (!Number.isFinite(Date.parse(job.created_at)) || !Number.isFinite(Date.parse(job.updated_at))) return null;
    if (job.remind_at !== null && (typeof job.remind_at !== "string" || !Number.isFinite(Date.parse(job.remind_at)))) return null;
    const old = this.entries.get(job.id);
    // Preserve the Python timestamps' microseconds when updates share a millisecond.
    if (old && updateTime(job.updated_at) <= updateTime(old.updated_at)) return null;
    const snapshot = { ...job };
    this.entries.set(job.id, snapshot);
    return snapshot;
  }

  clear(): void { this.entries.clear(); }
}
