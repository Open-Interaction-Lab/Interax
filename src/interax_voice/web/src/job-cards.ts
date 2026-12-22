import { JobSnapshots, jobStateView } from "./job-view";
import { viewBadge } from "./ui";

/** One live work-record card per Job, independent of backend task cards. */
export function mountJobCards(transcript: HTMLElement, update: (change: () => void) => void) {
  const snapshots = new JobSnapshots();
  const cards = new Map<string, HTMLLIElement>();

  return {
    receive(value: unknown): void {
      const job = snapshots.update(value);
      if (!job) return;
      update(() => {
        let card = cards.get(job.id);
        if (!card) {
          card = document.createElement("li");
          card.className = "job-card";
          cards.set(job.id, card);
          transcript.append(card);
        }
        const header = document.createElement("div");
        header.className = "job-card-header";
        const label = document.createElement("span");
        label.textContent = "工作备忘录";
        header.append(label, viewBadge(jobStateView(job.status)));
        const title = document.createElement("strong");
        title.textContent = job.title;
        const goal = document.createElement("p");
        goal.textContent = job.goal;
        const notes = document.createElement("p");
        notes.className = "job-card-notes";
        notes.textContent = job.notes;
        notes.hidden = !job.notes;
        const reminder = document.createElement("p");
        reminder.className = "job-card-reminder";
        reminder.hidden = !job.remind_at;
        reminder.textContent = job.remind_at
          ? `提醒时间：${new Date(job.remind_at).toLocaleString("zh-CN", { hour12: false })}` : "";
        card.replaceChildren(header, title, goal, notes, reminder);
      });
    },
    clear(): void {
      for (const card of cards.values()) card.remove();
      cards.clear();
      snapshots.clear();
    },
  };
}
