/**
 * The memory panel: this turn's recalled memory, the stored facts and profile notes, and
 * delete / clear. Mounted into the layout's extension slot; it polls `GET memory` while open.
 */
import {
  type MemoryHits,
  type MemoryList,
  memoryView,
  parseMemoryHits,
  type Row,
} from "./memory-view";

/** How often an open panel re-reads the list, so background writes show up. */
const POLL_MS = 5000;

function element<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className: string,
  text = "",
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

/**
 * Builds the panel inside `container`.
 * All requests use relative URLs, so the panel works under a path prefix.
 */
export function mountMemoryPanel(container: HTMLElement) {
  const panel = element("section", "memory-panel");
  const toggle = element("button", "memory-toggle");
  toggle.type = "button";
  toggle.setAttribute("aria-expanded", "false");
  const body = element("div", "memory-body");
  body.hidden = true;
  const notice = element("p", "memory-notice");
  const hitsTitle = element("h3", "memory-heading", "本轮用到的记忆");
  const hitsList = element("ul", "memory-hits");
  const factsTitle = element("h3", "memory-heading", "事实");
  const factsList = element("ul", "memory-facts");
  const notesTitle = element("h3", "memory-heading", "画像");
  const notesList = element("ul", "memory-notes");
  const clearButton = element("button", "memory-clear", "清空全部记忆");
  clearButton.type = "button";
  const errorLine = element("p", "memory-error");
  errorLine.hidden = true;
  body.append(notice, hitsTitle, hitsList, factsTitle, factsList, notesTitle, notesList);
  body.append(clearButton, errorLine);
  panel.append(toggle, body);
  container.replaceChildren(panel);
  container.hidden = false;

  let list: MemoryList | null = null;
  let hits: MemoryHits | null = null;
  let timer: ReturnType<typeof setInterval> | null = null;
  let isOpen = false;

  function fillRows(target: HTMLUListElement, rows: Row[], onDelete?: (key: string) => void) {
    target.replaceChildren(
      ...rows.map((row) => {
        const item = element("li", row.highlighted ? "memory-row hit" : "memory-row");
        item.append(element("span", "memory-text", row.text));
        if (row.detail) item.append(element("span", "memory-detail", row.detail));
        if (onDelete) {
          const remove = element("button", "memory-delete", "删除");
          remove.type = "button";
          remove.addEventListener("click", () => onDelete(row.key));
          item.append(remove);
        }
        return item;
      }),
    );
  }

  function render(): void {
    const view = memoryView(list, hits);
    toggle.textContent = `记忆 · ${view.summary}`;
    notice.textContent = view.notice ?? "";
    notice.hidden = view.notice === null;
    hitsTitle.hidden = hitsList.hidden = view.hits.length === 0;
    fillRows(hitsList, view.hits);
    factsTitle.hidden = factsList.hidden = view.facts.length === 0;
    fillRows(factsList, view.facts, view.editable ? (id) => void deleteFact(id) : undefined);
    notesTitle.hidden = notesList.hidden = view.notes.length === 0;
    fillRows(notesList, view.notes);
    clearButton.hidden = !view.editable;
  }

  function showError(text: string | null): void {
    errorLine.textContent = text ?? "";
    errorLine.hidden = text === null;
  }

  async function refresh(): Promise<void> {
    try {
      const response = await fetch("memory", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      list = (await response.json()) as MemoryList;
      showError(null);
    } catch (error) {
      showError(`读取记忆失败：${error instanceof Error ? error.message : String(error)}`);
    }
    render();
  }

  /** Sends a change, reports a failure under the lists, then re-reads the list. */
  async function change(url: string, method: string, failure: string): Promise<void> {
    try {
      const response = await fetch(url, { method });
      showError(response.ok ? null : `${failure}：HTTP ${response.status}`);
    } catch (error) {
      showError(`${failure}：${error instanceof Error ? error.message : String(error)}`);
    }
    await refresh();
  }

  async function deleteFact(id: string): Promise<void> {
    await change(`memory/left/${encodeURIComponent(id)}`, "DELETE", "删除失败");
  }

  async function clearAll(): Promise<void> {
    if (!confirm("清空全部记忆？原来的数据会移到服务器的回收区。")) return;
    clearButton.disabled = true;
    hits = null;
    await change("memory/clear", "POST", "清空失败");
    clearButton.disabled = false;
  }

  function setOpen(open: boolean): void {
    isOpen = open;
    body.hidden = !open;
    toggle.setAttribute("aria-expanded", String(open));
    syncVisibility();
  }

  function syncVisibility(): void {
    const visible = isOpen && toggle.getClientRects().length > 0;
    if (visible && timer === null) {
      void refresh();
      timer = setInterval(() => void refresh(), POLL_MS);
    } else if (!visible && timer !== null) {
      clearInterval(timer);
      timer = null;
    }
  }

  toggle.addEventListener("click", () => setOpen(!isOpen));
  clearButton.addEventListener("click", () => void clearAll());
  // Hits belong to one turn: a new turn starts without any until its own arrive.
  function userStarted(): void {
    if (hits === null) return;
    hits = null;
    render();
  }
  function receive(data: unknown): void {
    const message = parseMemoryHits(data);
    if (message === null) return;
    hits = message;
    render();
    // The facts behind the hits get their highlight from the next list.
    if (timer !== null) void refresh();
  }
  void refresh();
  return { syncVisibility, userStarted, receive };
}
