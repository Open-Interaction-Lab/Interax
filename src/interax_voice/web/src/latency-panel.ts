/**
 * The latency panel: the session timeline and one turn's detail, drawn into the layout's
 * `#latency-panel`. The server pushes the trace only while the panel is open.
 */
import type { PipecatClient, TransportState } from "@pipecat-ai/client-js";
import { element } from "./ui";
import {
  criticalPath,
  formatMs,
  isTraceMessage,
  mergeEvents,
  shownTurn,
  stageBars,
  timeline,
  totalLabel,
  type TraceEvent,
  turnBlocks,
  turnCalls,
  turnDecisions,
  turnMemory,
} from "./latency-view";

// Timeline rows are this tall, under an 18 px band for the turn labels.
const TIMELINE_ROW_PX = 18;
const TIMELINE_HEAD_PX = 18;
const ZOOM_STEP = 1.5;

export interface LatencyPanel {
  /** Clears the trace for a new connection: each session numbers its events and turns from 1. */
  reset(): void;
  syncVisibility(): void;
  receive(data: unknown): void;
  transportChanged(state: TransportState): void;
}

/** Wires the panel to `client`; `?debug=latency` opens it at load. */
export function mountLatencyPanel(currentClient: () => PipecatClient): LatencyPanel {
  const toggle = element<HTMLButtonElement>("latency-toggle");
  const panel = element<HTMLElement>("latency-panel");
  const timelineLabels = element<HTMLOListElement>("timeline-labels");
  const timelineScroll = element<HTMLDivElement>("timeline-scroll");
  const timelineCanvas = element<HTMLDivElement>("timeline-canvas");
  const zoomOutButton = element<HTMLButtonElement>("timeline-zoom-out");
  const zoomInButton = element<HTMLButtonElement>("timeline-zoom-in");
  const followButton = element<HTMLButtonElement>("timeline-follow");
  const turnTitle = element<HTMLSpanElement>("turn-title");
  const turnTotal = element<HTMLSpanElement>("turn-total");
  const turnBar = element<HTMLDivElement>("turn-bar");
  const turnStages = element<HTMLDivElement>("turn-stages");
  const turnSpeculation = element<HTMLParagraphElement>("turn-speculation");
  const turnCallRows = element<HTMLTableSectionElement>("turn-calls");
  const turnMemoryList = element<HTMLOListElement>("turn-memory");
  const turnDecisionList = element<HTMLOListElement>("turn-decisions");
  let traceEvents: TraceEvent[] = [];
  // About 8 s, a typical turn, across the panel's visible width of about 460 px.
  let pxPerSecond = 60;
  // The turn the detail shows; null follows the latest one.
  let pinnedTurn: number | null = null;
  let subscribed = false;

  /** Draws the session timeline and the pinned (or latest) turn's detail. */
  function render(): void {
    // `hidden` may also be "until-found"; anything but false is closed.
    if (panel.hidden !== false) return;
    const view = timeline(traceEvents, pxPerSecond);
    const blocks = turnBlocks(traceEvents);
    const shown = shownTurn(blocks, pinnedTurn);
    timelineLabels.replaceChildren(
      ...view.rows.map((row) => {
        const label = document.createElement("li");
        label.textContent = row.name;
        return label;
      }),
    );
    timelineCanvas.style.width = `${view.width}px`;
    timelineCanvas.style.height = `${TIMELINE_HEAD_PX + view.rows.length * TIMELINE_ROW_PX}px`;
    const children: HTMLElement[] = view.blocks.map((block) => {
      const div = document.createElement("div");
      div.className = "timeline-block";
      div.dataset.kind = block.kind;
      div.style.left = `${block.left}px`;
      div.style.width = `${block.width}px`;
      div.textContent = block.label;
      div.title = block.label;
      if (block.turn === shown) div.setAttribute("aria-current", "true");
      div.addEventListener("click", () => pinTurn(block.turn));
      return div;
    });
    view.rows.forEach((row, index) => {
      for (const item of row.items) {
        const div = document.createElement("div");
        div.className = "timeline-item";
        if (item.width === null) div.dataset.mark = "";
        else div.style.width = `${item.width}px`;
        div.style.left = `${item.left}px`;
        div.style.top = `${TIMELINE_HEAD_PX + index * TIMELINE_ROW_PX}px`;
        div.style.background = item.color;
        div.title = item.title;
        if (item.turn !== null) div.addEventListener("click", () => pinTurn(item.turn as number));
        children.push(div);
      }
    });
    timelineCanvas.replaceChildren(...children);
    // Following keeps the latest turn's start, and its summary, in view.
    const latest = view.blocks.at(-1);
    if (pinnedTurn === null) {
      const end = view.width - timelineScroll.clientWidth;
      timelineScroll.scrollLeft = latest ? Math.min(latest.left - 24, end) : end;
    }
    followButton.setAttribute("aria-pressed", String(pinnedTurn === null));
    renderTurnDetail(blocks.find((block) => block.turn === shown));
  }

  function renderTurnDetail(block: ReturnType<typeof turnBlocks>[number] | undefined): void {
    if (!block) {
      turnTitle.textContent = "还没有轮次";
      turnTotal.textContent = "";
      for (const part of [turnBar, turnStages, turnMemoryList, turnCallRows, turnDecisionList])
        part.replaceChildren();
      turnSpeculation.hidden = true;
      return;
    }
    const path = criticalPath(traceEvents, block.turn);
    turnTitle.textContent =
      block.kind === "announcement" ? `第 ${block.turn} 轮 · 播报` : `第 ${block.turn} 轮`;
    turnTotal.textContent = totalLabel(path, block.kind === "announcement");
    const stages = stageBars(path);
    turnBar.replaceChildren(
      ...stages.map((stage) => {
        const segment = document.createElement("span");
        segment.style.left = `${stage.left}%`;
        segment.style.width = `${stage.width}%`;
        segment.style.background = stage.color;
        segment.title = `${stage.label}\n${stage.help}`;
        return segment;
      }),
    );
    turnStages.replaceChildren(
      ...stages.map((stage) => {
        const label = document.createElement("span");
        const swatch = document.createElement("i");
        swatch.style.background = stage.color;
        label.append(swatch, stage.label);
        label.title = stage.help;
        return label;
      }),
    );
    turnSpeculation.textContent = path.speculation ?? "";
    turnSpeculation.hidden = path.speculation === null;
    turnMemoryList.replaceChildren(
      ...turnMemory(traceEvents, block.turn, path).map((line) => {
        const item = document.createElement("li");
        item.textContent = line;
        return item;
      }),
    );
    turnCallRows.replaceChildren(
      ...turnCalls(traceEvents, block).map((call) => {
        const row = document.createElement("tr");
        for (const text of [
          call.component,
          call.name,
          `+${formatMs(call.offsetMs)}`,
          call.ms === null ? "" : formatMs(call.ms),
          call.detail,
        ]) {
          const cell = document.createElement("td");
          cell.textContent = text;
          row.append(cell);
        }
        return row;
      }),
    );
    turnDecisionList.replaceChildren(
      ...turnDecisions(traceEvents, block.turn).map((line) => {
        const item = document.createElement("li");
        item.textContent = line;
        return item;
      }),
    );
  }

  /** Shows `turn` in the detail until "跟随最新" is pressed. */
  function pinTurn(turn: number): void {
    pinnedTurn = turn;
    render();
  }

  function setOpen(open: boolean): void {
    panel.hidden = !open;
    toggle.setAttribute("aria-expanded", String(open));
    syncVisibility();
  }

  function syncVisibility(): void {
    const client = currentClient();
    const visible = panel.hidden === false && toggle.getClientRects().length > 0;
    const subscribe = visible && client.state === "ready";
    if (subscribe !== subscribed) {
      subscribed = subscribe;
      if (client.state === "ready") client.sendClientMessage("trace", { on: subscribed });
      if (visible) render();
    }
  }

  toggle.addEventListener("click", () => setOpen(panel.hidden !== false));
  zoomInButton.addEventListener("click", () => {
    pxPerSecond *= ZOOM_STEP;
    render();
  });
  zoomOutButton.addEventListener("click", () => {
    pxPerSecond /= ZOOM_STEP;
    render();
  });
  followButton.addEventListener("click", () => {
    pinnedTurn = null;
    render();
  });
  function receive(data: unknown): void {
    if (!isTraceMessage(data)) return;
    traceEvents = mergeEvents(traceEvents, data.events);
    render();
  }
  // An open panel, e.g. from `?debug=latency`, subscribes as soon as the session is up.
  function transportChanged(state: TransportState): void {
    if (state === "ready") syncVisibility();
    else subscribed = false;
  }
  if (new URLSearchParams(location.search).get("debug") === "latency") setOpen(true);

  return {
    syncVisibility,
    receive,
    transportChanged,
    reset(): void {
      traceEvents = [];
      pinnedTurn = null;
      render();
    },
  };
}
