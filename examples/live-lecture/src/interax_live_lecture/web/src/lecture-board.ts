import {
  mountHtmlDisplay, type HtmlDisplayHost,
} from "../../../../../../src/interax_voice/web/src/renderable-html-view.ts";
import type { HtmlPageLocation } from "../../../../../../src/interax_voice/web/src/renderable-html";
import type { StatusPillItem } from "../../../../../../src/interax_voice/web/src/shell/shell-state";

/**
 * The step of a lecture page being narrated, as the server announces it. Without a step the
 * lecture stands on the page and tells none of it: the learner asked to read it alone.
 */
export interface LectureCue {
  agent: string;
  htmlId: string;
  pageId: string;
  step: number | null;
}

/** A page of a lecture's collection, by the ids the narration knows it by, with its title. */
export interface LecturePage {
  htmlId: string;
  pageId: string;
  title: string;
}

/** Whether two pages, either possibly none, are the same page under the same title. */
export function samePage(a: LecturePage | null, b: LecturePage | null): boolean {
  return a === b || (a !== null && b !== null && a.htmlId === b.htmlId && a.pageId === b.pageId
    && a.title === b.title);
}

/** What a page is told about the narration: reveal up to `step`, or show everything. */
export function cueMessage(step: number | null): Record<string, unknown> {
  return {
    type: "interax-component-event",
    topic: "lecture:cue",
    payload: step === null ? { mode: "all" } : { mode: "step", step },
  };
}

/** The option a learner tapped on a lecture page, when `data` is that page's report of it. */
export function tappedOption(data: unknown): number | null {
  const message = data as { type?: unknown; topic?: unknown; payload?: { option?: unknown } } | null;
  if (message?.type !== "interax-component-event" || message.topic !== "lecture:choice") return null;
  const option = message.payload?.option;
  return typeof option === "number" && Number.isInteger(option) && option >= 0 ? option : null;
}

/** The states in which a lecture is being narrated, the last two while the learner has cut in. */
const LIVE_LECTURE = new Set(["playing", "paused", "waiting", "listening", "answering"]);

/** What the playback toggle does, or null when no lecture is being narrated. */
export function playbackToggle(state: string): "pause" | "resume" | null {
  if (!LIVE_LECTURE.has(state)) return null;
  return state === "paused" ? "resume" : "pause";
}

/**
 * Whether the view goes with the narration. It stops when the learner turns to another page,
 * and goes with it again when they ask for the lecture: with a control, or in words.
 */
export class Following {
  /** The learner turned to another page than the narrated one and has not asked back. */
  away = false;

  /** The learner turned the pages by hand, onto the narrated page or off it. */
  turned(state: string, onNarrated: boolean): void {
    this.away = playbackToggle(state) !== null && !onNarrated;
  }

  /** The learner asked for the lecture with a control. */
  rejoin(): void {
    this.away = false;
  }

  /**
   * True when the view follows a cue. An explicitly requested page takes the view with it.
   */
  cued(asked: boolean): boolean {
    if (asked) this.rejoin();
    return !this.away;
  }

  /** Playback and turns in the conversation leave the learner in control of the view. */
  state(next: string): void {
    if (playbackToggle(next) === null) this.rejoin();
  }
}

const lectureLabels = new Map([
  ["playing", "讲解中"],
  ["paused", "已暂停"],
  ["waiting", "等你回答"],
  ["listening", "在听你说"],
  ["answering", "回答中"],
  ["ended", "讲完了"],
]);

export function lectureStateLabel(state: string): string {
  return lectureLabels.get(state) ?? "";
}

export function writingStatusPill(more: boolean, pages: number): StatusPillItem | null {
  return more ? {
    id: "writing", priority: 20, tone: "active", label: "正在写下一页",
    detail: `已写好 ${pages} 页，后面的还在写`,
  } : null;
}

type LectureControl = "pause" | "resume" | "repeat" | "goto";
type LecturePageIds = Pick<LecturePage, "htmlId" | "pageId">;

export interface LectureBoardOptions {
  onChoice?: (option: number, page: LecturePage) => void;
  onControl?: (action: LectureControl, page?: LecturePageIds) => void;
  onView?: (page: LecturePage | null) => void;
}

function matchesCue(page: HtmlPageLocation | LectureCue | null, cue: LectureCue | null): boolean {
  return page !== null && cue !== null && page.agent === cue.agent
    && page.htmlId === cue.htmlId && page.pageId === cue.pageId;
}

type LectureBoardHost = HtmlDisplayHost & {
  elements: { boardControls: HTMLElement; headerBadge: HTMLElement };
};

export function mountLectureBoard(shell: LectureBoardHost, options: LectureBoardOptions = {}) {
  const { board, boardControls, headerBadge } = shell.elements;
  const document = board.ownerDocument;
  const controls = document.createElement("div");
  controls.className = "html-lecture-controls";
  controls.setAttribute("data-lecture-controls", "");
  controls.setAttribute("role", "group");
  controls.setAttribute("aria-label", "讲课控制");
  controls.hidden = true;
  boardControls.append(controls);

  const badge = document.createElement("span");
  badge.className = "html-lecture-state";
  badge.setAttribute("role", "status");
  badge.hidden = true;
  const dot = document.createElement("span");
  dot.setAttribute("aria-hidden", "true");
  dot.textContent = "● ";
  const label = document.createElement("span");
  label.setAttribute("data-lecture-state", "");
  badge.append(dot, label);
  headerBadge.append(badge);

  function button(attribute: string, label: string, onClick: () => void): HTMLButtonElement {
    const element = document.createElement("button");
    element.type = "button";
    element.setAttribute(attribute, "");
    element.textContent = label;
    element.onclick = onClick;
    controls.append(element);
    return element;
  }

  let state = "";
  let cue: LectureCue | null = null;
  let viewed: LecturePage | null = null;
  const following = new Following();

  const toggle = button("data-lecture-toggle", "暂停", () => {
    const action = playbackToggle(state);
    if (action) options.onControl?.(action);
  });
  const repeat = button("data-lecture-repeat", "讲这页", () => {
    const page = display.currentPage();
    if (!page || playbackToggle(state) === null) return;
    display.showNotice("");
    options.onControl?.(matchesCue(page, cue) ? "repeat" : "goto", {
      htmlId: page.htmlId, pageId: page.pageId,
    });
  });
  const back = button("data-lecture-return", "回到讲课", () => {
    following.rejoin();
    if (!followCue()) updateView(display.currentPage());
  });

  back.title = "回到正在讲的那一页";

  function updateView(page: HtmlPageLocation | null): void {
    const narrated = matchesCue(page, cue);
    toggle.textContent = state === "paused" ? "继续" : "暂停";
    controls.hidden = !page || playbackToggle(state) === null;
    repeat.textContent = narrated ? "重讲这页" : "讲这页";
    repeat.title = narrated ? "这一页再讲一遍" : "从这一页开始讲";
    back.hidden = !following.away;
    const text = page ? lectureStateLabel(state) : "";
    if (label.textContent !== text) label.textContent = text;
    badge.hidden = !text;
    badge.dataset.lecture = state;

    const inView = page && (following.away || !narrated)
      ? { htmlId: page.htmlId, pageId: page.pageId, title: page.title } : null;
    if (samePage(inView, viewed)) return;
    viewed = inView;
    options.onView?.(viewed);
  }

  function sendCue(page: HtmlPageLocation | null): void {
    if (cue && !following.away && matchesCue(page, cue)) {
      display.postToFrame(cueMessage(cue.step));
    }
  }

  function followCue(): boolean {
    return cue !== null && !following.away && display.follow(cue.agent, cue.htmlId, cue.pageId);
  }

  function refreshMarkers(): void {
    display.setPageMarkers(playbackToggle(state) === null ? undefined
      : (page) => matchesCue(page, cue) ? "（正在讲）" : null);
  }

  const display = mountHtmlDisplay(shell, {
    onPageChange({ reason, page }) {
      if (reason === "collection" || reason === "page") {
        display.showNotice("");
        following.turned(state, matchesCue(page, cue));
      }
      // A cue can arrive before the snapshot containing its page.
      if (reason === "receive" && !matchesCue(page, cue) && followCue()) return;
      updateView(page);
      if (reason === "follow" || reason === "collection" || reason === "page") sendCue(page);
    },
    onFrameMessage(data, { htmlId, pageId, title }) {
      const option = tappedOption(data);
      if (option !== null) options.onChoice?.(option, { htmlId, pageId, title });
    },
    onFrameLoad: sendCue,
  });

  function writing(more: boolean, pages: number): void {
    shell.dispatch({ type: "pill", id: "writing", item: writingStatusPill(more, pages) });
  }

  function clear(): void {
    cue = null;
    following.rejoin();
    state = "";
    display.clear();
    display.setPageMarkers();
    writing(false, 0);
  }

  return {
    receive: display.receive,
    cue(message: Record<string, unknown>): void {
      if (!shell.getState().boardEnabled) return;
      const { agent, htmlId, pageId, step } = message;
      if (typeof agent !== "string" || typeof htmlId !== "string" || typeof pageId !== "string"
          || (typeof step !== "number" && step !== null)) return;
      const next = { agent, htmlId, pageId, step };
      const moved = !matchesCue(next, cue);
      cue = next;
      if (moved) refreshMarkers();
      if (!following.cued(message.asked === true || step === null) || !followCue()) {
        updateView(display.currentPage());
      }
    },
    lecture(next: string): void {
      const wasActive = playbackToggle(state) !== null;
      state = next;
      following.state(next);
      if (wasActive !== (playbackToggle(next) !== null)) refreshMarkers();
      if (!next) writing(false, 0);
      updateView(display.currentPage());
    },
    writing,
    controlUnavailable(htmlId: unknown, pageId: unknown): void {
      const page = display.currentPage();
      if (page && page.htmlId === htmlId && page.pageId === pageId) {
        display.showNotice("这页暂时无法开讲，可以先浏览课件。");
      }
    },
    clear,
    dispose(): void {
      clear();
      display.dispose();
      controls.remove();
      badge.remove();
    },
  };
}
