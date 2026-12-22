import { lectureLanguage } from "./language";
import { mountLanguage } from "../../../../../../src/interax_voice/web/src/language";
import {
  type BotOutputData,
  type ErrorData,
  type LLMFunctionCallInProgressData,
  type LLMFunctionCallStoppedData,
  type RTVIMessage,
  type TransportState,
  type UserInputData,
} from "@pipecat-ai/client-js";
import { element, stateBadge, viewBadge } from "../../../../../../src/interax_voice/web/src/ui";
import {
  type ConversationRecord,
  type ConversationSummary,
  conversationSocketUrl,
  historyTime,
  type SearchCard,
  searchCardView,
  transcriptEntries,
} from "../../../../../../src/interax_voice/web/src/conversation-view";
import { mountJobCards } from "../../../../../../src/interax_voice/web/src/job-cards";
import { createVoiceClient, disconnectVoiceClient } from "../../../../../../src/interax_voice/web/src/voice-client";
import { mountMemoryPanel } from "../../../../../../src/interax_voice/web/src/memory-panel";
import { type CaptureBatch, toBase64 } from "../../../../../../src/interax_voice/web/src/playback-capture";
import {
  MEMORY_AUDIO,
  type MemoryAudio,
  type MemoryAudioReport,
  RECORD,
  type RecordChoice,
  type RecordReport,
  isOneOf,
  memoryAudioLabel,
  pickOption,
  recordLabel,
} from "../../../../../../src/interax_voice/web/src/session-options";
import { BARGE_IN_SCHEMES, EOT_SCHEMES, pickSchemes, schemesLabel } from "../../../../../../src/interax_voice/web/src/turn-schemes";
import { mountLatencyPanel } from "../../../../../../src/interax_voice/web/src/latency-panel";
import { mountSettingsPanel } from "../../../../../../src/interax_voice/web/src/settings-panel";
import type { Settings } from "../../../../../../src/interax_voice/web/src/turn-settings";
import { stateView } from "../../../../../../src/interax_voice/web/src/task-view";
import type { ShellState } from "../../../../../../src/interax_voice/web/src/shell/shell-state";
import { mountVoiceShell } from "../../../../../../src/interax_voice/web/src/shell/shell-view";
import {
  INITIAL_VOICE_STATE,
  THINKING_TIMEOUT_MS,
  type VoiceEvent,
  nextVoiceState,
} from "../../../../../../src/interax_voice/web/src/voice-state";

import { mountCoursePicker } from "./courses";
import { mountLectureBoard, type LecturePage } from "./lecture-board";
import { createLectureIntentController } from "./lecture-intent";
import { mountMaterialUpload } from "./material";
import { Attempts, IDLE_STATES, rejoinLine, rejoinWait } from "./rejoin";

const ACTIVE_TASK_STATES = new Set([
  "submitted", "received", "pending", "planning", "processing", "running", "working",
  "input_required", "auth_required",
]);
// The meter spans this dBFS range: background noise sits below it, loud speech at the top.
const METER_FLOOR_DB = -50;
const METER_RANGE_DB = 40;
const search = new URLSearchParams(location.search);
const optionsWithChoices: [string, readonly string[]][] = [
  ["eot", EOT_SCHEMES], ["barge_in", BARGE_IN_SCHEMES],
  ["memory_audio", MEMORY_AUDIO], ["record", RECORD],
];
for (const [key, values] of optionsWithChoices) {
  const value = search.get(key);
  if (value !== null && !isOneOf(values, value)) search.delete(key);
}
const sessionSearch = search.toString();
const MEMORY_AUDIO_FROM_URL = search.has("memory_audio");
const RECORD_FROM_URL = search.has("record");
const debugLatency = search.get("debug") === "latency";
const captureAudio = search.get("debug") === "audio";

let historySelected = false;
const coursesToggle = document.createElement("button");
coursesToggle.type = "button";
coursesToggle.className = "shell-top-button lecture-courses-toggle";
coursesToggle.textContent = "课程与讲义";
const resourcesCount = document.createElement("span");
resourcesCount.className = "lecture-resources-count";
resourcesCount.hidden = true;
resourcesCount.setAttribute("aria-hidden", "true");
coursesToggle.append(resourcesCount);
coursesToggle.setAttribute("aria-controls", "lecture-resources");
coursesToggle.setAttribute("aria-expanded", "false");
coursesToggle.onclick = () => shell.dispatch({
  type: "panel", panel: "extension", open: !shell.getState().extensionOpen,
});

const welcome = document.createElement("div");
welcome.className = "shell-welcome lecture-welcome";
welcome.innerHTML = `
  <h1>想学点什么？</h1>
  <p>点下方麦克风直接开口，任何主题都能现场画图讲解</p>
  <ul>
    <li>“用生活例子讲讲线性回归”</li>
    <li>“画图解释梯度下降”</li>
    <li>“从零入门贝叶斯定理”</li>
  </ul>
`;
const resources = document.createElement("aside");
resources.id = "lecture-resources";
resources.className = "lecture-resources";
resources.setAttribute("aria-labelledby", "lecture-resources-title");
resources.tabIndex = -1;
resources.hidden = true;
resources.innerHTML = `
  <header class="shell-panel-heading">
    <h2 id="lecture-resources-title">课程与讲义</h2>
    <button class="shell-icon" type="button" data-resources-close aria-label="关闭课程与讲义">×</button>
  </header>
  <div data-resources-courses></div>
  <section class="lecture-resources-material">
    <h3>讲义</h3>
    <div data-resources-material></div>
  </section>
`;
resources.querySelector<HTMLButtonElement>("[data-resources-close]")!.onclick = () => {
  shell.dispatch({ type: "panel", panel: "extension", open: false });
};

const shell = mountVoiceShell(element("app"), {
  search: location.search,
  slots: {
    topLeft: (slot) => slot.append(coursesToggle),
    overlays: (slot) => slot.append(resources),
    stageEmpty: (slot) => slot.append(welcome),
  },
  onConnect: () => void connect(),
  onMute: (muted) => {
    if (client.state !== "ready" || connectionAttempt) return;
    client.enableMic(!muted);
    dispatch({ type: "muteChanged", muted });
  },
  onHangUp: () => {
    void hangUp().catch((error) => showError(`挂断失败：${describeError(error)}`));
  },
  onStateChange: (state: Readonly<ShellState>) => {
    courses.syncPreview(state.previewOpen);
    if (resources.hidden === state.extensionOpen) {
      const restoreFocus = resources.contains(document.activeElement);
      resources.hidden = !state.extensionOpen;
      coursesToggle.setAttribute("aria-expanded", String(state.extensionOpen));
      if (state.extensionOpen) resources.focus();
      else if (restoreFocus && !state.settingsOpen && state.drawer !== "overlay") coursesToggle.focus();
    }
    const showHistory = state.drawerTab === "history";
    if (showHistory && !historySelected) void refreshHistory();
    historySelected = showHistory;
  },
  onDebugVisibilityChange: () => {
    latencyPanel.syncVisibility();
    memoryPanel.syncVisibility();
  },
});
const {
  transcript, historyList, historyEmpty,
  connect: connectButton, newConversation: newConversationButton,
  conversationEmpty: emptyGuide, memoryAudio: memoryAudioSelect,
  record: recordCheckbox, schemes: turnSchemesStatus,
} = shell.elements;
const { updateTranscript } = shell;
const setLanguageBusy = mountLanguage(
  () => transcript.childElementCount > 0 || shell.getState().hasPages,
  lectureLanguage,
);

interface CardView {
  outcome: "submitted" | "failed" | "cancelled";
  goal: string;
  agent?: string;
  taskId?: string;
  taskState?: string;
  badge: HTMLElement;
  message: HTMLElement;
}

interface BotLine {
  element: HTMLLIElement;
  tags: Set<string>;
  segments: HTMLSpanElement[];
  streamedText: string;
}

let voice = INITIAL_VOICE_STATE;
let thinkingTimer = 0;
let micLevel = 0;
let shownLevel = 0;
let meterFrame = 0;
let connectionAttempt: AbortController | null = null;
let switchingConversation = false;
// Retry through temporary gateway outages and cap rapid cuts after a successful rejoin.
const REJOIN_WAITS_MS = [500, 2_000, 5_000, 10_000];
const REJOIN_MIN_GAP_MS = 20_000;
const HANG_UP_LIMIT_MS = 5_000;
const READY_LIMIT_MS = 20_000;
const CALL_CANCELLED = new DOMException("已取消连接", "AbortError");
const attempts = new Attempts();
let lineWanted = false;
let rejoinController: AbortController | null = null;
let rejoinAttempts = 0;
let rejoinedAt = -Infinity;
let lectureState = "";
// The conversation the transcript shows and the next connection joins; null for a new one.
let conversationId: string | null = null;
let userLine: HTMLLIElement | null = null;
let botLine: BotLine | null = null;
let userSpeaking = false;
let waitingForBot = false;
let transcriptConnection = 0;
let lecturePage: string | null = null;
const botSegments = new Map<number, { line: BotLine; segment: HTMLSpanElement }>();
const cards = new Map<string, CardView>();
const a2aStates = new Map<string, string>();
interface A2ASubmission {
  status?: string;
  agent?: string;
  task_id?: string;
  task_state?: string;
}
const a2aSubmissions = new Map<string, A2ASubmission>();

function applySubmission(card: CardView, result: A2ASubmission): void {
  card.agent = result.agent;
  card.taskId = result.task_id;
  const reportedState = result.task_state && normalizeTaskState(result.task_state);
  card.taskState = result.task_id
    ? a2aStates.get(JSON.stringify([card.agent, card.taskId])) ?? reportedState
    : result.status === "result" ? "completed" : undefined;
  renderCard(card);
}

let viewedPage: LecturePage | null = null;
function sendView(): void {
  if (client.state !== "ready" || connectionAttempt) return;
  client.sendClientMessage("lecture-view", viewedPage === null
    ? { page: null }
    : { page: viewedPage.title, htmlId: viewedPage.htmlId, pageId: viewedPage.pageId });
}

// The board adapter mounts the headerBadge and boardControls slots.
const lectureBoard = mountLectureBoard(shell, {
  onChoice: (option, { htmlId, pageId }) => {
    if (client.state === "ready" && !connectionAttempt) {
      client.sendClientMessage("lecture-choice", { option, htmlId, pageId });
    }
  },
  onControl: (action, page) => {
    if (client.state === "ready" && !connectionAttempt) {
      client.sendClientMessage("lecture-control", { action, ...page });
    }
  },
  onView: (page) => {
    viewedPage = page;
    sendView();
  },
});
const lectureIntent = createLectureIntentController(shell);
const courses = mountCoursePicker(
  resources.querySelector<HTMLElement>("[data-resources-courses]")!,
  (open) => shell.dispatch({ type: "preview", open }),
  () => {
    updateResourcesCount();
    sendCourses();
  },
);
function sendCourses(): void {
  if (client.state === "ready" && !connectionAttempt) {
    client.sendClientMessage("lecture-courses", { courses: courses.selected() });
  }
}
const material = mountMaterialUpload(
  resources.querySelector<HTMLElement>("[data-resources-material]")!,
  () => {
    updateResourcesCount();
    sendMaterial();
  },
);

function updateResourcesCount(): void {
  const count = courses.selected().length + Number(material.hasUpload());
  const label = count ? `已选 ${count}` : "";
  resourcesCount.textContent = label;
  resourcesCount.hidden = count === 0;
  if (count) coursesToggle.setAttribute("aria-description", label);
  else coursesToggle.removeAttribute("aria-description");
}

function sendMaterial(): void {
  if (client.state !== "ready" || connectionAttempt) return;
  const handout = material.pending();
  if (handout) {
    client.sendClientMessage("lecture-material", { name: handout.name, text: handout.text });
    material.markSent();
  }
}

const jobCards = mountJobCards(transcript, updateTranscript);

const searchCards = new Map<string, SearchCard & { badge: HTMLElement }>();

/**
 * Handles RTVI server messages: `turn-schemes` shows the session's schemes and settings,
 * `web-search` settles a search card; A2A events update tasks and generated pages.
 * The latency panel takes the trace.
 */
let liveOutputStream = false;

export function onServerMessage(data: unknown): void {
  if ((data as { type?: string } | null)?.type === "live_output_stream") {
    liveOutputStream = true;
    return;
  }
  const schemes = schemesLabel(data);
  if (schemes !== null) {
    const report = data as { memory_audio?: MemoryAudioReport; record?: RecordReport };
    turnSchemesStatus.textContent = [
      schemes,
      memoryAudioLabel(report.memory_audio),
      recordLabel(report.record),
    ]
      .filter((part) => part !== null)
      .join(" · ");
    // Why a chosen audio layer is unavailable or the recording failed, on hover.
    turnSchemesStatus.title = [report.memory_audio?.error, report.record?.error]
      .filter((error) => error)
      .join("\n");
    settingsPanel.showEffective((data as { settings?: Settings }).settings);
    return;
  }
  const message = data as Record<string, unknown> | null;
  if (message?.type === "voice_intent") {
    lectureIntent.receive(message);
    return;
  }
  if (message?.type === "job_updated") {
    jobCards.receive(message.job);
    return;
  }
  if (message?.type === "renderable_html" || message?.type === "renderable_html_error") {
    lectureBoard.receive(message);
    return;
  }
  if (message?.type === "lecture_cue") {
    // Narration has no LLM start event between pages.
    if (typeof message.pageId === "string") {
      const page = JSON.stringify([message.agent, message.htmlId, message.pageId]);
      if (page !== lecturePage) {
        lecturePage = page;
        botLine = null;
      }
    }
    lectureBoard.cue(message);
    return;
  }
  if (message?.type === "lecture_state") {
    lectureState = typeof message.state === "string" ? message.state : "";
    lectureBoard.lecture(lectureState);
    return;
  }
  if (message?.type === "lecture_writing") {
    lectureBoard.writing(Boolean(message.writing), Number(message.pages));
    return;
  }
  if (message?.type === "lecture_control_unavailable") {
    lectureBoard.controlUnavailable(message.htmlId, message.pageId);
    return;
  }
  if (message?.type === "lecture_duck") {
    activeSession.media.duck(Boolean(message.on));
    return;
  }
  if (message?.type === "web-search") {
    const card = searchCards.get(String(message.tool_call_id));
    if (!card) return;
    card.outcome = String(message.outcome);
    renderSearchCard(card);
    return;
  }
  if (message?.type === "action_tag" && typeof message.tag === "string") {
    const tag = message.tag;
    updateTranscript(() => {
      const line = currentBotLine();
      line.tags.add(tag);
      renderBotLine(line);
    });
    return;
  }
  if (message?.type === "a2a_submission") {
    const callId = String(message.toolCallId);
    const result = message.result as A2ASubmission | undefined;
    if (result) {
      // The backend may report acceptance before buffered speech releases the tool frame.
      a2aSubmissions.set(callId, result);
      const card = cards.get(callId);
      if (card) applySubmission(card, result);
    }
    return;
  }
  if (message?.type === "a2a_task" && typeof message.agent === "string") {
    const task = message.task as {id?: string; status?: {state?: string}} | undefined;
    if (typeof task?.id === "string" && typeof task.status?.state === "string") {
      const state = normalizeTaskState(task.status.state);
      a2aStates.set(JSON.stringify([message.agent, task.id]), state);
      for (const card of cards.values()) {
        if (card.agent === message.agent && card.taskId === task.id) {
          card.taskState = state;
          renderCard(card);
        }
      }
    }
    return;
  }
}

function normalizeTaskState(state: string): string {
  return state.toLowerCase().replace(/^task_state_/, "");
}

function dispatch(event: VoiceEvent): void {
  voice = nextVoiceState(voice, event, performance.now());
  renderVoice();
  clearTimeout(thinkingTimer);
  if (voice.phase === "thinking") {
    const wait = voice.thinkingSince + THINKING_TIMEOUT_MS - performance.now();
    thinkingTimer = window.setTimeout(() => dispatch({ type: "tick" }), Math.max(0, wait));
  }
  if (voice.phase === "offline" || voice.muted) micLevel = 0;
  drawMeterSoon();
}

function drawMeterSoon(): void {
  meterFrame ||= requestAnimationFrame(() => {
    meterFrame = 0;
    // Rise at once, fall smoothly.
    shownLevel = Math.max(micLevel, shownLevel * 0.7);
    if (shownLevel < 0.01) shownLevel = 0;
    shell.setAudioLevel(shownLevel);
    if (shownLevel > micLevel) drawMeterSoon();
  });
}

function renderVoice(): void {
  const starting = connectionAttempt !== null || rejoinController !== null;
  shell.setVoice(starting ? "connecting" : voice.phase, voice.muted);
  if (switchingConversation || client.state === "disconnecting") connectButton.disabled = true;
}

function renderControls(state: TransportState): void {
  const busy = connectionAttempt !== null || switchingConversation || rejoinController !== null;
  const idle = IDLE_STATES.includes(state) && !busy;
  setLanguageBusy(!idle);
  renderVoice();
  newConversationButton.disabled = switchingConversation || (connectionAttempt !== null && !rejoinController);
  memoryAudioSelect.disabled = !idle || MEMORY_AUDIO_FROM_URL;
  recordCheckbox.disabled = !idle || RECORD_FROM_URL;
  settingsPanel.setDisabled(!idle);
}

function appendLine(role: "user" | "bot"): HTMLLIElement {
  const line = document.createElement("li");
  line.className = role;
  transcript.append(line);
  return line;
}

function currentBotLine(): BotLine {
  botLine ??= { element: appendLine("bot"), tags: new Set(), segments: [], streamedText: "" };
  return botLine;
}

function renderBotLine(line: BotLine, updateSubtitle = false): void {
  const badges = [...line.tags].map(tag => {
    const badge = document.createElement("span");
    badge.className = "action-tag";
    badge.textContent = tag;
    return badge;
  });
  const aggregatedText = line.segments.map((segment) => segment.textContent).join("");
  const streaming = line.streamedText.length > aggregatedText.length;
  const text = streaming ? line.streamedText : aggregatedText;
  line.element.replaceChildren(...badges, ...(streaming ? [document.createTextNode(text)] : line.segments));
  if (updateSubtitle && line === botLine && !waitingForBot && text) {
    shell.dispatch({
      type: "subtitle",
      subtitle: { speaker: "assistant", text, final: false },
      activate: !userSpeaking,
    });
  }
}

function showError(text: string): void {
  shell.dispatch({ type: "toast", toast: { id: "voice-error", tone: "error", text, dismissible: true } });
}

/** Adds a delegation card for a live or saved tool call. */
function addCard(toolCallId: string, goal: string, savedTask?: A2ASubmission): void {
  const item = document.createElement("li");
  item.className = "delegation-card";
  const button = document.createElement("button");
  button.type = "button";
  const body = document.createElement("span");
  body.className = "card-body";
  const kicker = document.createElement("span");
  kicker.className = "card-kicker";
  kicker.textContent = "交给后台的任务";
  const goalText = document.createElement("span");
  goalText.className = "card-goal";
  goalText.textContent = goal;
  const message = document.createElement("span");
  message.className = "card-message";
  message.hidden = true;
  body.append(kicker, goalText, message);
  const card: CardView = {
    outcome: "submitted",
    goal,
    agent: savedTask?.agent,
    taskId: savedTask?.task_id,
    taskState: savedTask?.task_state,
    badge: stateBadge("submitted"),
    message,
  };
  button.append(body, card.badge);
  button.disabled = true;
  item.append(button);
  cards.set(toolCallId, card);
  if (card.taskState === "historical") transcript.append(item);
  else updateTranscript(() => transcript.append(item));
  renderCard(card, card.taskState !== "historical");
}

function renderCard(card: CardView, refresh = true): void {
  const badge = stateBadge(cardState(card));
  card.badge.replaceWith(badge);
  card.badge = badge;
  if (refresh) syncDelegationPill();
}

function syncDelegationPill(): void {
  const active = [...cards.values()].reverse().find((candidate) => {
    return ACTIVE_TASK_STATES.has(cardState(candidate));
  });
  shell.dispatch({
    type: "pill",
    id: "delegation",
    item: active ? {
      id: "delegation",
      priority: 30,
      tone: "active",
      label: `后台任务 · ${stateView(cardState(active)).label}`,
      detail: active.goal || undefined,
      targetDrawer: true,
    } : null,
  });
}

function cardState(card: CardView): string {
  return card.outcome === "submitted" ? card.taskState ?? card.outcome : card.outcome;
}

/** Adds a search card: the query, then how the search ended. It links to nothing. */
function addSearchCard(toolCallId: string, query: string): void {
  const item = document.createElement("li");
  item.className = "delegation-card search-card";
  const button = document.createElement("button");
  button.type = "button";
  button.disabled = true;
  const body = document.createElement("span");
  body.className = "card-body";
  const kicker = document.createElement("span");
  kicker.className = "card-kicker";
  kicker.textContent = "web_search";
  const queryText = document.createElement("span");
  queryText.className = "card-goal";
  queryText.textContent = query;
  body.append(kicker, queryText);
  const card = {
    startedAt: performance.now(),
    stoppedAt: null,
    cancelled: false,
    outcome: null,
    badge: document.createElement("span"),
  };
  button.append(body, card.badge);
  item.append(button);
  searchCards.set(toolCallId, card);
  updateTranscript(() => transcript.append(item));
  renderSearchCard(card);
}

function renderSearchCard(card: SearchCard & { badge: HTMLElement }): void {
  const badge = viewBadge(searchCardView(card));
  card.badge.replaceWith(badge);
  card.badge = badge;
}

/** Fetches JSON from `path`, relative to the page so a path prefix is kept. */
async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(new URL(path, location.href), init);
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return (await response.json()) as T;
}

function describeError(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** Empties the transcript, the delegation and search cards and the board. */
function resetConversation(): void {
  shell.dispatch({ type: "clearSubtitles" });
  lectureIntent.clear();
  shell.dispatch({ type: "pill", id: "delegation", item: null });
  transcript.replaceChildren();
  cards.clear();
  jobCards.clear();
  a2aStates.clear();
  a2aSubmissions.clear();
  searchCards.clear();
  userLine = null;
  botLine = null;
  botSegments.clear();
  userSpeaking = false;
  waitingForBot = false;
  shell.resetTranscriptFollow();
  emptyGuide.hidden = false;
  lectureState = "";
  lecturePage = null;
  lectureBoard.clear();
}

/** Shows a saved conversation: its turns and delegation cards in the transcript. */
function showConversation(record: ConversationRecord): void {
  resetConversation();
  conversationId = record.id;
  updateTranscript(() => {
    for (const [index, entry] of transcriptEntries(record.turns).entries()) {
      if (entry.kind === "delegation") {
        addCard(`history-${index}`, entry.goal, { ...entry.a2a, task_state: "historical" });
      } else {
        appendLine(entry.kind).textContent = entry.text;
      }
    }
    for (const job of record.jobs ?? []) jobCards.receive(job);
  });
  syncDelegationPill();
}

/** Resume a call on history selection, but leave a new conversation open for language selection. */
async function switchConversation(change: () => void | Promise<void>): Promise<void> {
  if (switchingConversation || (connectionAttempt && !rejoinController)) return;
  const wasConnected = client.state === "ready" && !connectionAttempt && !rejoinController;
  switchingConversation = true;
  renderControls(client.state);
  try {
    await hangUp();
    await change();
  } finally {
    switchingConversation = false;
    renderControls(client.state);
    if (wasConnected && conversationId !== null) await connect();
  }
}

function startNewConversation(): Promise<void> {
  return switchConversation(() => {
    conversationId = null;
    resetConversation();
    shell.dispatch({ type: "drawerTab", tab: "current" });
    shell.dispatch({ type: "panel", panel: "settings", open: false });
  });
}

async function loadConversation(id: string): Promise<void> {
  try {
    await switchConversation(async () => {
      showConversation(await fetchJson<ConversationRecord>(`conversations/${encodeURIComponent(id)}`));
      shell.dispatch({ type: "drawerTab", tab: "current" });
    });
  } catch (error) {
    showError(`读取对话失败：${describeError(error)}`);
  }
}

function renderHistory(entries: ConversationSummary[]): void {
  const now = new Date();
  historyEmpty.hidden = entries.length > 0;
  historyList.replaceChildren(
    ...entries.map((entry) => {
      const item = document.createElement("li");
      const open = document.createElement("button");
      open.type = "button";
      open.className = "history-entry";
      const title = document.createElement("span");
      title.className = "history-title";
      title.textContent = entry.title || "（无标题）";
      const time = document.createElement("time");
      time.dateTime = entry.updated_at;
      time.textContent = historyTime(entry.updated_at, now);
      open.append(title, time);
      const current = entry.id === conversationId;
      if (current) open.setAttribute("aria-current", "true");
      open.addEventListener("click", () => void loadConversation(entry.id));
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "icon-button history-delete";
      remove.textContent = "×";
      remove.setAttribute("aria-label", `删除对话"${title.textContent}"`);
      remove.disabled = current && conversationInUse();
      remove.title = remove.disabled ? "先结束或切换对话再删除" : "删除";
      remove.addEventListener("click", () => void deleteConversation(entry));
      item.append(open, remove);
      return item;
    }),
  );
}

let historyRequest = 0;
async function refreshHistory(): Promise<void> {
  const request = ++historyRequest;
  try {
    const { conversations } = await fetchJson<{ conversations: ConversationSummary[] }>("conversations");
    if (request === historyRequest) renderHistory(conversations);
  } catch (error) {
    if (request === historyRequest) showError(`读取历史失败：${describeError(error)}`);
  }
}

async function deleteConversation(entry: ConversationSummary): Promise<void> {
  if (entry.id === conversationId && conversationInUse()) return;
  if (!confirm(`删除对话"${entry.title || "（无标题）"}"？`)) return;
  try {
    await fetchJson(`conversations/${encodeURIComponent(entry.id)}`, { method: "DELETE" });
  } catch (error) {
    showError(`删除对话失败：${describeError(error)}`);
    return;
  }
  if (entry.id === conversationId) await startNewConversation();
  await refreshHistory();
}

function conversationInUse(): boolean {
  return connectionAttempt !== null || rejoinController !== null || !IDLE_STATES.includes(client.state);
}

const settingsPanel = mountSettingsPanel();
const urlSchemes = pickSchemes(sessionSearch);
// The memory audio selector and the record checkbox start at their URL parameter, else the
// stored choice, else the server's default; a choice made in them is stored for the next visit.
// The defaults are null until /turn-schemes answers.
let memoryAudioDefault: MemoryAudio | null = null;
let recordDefault: RecordChoice | null = null;
function showSessionOptions(): void {
  const memoryAudio = pickOption(
    sessionSearch,
    "memory_audio",
    MEMORY_AUDIO,
    localStorage.getItem("memory-audio"),
    memoryAudioDefault,
  );
  if (typeof memoryAudio === "string") memoryAudioSelect.value = memoryAudio;
  const record = pickOption(
    sessionSearch,
    "record",
    RECORD,
    localStorage.getItem("record"),
    recordDefault,
  );
  if (typeof record === "string") recordCheckbox.checked = record === "on";
}
memoryAudioSelect.addEventListener("change", () =>
  localStorage.setItem("memory-audio", memoryAudioSelect.value),
);
recordCheckbox.addEventListener("change", () =>
  localStorage.setItem("record", recordCheckbox.checked ? "on" : "off"),
);
showSessionOptions();
memoryAudioSelect.disabled = MEMORY_AUDIO_FROM_URL;
if (MEMORY_AUDIO_FROM_URL) memoryAudioSelect.title = "地址里的 memory_audio 参数优先";
recordCheckbox.disabled = RECORD_FROM_URL;
if (RECORD_FROM_URL) recordCheckbox.title = "地址里的 record 参数优先";
fetchJson<Settings & { memory_audio: string; record: string }>("turn-schemes")
  .then((defaults) => {
    if (isOneOf(MEMORY_AUDIO, defaults.memory_audio)) memoryAudioDefault = defaults.memory_audio;
    if (isOneOf(RECORD, defaults.record)) recordDefault = defaults.record;
    showSessionOptions();
    settingsPanel.showDefaults(defaults);
  })
  .catch((error) => console.warn("turn-schemes", error));

/** Connects to the current conversation, reserving an id first for a new one. */
async function connect(retry?: { mode: "held" | "playing"; cut: string }): Promise<boolean> {
  if (connectionAttempt || !IDLE_STATES.includes(client.state) || switchingConversation
      || (rejoinController && !retry)) return false;
  if ("error" in urlSchemes) {
    showError(urlSchemes.error);
    return false;
  }
  const settings = settingsPanel.overrides();
  if ("error" in settings) {
    showError(settings.error);
    return false;
  }
  // Until the server's defaults load, an untouched control only shows a placeholder: connect
  // with a URL or stored choice, else leave the option to the server.
  const memoryAudio = pickOption(
    sessionSearch,
    "memory_audio",
    MEMORY_AUDIO,
    memoryAudioDefault === null ? localStorage.getItem("memory-audio") : memoryAudioSelect.value,
    memoryAudioDefault,
  );
  if (memoryAudio !== null && typeof memoryAudio !== "string") {
    showError(memoryAudio.error);
    return false;
  }
  const record = pickOption(
    sessionSearch,
    "record",
    RECORD,
    recordDefault === null ? localStorage.getItem("record") : recordCheckbox.checked ? "on" : "off",
    recordDefault,
  );
  if (record !== null && typeof record !== "string") {
    showError(record.error);
    return false;
  }
  const controller = new AbortController();
  const { signal } = controller;
  const session = activeSession;
  connectionAttempt = controller;
  renderControls(client.state);
  try {
    signal.throwIfAborted();
    if (conversationId === null) {
      const { id } = await fetchJson<{ id: string }>("conversations", { method: "POST", signal });
      signal.throwIfAborted();
      conversationId = id;
    }
    session.client.enableMic(!voice.muted);
    // Explicit initialization lets a device error reject this attempt.
    await session.initDevices();
    signal.throwIfAborted();
    const wsUrl = new URL(conversationSocketUrl(location.href, conversationId));
    wsUrl.searchParams.set("language", document.documentElement.lang === "en" ? "en" : "zh");
    for (const [key, value] of Object.entries({ ...urlSchemes, ...settings.overrides })) {
      wsUrl.searchParams.set(key, String(value));
    }
    if (memoryAudio !== null) wsUrl.searchParams.set("memory_audio", memoryAudio);
    if (record !== null) wsUrl.searchParams.set("record", record);
    if (retry) {
      wsUrl.searchParams.set("rejoin", retry.mode);
      wsUrl.searchParams.set("cut", retry.cut);
    }
    turnSchemesStatus.textContent = "";
    turnSchemesStatus.title = "";
    settingsPanel.showEffective(undefined);
    latencyPanel.reset();
    if (captureAudio) {
      const captureId = Array.from(crypto.getRandomValues(new Uint8Array(8)), (byte) =>
        byte.toString(16).padStart(2, "0"),
      ).join("");
      session.setCaptureId(captureId);
      wsUrl.searchParams.set("debug_audio", captureId);
    }
    await attempts.run(session.connect(wsUrl.href), READY_LIMIT_MS);
    signal.throwIfAborted();
  } catch (error) {
    if (connectionAttempt === controller) {
      if (!retry) showError(`连接失败：${describeError(error)}`);
      await session.retire();
      if (connectionAttempt === controller) replaceVoiceSession();
    }
    return false;
  } finally {
    if (connectionAttempt === controller) {
      connectionAttempt = null;
      renderControls(client.state);
    }
  }
  lineWanted = true;
  if (["voice-error", "rejoin"].includes(shell.getState().toast?.id ?? "")) {
    shell.dispatch({ type: "toast", toast: null });
  }
  sendCourses();
  sendView();
  sendMaterial();
  return true;
}

/** Ending a call keeps its conversation available for the next connect. */
async function hangUp(): Promise<void> {
  lineWanted = false;
  rejoinController?.abort();
  rejoinController = null;
  rejoinAttempts = 0;
  rejoinedAt = -Infinity;
  if (shell.getState().toast?.id === "rejoin") shell.dispatch({ type: "toast", toast: null });
  lectureState = "";
  lectureBoard.lecture("");
  const attempt = connectionAttempt;
  if (attempt) {
    attempt.abort(CALL_CANCELLED);
    attempts.fail(CALL_CANCELLED.message);
    replaceVoiceSession();
  } else if (client.state === "disconnecting" || !IDLE_STATES.includes(client.state)) {
    await disconnectVoiceClient(client);
  }
  renderControls(client.state);
}

async function rejoin(cut: string): Promise<void> {
  const controller = new AbortController();
  rejoinController = controller;
  if (performance.now() - rejoinedAt > REJOIN_MIN_GAP_MS) rejoinAttempts = 0;
  const mode = lectureState === "paused" ? "held" : "playing";
  renderControls(client.state);
  const { outcome, attempts: made } = await rejoinLine({
    wanted: () => lineWanted && !controller.signal.aborted,
    state: () => client.state,
    connecting: () => connectionAttempt !== null,
    connect: () => connect({ mode, cut }),
    report: (attempt, of) => shell.dispatch({
      type: "toast",
      toast: {
        id: "rejoin", tone: "info", dismissible: false,
        text: `连接中断，正在自动重连（第 ${attempt} / ${of} 次）…`,
      },
    }),
    sleep: (ms) => rejoinWait(ms, controller.signal),
  }, REJOIN_WAITS_MS, rejoinAttempts, HANG_UP_LIMIT_MS);
  if (controller.signal.aborted) return;
  rejoinController = null;
  rejoinAttempts = made;
  rejoinedAt = performance.now();
  if (outcome === "failed") {
    lineWanted = false;
    rejoinAttempts = 0;
    lectureState = "";
    lectureBoard.lecture("");
    shell.dispatch({
      type: "toast",
      toast: {
        id: "rejoin", tone: "error", dismissible: true,
        text: `自动重连 ${REJOIN_WAITS_MS.length} 次均未成功。请检查网络后点击“开始通话”。`,
      },
    });
  }
  renderControls(client.state);
}

let captureUploads = Promise.resolve();

/** Upload a capture batch to the current connection's capture, after the ones before it. */
function uploadCapture(id: string, batch: CaptureBatch): void {
  const body = JSON.stringify({ ...batch, pcm: toBase64(batch.pcm) });
  captureUploads = captureUploads
    .then(() =>
      fetchJson(`debug/audio/${id}/played`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body,
      }),
    )
    .then(
      () => undefined,
      (error) => console.warn("audio capture upload failed", error),
    );
}

function onTransportStateChanged(state: TransportState): void {
  dispatch({ type: "transport", state });
  if (state === "disconnected" || state === "error") {
    attempts.fail(`连接在服务端就绪前中断（${state}）`);
    liveOutputStream = false;
    userSpeaking = false;
    waitingForBot = false;
    userLine = null;
    botLine = null;
    lecturePage = null;
    transcriptConnection += 1;
    botSegments.clear();
    shell.dispatch({ type: "clearSubtitles" });
    lectureIntent.clear();
    shell.dispatch({ type: "pill", id: "delegation", item: null });
    if (!rejoinController) {
      lectureState = "";
      lectureBoard.lecture("");
    }
  }
  renderControls(state);
  latencyPanel.transportChanged(state);
  if (historySelected && (state === "disconnected" || state === "ready")) void refreshHistory();
}

function newVoiceSession() {
  return createVoiceClient((guard) => ({
    onTransportStateChanged: guard(onTransportStateChanged),
    onUserStartedSpeaking: guard(() => {
      memoryPanel.userStarted();
      userSpeaking = true;
      waitingForBot = true;
      botLine = null;
      if (liveOutputStream) {
        updateTranscript(() => {
          userLine ??= appendLine("user");
        });
      }
      dispatch({ type: "userStarted" });
      shell.dispatch({ type: "userStarted" });
    }),
    onUserStoppedSpeaking: guard(() => {
      userSpeaking = false;
      dispatch({ type: "userStopped" });
    }),
    onBotStartedSpeaking: guard(() => {
      if (!userSpeaking) {
        waitingForBot = false;
        shell.dispatch({ type: "botStarted" });
      }
      dispatch({ type: "botStarted" });
      const line = botLine;
      if (line) updateTranscript(() => renderBotLine(line, true));
    }),
    onBotStoppedSpeaking: guard(() => {
      dispatch({ type: "botStopped" });
      const subtitle = shell.getState().assistantSubtitle;
      if (subtitle) {
        shell.dispatch({ type: "subtitle", subtitle: { ...subtitle, final: true }, activate: false });
      }
    }),
    onLocalAudioLevel: guard((level) => {
      if (voice.phase === "offline" || voice.muted) return;
      const db = 20 * Math.log10(Math.max(level, 1e-6));
      micLevel = Math.min(1, Math.max(0, (db - METER_FLOOR_DB) / METER_RANGE_DB));
      drawMeterSoon();
    }),
    onUserInput: guard((data: UserInputData) =>
      updateTranscript(() => {
        const backchannel = data.input_type === "backchannel";
        shell.dispatch({
          type: "subtitle",
          subtitle: { speaker: "user", text: data.text, final: data.final },
          activate: !backchannel && (userSpeaking || voice.phase !== "speaking"),
        });
        if (backchannel) {
          appendLine("user").textContent = data.text;
          return;
        }
        userLine ??= appendLine("user");
        userLine.textContent = data.text;
        userLine.classList.toggle("interim", !data.final);
        if (data.final) userLine = null;
      })),
    onBotLlmStarted: guard(() => {
      botLine = null;
      waitingForBot = false;
      dispatch({ type: "botLlmStarted" });
    }),
    onBotLlmText: guard((data) => {
      if (!liveOutputStream) return;
      updateTranscript(() => {
        const line = currentBotLine();
        line.streamedText += data.text;
        renderBotLine(line, true);
      });
    }),
    onBotOutput: guard((data: BotOutputData) =>
      updateTranscript(() => {
        const id = data.segment_id;
        const previous = id === undefined ? undefined : botSegments.get(id);
        if (previous) {
          previous.segment.textContent = data.text;
          renderBotLine(previous.line, true);
          return;
        }
        const line = currentBotLine();
        const segment = document.createElement("span");
        segment.textContent = data.text;
        if (id !== undefined) {
          segment.dataset.botSegment = `${transcriptConnection}:${id}`;
          botSegments.set(id, { line, segment });
        }
        line.segments.push(segment);
        renderBotLine(line, true);
      })),
    onLLMFunctionCallInProgress: guard((data: LLMFunctionCallInProgressData) => {
      if (data.function_name === "web_search") {
        addSearchCard(data.tool_call_id, String(data.arguments?.query ?? ""));
      } else if (data.function_name === "send_message" || data.function_name === "lecture_board") {
        addCard(data.tool_call_id, String(data.arguments?.message ?? data.arguments?.request ?? ""));
        const accepted = a2aSubmissions.get(data.tool_call_id);
        const card = cards.get(data.tool_call_id);
        if (card && accepted) applySubmission(card, accepted);
      }
    }),
    onLLMFunctionCallStopped: guard((data: LLMFunctionCallStoppedData) => {
      const search = searchCards.get(data.tool_call_id);
      if (search) {
        search.stoppedAt = performance.now();
        search.cancelled = Boolean(data.cancelled);
        renderSearchCard(search);
        return;
      }
      const card = cards.get(data.tool_call_id);
      if (!card) return;
      const result = data.result as (A2ASubmission & { message?: string }) | undefined;
      if (data.cancelled) {
        card.outcome = "cancelled";
      } else if (result?.status === "accepted") {
        applySubmission(card, result);
        return;
      } else if (result?.status === "result") {
        card.taskState = "completed";
      } else if (result?.status === "error") {
        card.outcome = "failed";
        card.message.textContent = result.message ?? "";
        card.message.hidden = !result.message;
      } else if (!card.taskId) {
        // Ignored requests and calls without a receipt have no active task to track.
        card.outcome = "cancelled";
        card.message.textContent = result?.message ?? "";
        card.message.hidden = !result?.message;
      }
      renderCard(card);
    }),
    onServerMessage: guard((data) => {
      memoryPanel.receive(data);
      latencyPanel.receive(data);
      onServerMessage(data);
    }),
    onError: guard((message: RTVIMessage) => {
      const { error, fatal } = message.data as ErrorData;
      const cut = /websocket (connection closed|error|connection timed out|reconnect failed)/.test(error);
      if (cut && client.state === "disconnecting") return;
      console.warn("voice session error", { error, at: new Date().toISOString() });
      if (fatal && connectionAttempt) {
        connectionAttempt.abort(new Error(error));
        attempts.fail(error);
        return;
      }
      if (cut && fatal && rejoinController) return;
      if (cut && fatal && lineWanted) {
        void rejoin(error.slice(0, 80));
        return;
      }
      if (fatal) lineWanted = false;
      showError(`错误：${error}`);
    }),
    onMessageError: guard((message: RTVIMessage) =>
      showError(`请求失败：${(message.data as ErrorData).error}`)),
  }), captureAudio ? uploadCapture : null);
}

let activeSession = newVoiceSession();
let { client } = activeSession;

function replaceVoiceSession(): void {
  connectionAttempt = null;
  void activeSession.retire();
  activeSession = newVoiceSession();
  client = activeSession.client;
  onTransportStateChanged("disconnected");
}

const memoryPanel = mountMemoryPanel(shell.elements.memory);
const latencyPanel = mountLatencyPanel(() => client);
if (debugLatency) {
  shell.dispatch({ type: "panel", panel: "settings", open: true });
  shell.dispatch({ type: "debug", open: true });
}
renderControls(client.state);
newConversationButton.addEventListener("click", () => {
  void startNewConversation().catch((error) => showError(`新建对话失败：${describeError(error)}`));
});

if (captureAudio) {
  document.addEventListener("keydown", (event) => {
    const typing = event.target instanceof HTMLElement &&
      (event.target.isContentEditable || Boolean(event.target.closest("input, textarea, select")));
    if (event.key.toLowerCase() !== "k" || event.repeat || typing) return;
    activeSession.media.markGlitch();
    const toast = { id: "audio-glitch", tone: "info", text: "已标记卡顿", dismissible: true } as const;
    shell.dispatch({ type: "toast", toast });
    setTimeout(() => {
      if (shell.getState().toast === toast) shell.dispatch({ type: "toast", toast: null });
    }, 1000);
  });
}
