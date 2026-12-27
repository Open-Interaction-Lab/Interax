import {
  createShellState,
  nextShellState,
  shellStage,
  visibleStatusPill,
  type ShellAction,
  type ShellState,
} from "./shell-state";
import type { VoicePhase } from "../voice-state";

export interface VoiceShellSlots {
  topLeft?: (container: HTMLElement) => void;
  headerBadge?: (container: HTMLElement) => void;
  stageEmpty?: (container: HTMLElement) => void;
  boardControls?: (container: HTMLElement) => void;
  overlays?: (container: HTMLElement) => void;
}

export interface VoiceShellOptions {
  search?: string;
  slots?: VoiceShellSlots;
  onConnect?: () => void;
  onMute?: (muted: boolean) => void;
  onHangUp?: () => void;
  onStateChange?: (state: Readonly<ShellState>) => void;
  onDebugVisibilityChange?: () => void;
}

const icons = {
  records: '<path d="M4 6h16M4 12h16M4 18h11"/>',
  settings: '<path d="M4 7h16M4 17h16"/><circle cx="9" cy="7" r="2.5"/><circle cx="15" cy="17" r="2.5"/>',
  mic: '<rect x="9" y="3" width="6" height="12" rx="3"/><path d="M5.5 11.5a6.5 6.5 0 0 0 13 0M12 18v3m-3 0h6"/>',
  muted: '<path d="M3 3l18 18M9 9v3a3 3 0 0 0 5.1 2.1M9.3 4.7A3 3 0 0 1 15 6v4m-9.5 1.5a6.5 6.5 0 0 0 11.1 4.6M12 18v3m-3 0h6"/>',
  hangup: '<path d="M3 13c0-2 4-4 9-4s9 2 9 4v2c0 .6-.5 1-1.1.9l-4-.8a1 1 0 0 1-.8-1v-1.3a10 10 0 0 0-6.2 0v1.3a1 1 0 0 1-.8 1l-4 .8A1 1 0 0 1 3 15z"/>',
  close: '<path d="m6 6 12 12M18 6 6 18"/>',
  pin: '<path d="m15 3 6 6-3 1-3 3v3l-2 2-7-7 2-2h3l3-3zM9 15l-5 5"/>',
  up: '<path d="m6 15 6-6 6 6"/>',
  down: '<path d="m6 9 6 6 6-6"/>',
  left: '<path d="m15 6-6 6 6 6"/>',
  right: '<path d="m9 6 6 6-6 6"/>',
} as const;

function icon(name: keyof typeof icons): string {
  return `<svg viewBox="0 0 24 24" aria-hidden="true">${icons[name]}</svg>`;
}

const voiceLabels: Record<VoicePhase, string> = {
  offline: "开始通话",
  connecting: "连接中",
  listening: "聆听中",
  thinking: "思考中",
  speaking: "说话中",
};

const settingsMarkup = `
  <div class="shell-panel-heading">
    <h2 id="shell-settings-title">设置</h2>
    <button type="button" class="shell-icon" data-settings-close aria-label="关闭设置">${icon("close")}</button>
  </div>
  <div class="shell-settings-fields">
    <label>语音记忆
      <select id="memory-audio">
        <option value="off">关</option><option value="emotion">情绪</option>
        <option value="voiceprint">声纹</option><option value="both">都开</option>
      </select>
    </label>
    <label>录制 <input id="record" type="checkbox" checked></label>
    <span id="turn-schemes" class="scheme-status" role="status"></span>
    <button id="new-conversation" class="button" type="button">新对话</button>
  </div>
  <details class="shell-debug">
    <summary>开发者调试</summary>
    <div class="shell-debug-actions">
      <button id="settings-toggle" class="button button-small" type="button" aria-expanded="false" aria-controls="turn-settings">判停与打断</button>
      <button id="latency-toggle" class="button button-small" type="button" aria-expanded="false" aria-controls="latency-panel">延迟时间轴</button>
    </div>
    <section id="turn-settings" class="settings-panel" aria-label="判停与打断参数" hidden>
      <p class="latency-hint">下次连接时生效。留空使用服务端默认值，地址里的同名参数优先。</p>
      <div id="turn-settings-fields" class="settings-fields"></div>
      <div class="settings-actions">
        <button id="settings-reset" class="button button-small" type="button">恢复默认</button>
        <span id="settings-effective" class="settings-effective"></span>
      </div>
    </section>
    <section id="latency-panel" class="latency-panel" aria-label="会话时间轴和单轮详情" hidden>
      <div class="latency-toolbar">
        <button id="timeline-zoom-out" class="button button-small" type="button" aria-label="缩小时间轴">−</button>
        <button id="timeline-zoom-in" class="button button-small" type="button" aria-label="放大时间轴">+</button>
        <button id="timeline-follow" class="button button-small" type="button" aria-pressed="true">跟随最新</button>
      </div>
      <div class="timeline">
        <ol id="timeline-labels" class="timeline-labels"></ol>
        <div id="timeline-scroll" class="timeline-scroll"><div id="timeline-canvas" class="timeline-canvas"></div></div>
      </div>
      <div class="turn-detail">
        <div class="latency-turn-head"><span id="turn-title">还没有轮次</span><span id="turn-total"></span></div>
        <div id="turn-bar" class="latency-bar"></div>
        <div id="turn-stages" class="latency-stages"></div>
        <p id="turn-speculation" class="latency-hint" hidden></p>
        <ol id="turn-memory" class="latency-list"></ol>
        <table class="turn-calls">
          <thead><tr><th>组件</th><th>调用</th><th>开始</th><th>耗时</th><th>明细</th></tr></thead>
          <tbody id="turn-calls"></tbody>
        </table>
        <ol id="turn-decisions" class="latency-list"></ol>
      </div>
    </section>
    <section id="extension-panel" hidden></section>
  </details>
`;

const shellMarkup = `
  <header class="shell-topbar">
    <div class="shell-top-left">
      <button type="button" class="shell-top-button" data-drawer-toggle aria-label="对话记录" aria-controls="conversation" aria-expanded="false">${icon("records")}<span>对话记录</span></button>
      <div data-slot="topLeft"></div>
    </div>
    <div class="shell-heading">
      <span data-app-title>Interax</span>
      <div class="shell-collection" data-collection hidden>
        <button type="button" class="shell-top-button" data-collection-toggle aria-controls="shell-collections" aria-expanded="false" disabled>
          <span data-title></span><span data-collection-chevron hidden>${icon("down")}</span>
        </button>
        <nav id="shell-collections" data-collections class="shell-popover" aria-label="切换内容" hidden></nav>
      </div>
      <div data-slot="headerBadge"></div>
    </div>
    <div class="shell-top-actions">
      <button type="button" class="shell-top-button" id="language-toggle" aria-label="Switch to Chinese">中文</button>
    <button type="button" class="shell-icon shell-settings-toggle" data-settings-toggle aria-label="设置" aria-controls="shell-settings" aria-expanded="false">${icon("settings")}</button>
    </div>
  </header>
  <div class="shell-workspace">
    <button class="shell-scrim" type="button" data-scrim aria-label="关闭当前浮层" tabindex="-1" hidden></button>
    <section id="conversation" class="shell-conversation" aria-labelledby="shell-conversation-title" tabindex="-1" hidden>
      <header class="shell-panel-heading">
        <h2 id="shell-conversation-title">对话记录</h2>
        <div class="shell-drawer-actions">
          <button type="button" class="shell-icon" data-drawer-pin aria-label="固定对话记录" title="固定对话记录" aria-pressed="false">${icon("pin")}</button>
          <button type="button" class="shell-icon" data-drawer-close aria-label="关闭对话记录">${icon("close")}</button>
        </div>
      </header>
      <div class="shell-drawer-tabs" role="group" aria-label="对话记录视图">
        <button type="button" data-current-tab aria-controls="shell-current" aria-pressed="true">当前对话</button>
        <button type="button" id="history-toggle" aria-controls="history" aria-pressed="false">历史对话</button>
      </div>
      <div class="transcript-host">
        <div id="shell-current" class="shell-current">
          <p id="conversation-empty" class="conversation-empty">通话内容会显示在这里。</p>
          <ol id="transcript" aria-live="polite"></ol>
        </div>
        <section id="history" class="history-panel" aria-label="历史对话" hidden>
          <p id="history-empty" class="history-empty" hidden>还没有保存的对话</p>
          <ol id="history-list"></ol>
        </section>
      </div>
    </section>
    <main class="shell-stage" aria-label="画板舞台">
      <div class="shell-stage-empty" data-slot="stageEmpty">
        <div class="shell-welcome">
          <div class="shell-welcome-mark" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></div>
          <h1>用声音开启对话</h1>
          <p>点下方的麦克风开始。你可以直接提问，也可以请助手把想法画出来。</p>
          <ul>
            <li>“帮我把这个想法画成一张图”</li>
            <li>“用一张图比较这两个方案”</li>
          </ul>
        </div>
      </div>
      <section id="html-board" aria-label="页面展示区" hidden>
        <div data-canvas class="html-canvas"><p data-empty class="html-empty">这份内容暂时没有页面。</p></div>
        <div class="shell-board-controls">
          <div data-slot="boardControls"></div>
          <p data-notice class="html-notice" role="status" hidden></p>
          <div class="shell-pagination" role="group" aria-label="翻页">
            <button data-previous class="shell-icon" type="button" aria-label="上一页" title="上一页" disabled>${icon("left")}</button>
            <button data-position class="shell-page-position" type="button" aria-label="页面目录" aria-controls="shell-pages" aria-expanded="false" disabled></button>
            <button data-next class="shell-icon" type="button" aria-label="下一页" title="下一页" disabled>${icon("right")}</button>
            <nav id="shell-pages" data-pages class="shell-popover" aria-label="切换页面" hidden></nav>
          </div>
        </div>
      </section>
    </main>
    <div class="shell-dock-area">
      <div class="shell-status" hidden aria-live="polite">
        <button class="shell-status-pill" type="button" aria-controls="shell-pill-detail" aria-expanded="false">
          <i aria-hidden="true"></i><span data-pill-label></span><span data-pill-chevron>${icon("up")}</span>
        </button>
        <div id="shell-pill-detail" class="shell-pill-detail" hidden>
          <p data-pill-detail></p>
          <button type="button" class="button button-small" data-pill-drawer>打开对话记录</button>
        </div>
      </div>
      <div id="voice-status" class="shell-dock" data-phase="offline">
        <div class="shell-subtitle" data-track="user" hidden>
          <span class="shell-speaker">你：</span>
          <span data-subtitle hidden></span>
          <span class="shell-subtitle-hint">直接开口说话…</span>
        </div>
        <div class="shell-call-controls">
          <button id="connect" class="shell-orb" type="button" aria-label="开始通话"><span data-mic-icon>${icon("mic")}</span></button>
          <button id="hangup" class="shell-hangup" type="button" aria-label="结束通话" title="结束通话" hidden>${icon("hangup")}</button>
        </div>
        <div class="shell-voice-controls">
          <div class="shell-subtitle" data-track="assistant" hidden>
            <span class="shell-speaker">助手：</span><span data-subtitle></span>
          </div>
          <span id="state" role="status">开始通话</span>
          <button type="button" class="shell-icon" data-dock-drawer aria-label="展开对话记录" title="展开对话记录" aria-controls="conversation" aria-expanded="false">${icon("up")}</button>
        </div>
      </div>
    </div>
    <section id="shell-settings" class="shell-settings" aria-labelledby="shell-settings-title" tabindex="-1" hidden>${settingsMarkup}</section>
  </div>
  <div id="error" class="shell-toast" hidden>
    <span id="error-text" role="status"></span>
    <button id="error-close" class="shell-icon" type="button" aria-label="关闭提示">${icon("close")}</button>
  </div>
  <div class="shell-overlays" data-slot="overlays"></div>
`;

/** Mount once per page. Board content and component containers keep their identity across renders. */
export function mountVoiceShell(root: HTMLElement, options: VoiceShellOptions = {}) {
  const document = root.ownerDocument;
  const maybeWindow = document.defaultView;
  if (!maybeWindow) throw new Error("Voice shell requires a browsing context");
  const window = maybeWindow;
  const host = maybeWindow;
  const events = new window.AbortController();
  const { signal } = events;
  root.classList.add("voice-shell");
  root.innerHTML = shellMarkup;

  function node<T extends HTMLElement = HTMLElement>(selector: string): T {
    const element = root.querySelector<T>(selector);
    if (!element) throw new Error(`Missing shell element: ${selector}`);
    return element;
  }

  const elements = {
    board: node("#html-board"),
    boardControls: node('[data-slot="boardControls"]'),
    headerBadge: node('[data-slot="headerBadge"]'),
    canvas: node<HTMLDivElement>("[data-canvas]"),
    pageTitle: node("[data-title]"),
    collections: node("[data-collections]"),
    collectionToggle: node<HTMLButtonElement>("[data-collection-toggle]"),
    pages: node("[data-pages]"),
    pagePosition: node<HTMLButtonElement>("[data-position]"),
    previousPage: node<HTMLButtonElement>("[data-previous]"),
    nextPage: node<HTMLButtonElement>("[data-next]"),
    boardNotice: node("[data-notice]"),
    transcript: node<HTMLOListElement>("#transcript"),
    conversationEmpty: node("#conversation-empty"),
    historyList: node<HTMLOListElement>("#history-list"),
    historyEmpty: node("#history-empty"),
    settings: node("#shell-settings"),
    debug: node<HTMLDetailsElement>(".shell-debug"),
    memory: node("#extension-panel"),
    connect: node<HTMLButtonElement>("#connect"),
    hangup: node<HTMLButtonElement>("#hangup"),
    newConversation: node<HTMLButtonElement>("#new-conversation"),
    memoryAudio: node<HTMLSelectElement>("#memory-audio"),
    record: node<HTMLInputElement>("#record"),
    schemes: node("#turn-schemes"),
  };

  const stage = node(".shell-stage");
  const stageEmpty = node('[data-slot="stageEmpty"]');
  const drawer = node("#conversation");
  const scrim = node("[data-scrim]");
  const drawerToggle = node("[data-drawer-toggle]");
  const dockDrawer = node("[data-dock-drawer]");
  const drawerPin = node("[data-drawer-pin]");
  const drawerClose = node("[data-drawer-close]");
  const current = node("#shell-current");
  const currentTab = node("[data-current-tab]");
  const history = node("#history");
  const historyTab = node("#history-toggle");
  const settingsToggle = node("[data-settings-toggle]");
  const appTitle = node("[data-app-title]");
  const collection = node("[data-collection]");
  const collectionChevron = node("[data-collection-chevron]");
  const dock = node("#voice-status");
  const micIcon = node("[data-mic-icon]");
  const voiceLabel = node("#state");
  const userTrack = node('[data-track="user"]');
  const userHint = node(".shell-subtitle-hint");
  const subtitleTracks = [userTrack, node('[data-track="assistant"]')].map((track) => {
    const caption = track.querySelector<HTMLElement>("[data-subtitle]")!;
    return {
      speaker: (track === userTrack ? "user" : "assistant") as "user" | "assistant",
      track,
      caption,
      targetChars: [] as string[],
      shownCount: 0,
      carry: 0,
      scrollPos: 0,
    };
  });
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  let subtitleFrame = 0;
  let subtitleLastTime = 0;
  const status = node(".shell-status");
  const pillButton = node<HTMLButtonElement>(".shell-status-pill");
  const pillLabel = node("[data-pill-label]");
  const pillChevron = node("[data-pill-chevron]");
  const pillDetail = node("#shell-pill-detail");
  const pillDetailText = node("[data-pill-detail]");
  const pillDrawer = node("[data-pill-drawer]");
  const toast = node("#error");
  const toastText = node("#error-text");
  const toastClose = node("#error-close");

  const slots = options.slots;
  slots?.topLeft?.(node('[data-slot="topLeft"]'));
  slots?.headerBadge?.(elements.headerBadge);
  if (slots?.stageEmpty) {
    stageEmpty.replaceChildren();
    slots.stageEmpty(stageEmpty);
  }
  slots?.boardControls?.(elements.boardControls);
  slots?.overlays?.(node('[data-slot="overlays"]'));

  let state = createShellState(options.search ?? window.location.search, root.clientWidth);
  let phase: VoicePhase = "offline";
  let muted = false;
  let expandedPill: string | null = null;
  let drawerTrigger: HTMLElement = drawerToggle;

  function setText(element: HTMLElement, value: string): void {
    if (element.textContent !== value) element.textContent = value;
  }

  function commonPrefix(left: readonly string[], right: readonly string[]): number {
    const limit = Math.min(left.length, right.length);
    let index = 0;
    while (index < limit && left[index] === right[index]) index += 1;
    return index;
  }

  function charCost(char: string): number {
    if (/[。！？.!?]/.test(char)) return 1.4;
    if (/[，、；：,;:]/.test(char)) return 1.15;
    if (/[\x20-\x7e]/.test(char)) return 0.5;
    return 1.0;
  }

  function syncTrackScroll(track: (typeof subtitleTracks)[number], instant: boolean, dt = 0): boolean {
    const maxScroll = Math.max(0, track.caption.scrollWidth - track.caption.clientWidth);
    if (instant || reducedMotion.matches || Math.abs(maxScroll - track.scrollPos) < 0.5) {
      track.scrollPos = maxScroll;
    } else {
      const alpha = 1 - Math.exp(-Math.min(dt, 0.1) * 8.5);
      track.scrollPos += (maxScroll - track.scrollPos) * alpha;
      if (Math.abs(maxScroll - track.scrollPos) < 0.5) track.scrollPos = maxScroll;
    }
    track.caption.scrollLeft = track.scrollPos;
    track.caption.dataset.overflow = String(maxScroll > 1);
    track.caption.dataset.scrolled = String(track.scrollPos > 1);
    return Math.abs(maxScroll - track.scrollPos) >= 0.5;
  }

  function stopSubtitleAnimation(): void {
    if (subtitleFrame) {
      host.cancelAnimationFrame(subtitleFrame);
      subtitleFrame = 0;
    }
    subtitleLastTime = 0;
  }

  function stepSubtitles(now: number): void {
    subtitleFrame = 0;
    const dt = subtitleLastTime > 0 ? Math.min(0.1, Math.max(0.008, (now - subtitleLastTime) / 1000)) : 0.016;
    subtitleLastTime = now;
    let needsMore = false;
    const assistantFinished = Boolean(state.assistantSubtitle?.final) && phase !== "speaking";
    for (const item of subtitleTracks) {
      if (item.track.hidden) continue;
      if (item.shownCount < item.targetChars.length) {
        const backlog = item.targetChars.length - item.shownCount;
        // Slightly ahead of Mandarin TTS (~5.5-6.5 chars/s) with a gentle cap for long blocks.
        const rate = assistantFinished
          ? 16
          : backlog > 30 ? Math.min(11, 7.5 + (backlog - 30) * 0.08) : 7.5;
        item.carry += rate * dt;
        let progressed = false;
        while (item.shownCount < item.targetChars.length) {
          const cost = charCost(item.targetChars[item.shownCount]!);
          if (item.carry < cost) break;
          item.carry -= cost;
          item.shownCount += 1;
          progressed = true;
        }
        if (progressed) {
          setText(item.caption, item.targetChars.slice(0, item.shownCount).join(""));
        }
        if (item.shownCount < item.targetChars.length) needsMore = true;
      }
      if (syncTrackScroll(item, false, dt)) needsMore = true;
    }
    if (needsMore) {
      subtitleFrame = host.requestAnimationFrame(stepSubtitles);
    } else {
      subtitleLastTime = 0;
    }
  }

  function ensureSubtitleAnimation(): void {
    if (!subtitleFrame && !reducedMotion.matches) {
      subtitleLastTime = 0;
      subtitleFrame = host.requestAnimationFrame(stepSubtitles);
    }
  }

  function renderSubtitles(resized = false): void {
    const userText = state.userSubtitle?.text ?? "";
    const assistantText = state.assistantSubtitle?.text ?? "";
    const compactSpeaker = state.activeSpeaker === "assistant"
      ? (assistantText ? "assistant" : "user")
      : (userText ? "user" : "assistant");
    userHint.hidden = Boolean(userText);
    setText(userHint, muted ? "麦克风已静音" : "直接开口说话…");

    let animate = false;
    for (const item of subtitleTracks) {
      const isUser = item.speaker === "user";
      const value = isUser ? userText : assistantText;
      const wasHidden = Boolean(item.track.hidden);
      item.track.hidden = phase === "offline" || (state.compactViewport
        ? !value || item.speaker !== compactSpeaker
        : !isUser && !value);
      item.track.dataset.active = String(state.activeSpeaker === item.speaker);
      item.caption.hidden = !value;

      if (!value) {
        item.targetChars = [];
        item.shownCount = 0;
        item.carry = 0;
        item.scrollPos = 0;
        setText(item.caption, "");
        syncTrackScroll(item, true);
        continue;
      }

      const nextChars = Array.from(value);
      const targetChanged = nextChars.length !== item.targetChars.length ||
        commonPrefix(nextChars, item.targetChars) !== nextChars.length;

      if (isUser || reducedMotion.matches) {
        item.targetChars = nextChars;
        item.shownCount = nextChars.length;
        item.carry = 0;
        setText(item.caption, value);
        if (!item.track.hidden) {
          const instant = wasHidden || resized || !targetChanged;
          if (syncTrackScroll(item, instant)) animate = true;
        }
      } else if (targetChanged) {
        const shownChars = item.targetChars.slice(0, item.shownCount);
        const prefix = commonPrefix(shownChars, nextChars);
        item.targetChars = nextChars;
        if (prefix === 0) {
          item.scrollPos = 0;
          item.carry = 0;
          item.shownCount = Math.min(1, nextChars.length);
        } else if (prefix < item.shownCount) {
          item.shownCount = prefix;
          item.carry = 0;
        } else if (item.shownCount === 0) {
          item.shownCount = Math.min(1, nextChars.length);
        }
        setText(item.caption, item.targetChars.slice(0, item.shownCount).join(""));
        if (!item.track.hidden) {
          if (syncTrackScroll(item, wasHidden || prefix === 0) || item.shownCount < item.targetChars.length) {
            animate = true;
          }
        }
      } else if (!item.track.hidden && (wasHidden || resized)) {
        if (syncTrackScroll(item, true) || item.shownCount < item.targetChars.length) {
          animate = true;
        }
      } else if (!item.track.hidden && item.shownCount < item.targetChars.length) {
        animate = true;
      }
    }
    if (animate) ensureSubtitleAnimation();
    else if (phase === "offline") stopSubtitleAnimation();
  }

  function render(subtitleLayoutChanged = false): void {
    const mode = shellStage(state);
    const voiceOnly = mode === "voice-only";
    const floatingDrawer = !voiceOnly && state.drawer === "overlay";
    const drawerVisible = voiceOnly || state.drawer !== "closed";
    const drawerMode = voiceOnly ? "inline" : state.drawer;
    root.dataset.stage = mode;
    root.dataset.drawer = drawerMode;
    stage.hidden = voiceOnly;
    stageEmpty.hidden = mode !== "empty";
    elements.board.hidden = mode !== "board";
    appTitle.hidden = mode === "board";
    collection.hidden = mode !== "board";
    drawer.hidden = !drawerVisible;
    drawerPin.hidden = state.compactViewport || voiceOnly;
    drawerPin.setAttribute("aria-pressed", String(state.drawer === "pinned"));
    const pinLabel = state.drawer === "pinned" ? "取消固定" : "固定对话记录";
    drawerPin.setAttribute("aria-label", pinLabel);
    drawerPin.title = pinLabel;
    drawerClose.hidden = voiceOnly;
    drawerToggle.hidden = voiceOnly;
    dockDrawer.hidden = voiceOnly;
    drawerToggle.setAttribute("aria-expanded", String(drawerVisible));
    dockDrawer.setAttribute("aria-expanded", String(drawerVisible));
    current.hidden = state.drawerTab !== "current";
    history.hidden = state.drawerTab !== "history";
    currentTab.setAttribute("aria-pressed", String(!current.hidden));
    historyTab.setAttribute("aria-pressed", String(!history.hidden));

    scrim.hidden = !floatingDrawer && !state.settingsOpen && !state.extensionOpen;
    stage.inert = floatingDrawer || state.settingsOpen || state.extensionOpen;
    drawer.inert = state.settingsOpen || state.extensionOpen;
    elements.settings.hidden = !state.settingsOpen;
    settingsToggle.setAttribute("aria-expanded", String(state.settingsOpen));
    if (elements.debug.open !== state.debugOpen) elements.debug.open = state.debugOpen;
    elements.collections.hidden = !state.collectionMenuOpen;
    elements.collectionToggle.setAttribute("aria-expanded", String(state.collectionMenuOpen));
    elements.pages.hidden = !state.pagePickerOpen;
    elements.pagePosition.setAttribute("aria-expanded", String(state.pagePickerOpen));

    renderSubtitles(subtitleLayoutChanged);

    const pill = visibleStatusPill(state);
    if (expandedPill !== pill?.id || state.settingsOpen || state.extensionOpen ||
        state.drawer === "overlay" || state.pagePickerOpen || state.collectionMenuOpen) {
      expandedPill = null;
    }
    status.hidden = !pill;
    pillButton.dataset.tone = pill?.tone ?? "";
    pillButton.disabled = !pill?.detail && !pill?.targetDrawer;
    setText(pillLabel, pill?.label ?? "");
    pillChevron.hidden = pillButton.disabled;
    pillDetail.hidden = expandedPill === null || !pill?.detail;
    pillButton.setAttribute("aria-expanded", String(!pillDetail.hidden));
    // Goals and model summaries are authored content, even when they match UI labels.
    pillDetailText.translate = pill?.id !== "delegation" && pill?.id !== "intent";
    setText(pillDetailText, pill?.detail ?? "");
    pillDrawer.hidden = !pill?.targetDrawer;

    toast.hidden = !state.toast;
    toast.dataset.tone = state.toast?.tone ?? "";
    setText(toastText, state.toast?.text ?? "");
    toastClose.hidden = !state.toast?.dismissible;
  }

  const { transcript, conversationEmpty } = elements;
  let followTranscript = true;
  // Within 48 px of the bottom, the transcript follows incoming lines.
  function trackTranscriptScroll(): void {
    if (transcript.clientHeight === 0) return;
    const fromBottom = transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight;
    followTranscript = fromBottom < 48;
  }

  function scrollTranscriptToEnd(): void {
    if (!current.hidden && !drawer.hidden && followTranscript) {
      transcript.scrollTop = transcript.scrollHeight;
    }
  }

  function updateTranscript(change: () => void): void {
    trackTranscriptScroll();
    change();
    conversationEmpty.hidden = transcript.childElementCount > 0;
    scrollTranscriptToEnd();
  }

  transcript.addEventListener("scroll", trackTranscriptScroll, { signal });

  function dispatch(action: ShellAction): void {
    if (phase === "offline" && (
      action.type === "subtitle" || action.type === "userStarted" || action.type === "botStarted"
    )) return;
    const transcriptWasVisible = !current.hidden && !drawer.hidden;
    const debugWasVisible = state.settingsOpen && state.debugOpen;
    const previous = state;
    state = nextShellState(state, action);
    if (state === previous) return;
    render(action.type === "viewport" || (state.drawer !== previous.drawer &&
      (state.drawer === "pinned" || previous.drawer === "pinned")));
    if (!transcriptWasVisible) scrollTranscriptToEnd();
    if (debugWasVisible !== (state.settingsOpen && state.debugOpen)) {
      options.onDebugVisibilityChange?.();
    }
    options.onStateChange?.(state);
  }

  function setVoice(nextPhase: VoicePhase, nextMuted = false): void {
    phase = nextPhase;
    muted = nextMuted && phase !== "offline" && phase !== "connecting";
    const canMute = phase !== "offline" && phase !== "connecting";
    dock.dataset.phase = phase;
    dock.dataset.muted = String(muted);
    elements.connect.disabled = phase === "connecting";
    elements.hangup.hidden = phase === "offline";
    const callLabel = canMute ? (muted ? "取消静音" : "静音") : voiceLabels[phase];
    elements.connect.setAttribute("aria-label", canMute ? "静音" : callLabel);
    elements.connect.title = callLabel;
    if (phase === "offline" && (state.userSubtitle || state.assistantSubtitle || state.activeSpeaker)) {
      dispatch({ type: "clearSubtitles" });
    }
    if (canMute) {
      elements.connect.setAttribute("aria-pressed", String(muted));
    } else {
      elements.connect.removeAttribute("aria-pressed");
    }
    micIcon.innerHTML = icon(muted ? "muted" : "mic");
    setText(voiceLabel, muted ? "已静音" : voiceLabels[phase]);
    render();
  }

  function selectDrawer(trigger: HTMLElement): void {
    if (!state.boardEnabled) {
      dispatch({ type: "drawerTab", tab: "current" });
      drawer.focus();
    } else if (state.drawer === "closed") {
      openDrawer(trigger);
    } else {
      dispatch({ type: "drawer", mode: "closed" });
    }
  }

  function openDrawer(trigger: HTMLElement): void {
    drawerTrigger = trigger;
    if (state.boardEnabled && state.drawer === "closed") {
      dispatch({ type: "drawer", mode: "overlay" });
    }
    dispatch({ type: "drawerTab", tab: "current" });
    drawer.focus();
  }

  function closeFloating(): void {
    const previous = state;
    if (expandedPill && !previous.previewOpen && !previous.pagePickerOpen &&
        !previous.collectionMenuOpen && !previous.settingsOpen && !previous.extensionOpen) {
      expandedPill = null;
      render();
      pillButton.focus();
      return;
    }
    dispatch({ type: "escape" });
    if (previous.previewOpen) return;
    if (previous.settingsOpen) settingsToggle.focus();
    if (previous.pagePickerOpen) elements.pagePosition.focus();
    if (previous.collectionMenuOpen) elements.collectionToggle.focus();
    if (previous.drawer === "overlay" && state.drawer === "closed") drawerTrigger.focus();
  }

  function click(element: HTMLElement, handler: () => void): void {
    element.addEventListener("click", handler, { signal });
  }

  click(drawerToggle, () => selectDrawer(drawerToggle));
  click(dockDrawer, () => selectDrawer(dockDrawer));
  click(drawerClose, () => {
    dispatch({ type: "drawer", mode: "closed" });
    drawerTrigger.focus();
  });
  click(drawerPin, () => dispatch({
    type: "drawer", mode: state.drawer === "pinned" ? "overlay" : "pinned",
  }));
  click(currentTab, () => dispatch({ type: "drawerTab", tab: "current" }));
  click(historyTab, () => dispatch({ type: "drawerTab", tab: "history" }));
  click(scrim, closeFloating);
  click(settingsToggle, () => {
    const open = !state.settingsOpen;
    dispatch({ type: "panel", panel: "settings", open });
    if (open) elements.settings.focus();
  });
  click(node("[data-settings-close]"), closeFloating);
  click(elements.collectionToggle, () => dispatch({
    type: "panel", panel: "collectionMenu", open: !state.collectionMenuOpen,
  }));
  click(elements.pagePosition, () => dispatch({
    type: "panel", panel: "pagePicker", open: !state.pagePickerOpen,
  }));
  click(elements.connect, () => {
    if (phase === "offline") options.onConnect?.();
    else if (phase !== "connecting") options.onMute?.(!muted);
  });
  click(elements.hangup, () => options.onHangUp?.());
  click(pillButton, () => {
    const pill = visibleStatusPill(state);
    if (pill?.detail) {
      expandedPill = expandedPill === pill.id ? null : pill.id;
      render();
    } else if (pill?.targetDrawer) {
      openDrawer(pillButton);
    }
  });
  click(pillDrawer, () => {
    expandedPill = null;
    openDrawer(pillButton);
  });
  click(toastClose, () => dispatch({ type: "dismissToast" }));

  elements.debug.addEventListener("toggle", () => {
    if (elements.debug.open !== state.debugOpen) dispatch({ type: "debug", open: elements.debug.open });
  }, { signal });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || event.defaultPrevented) return;
    if (event.target instanceof window.Element && event.target.closest("dialog[open]")) return;
    closeFloating();
  }, { signal });
  root.addEventListener("close", (event) => {
    if (state.previewOpen && event.target instanceof window.HTMLDialogElement) {
      dispatch({ type: "preview", open: false });
    }
  }, { signal, capture: true });
  const resize = new window.ResizeObserver(([entry]) => {
    if ((entry.contentRect.width < 768) !== state.compactViewport) {
      dispatch({ type: "viewport", width: entry.contentRect.width });
    } else {
      renderSubtitles(true);
    }
  });
  resize.observe(root);
  setVoice("offline");

  return {
    elements,
    dispatch,
    updateTranscript,
    resetTranscriptFollow: () => { followTranscript = true; },
    getState: (): Readonly<ShellState> => state,
    setVoice,
    setAudioLevel(level: number): void {
      dock.style.setProperty("--level", String(Math.max(0, Math.min(level, 1))));
    },
    setCollectionCount(count: number): void {
      elements.collectionToggle.disabled = count < 2;
      collectionChevron.hidden = count < 2;
      if (count < 2 && state.collectionMenuOpen) {
        dispatch({ type: "panel", panel: "collectionMenu", open: false });
      }
    },
    dispose(): void {
      stopSubtitleAnimation();
      resize.disconnect();
      events.abort();
    },
  };
}
