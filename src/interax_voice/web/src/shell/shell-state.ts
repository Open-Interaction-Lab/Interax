export type DrawerMode = "closed" | "overlay" | "pinned";
export type DrawerTab = "current" | "history";
export type StageMode = "empty" | "board" | "voice-only";

const panelKeys = {
  pagePicker: "pagePickerOpen",
  collectionMenu: "collectionMenuOpen",
  settings: "settingsOpen",
  extension: "extensionOpen",
} as const;

export type FloatingPanel = keyof typeof panelKeys;
const closedPanels = {
  pagePickerOpen: false,
  collectionMenuOpen: false,
  settingsOpen: false,
  extensionOpen: false,
};

export interface DockSubtitle {
  speaker: "user" | "assistant";
  text: string;
  final: boolean;
}

export interface StatusPillItem {
  id: string;
  priority: number;
  tone: "active" | "ready" | "warning";
  label: string;
  detail?: string;
  targetDrawer?: boolean;
}

export interface ToastNotice {
  id: string;
  tone: "info" | "error";
  text: string;
  dismissible: boolean;
}

export interface ShellState {
  boardEnabled: boolean;
  hasPages: boolean;
  compactViewport: boolean;
  drawer: DrawerMode;
  drawerTab: DrawerTab;
  settingsOpen: boolean;
  debugOpen: boolean;
  pagePickerOpen: boolean;
  collectionMenuOpen: boolean;
  extensionOpen: boolean;
  previewOpen: boolean;
  userSubtitle: DockSubtitle | null;
  assistantSubtitle: DockSubtitle | null;
  activeSpeaker: DockSubtitle["speaker"] | null;
  pills: Record<string, StatusPillItem>;
  toast: ToastNotice | null;
}

export type ShellAction =
  | { type: "pages"; hasPages: boolean }
  | { type: "viewport"; width: number }
  | { type: "drawer"; mode: DrawerMode }
  | { type: "drawerTab"; tab: DrawerTab }
  | { type: "panel"; panel: FloatingPanel; open: boolean }
  | { type: "debug"; open: boolean }
  | { type: "preview"; open: boolean }
  | { type: "escape" }
  | { type: "subtitle"; subtitle: DockSubtitle; activate?: boolean }
  | { type: "clearSubtitles" }
  | { type: "botStarted" }
  | { type: "userStarted" }
  | { type: "pill"; id: string; item: StatusPillItem | null }
  | { type: "toast"; toast: ToastNotice | null }
  | { type: "dismissToast" };

export function createShellState(search = "", width = Infinity): ShellState {
  return {
    boardEnabled: new URLSearchParams(search).get("board") !== "off",
    hasPages: false,
    compactViewport: width < 768,
    drawer: "closed",
    drawerTab: "current",
    ...closedPanels,
    debugOpen: false,
    previewOpen: false,
    userSubtitle: null,
    assistantSubtitle: null,
    activeSpeaker: null,
    pills: {},
    toast: null,
  };
}

export function shellStage(state: ShellState): StageMode {
  if (!state.boardEnabled) return "voice-only";
  return state.hasPages ? "board" : "empty";
}

export function visibleStatusPill(state: ShellState): StatusPillItem | null {
  let visible: StatusPillItem | null = null;
  for (const item of Object.values(state.pills)) {
    if (!visible || item.priority > visible.priority) visible = item;
  }
  return visible;
}

export function nextShellState(state: ShellState, action: ShellAction): ShellState {
  switch (action.type) {
    case "pages":
      return state.boardEnabled && action.hasPages
        ? { ...state, hasPages: true }
        : { ...state, hasPages: false, pagePickerOpen: false, collectionMenuOpen: false };
    case "viewport": {
      const compactViewport = action.width < 768;
      const drawer = compactViewport && state.drawer === "pinned" ? "overlay" : state.drawer;
      return drawer === state.drawer
        ? { ...state, compactViewport }
        : { ...state, ...closedPanels, compactViewport, drawer };
    }
    case "drawer": {
      const drawer = state.compactViewport && action.mode === "pinned" ? "overlay" : action.mode;
      return drawer === "overlay" ? { ...state, ...closedPanels, drawer } : { ...state, drawer };
    }
    case "drawerTab":
      return { ...state, drawerTab: action.tab };
    case "panel": {
      const key = panelKeys[action.panel];
      if (!action.open) return { ...state, [key]: false };
      const drawer = state.drawer === "overlay" ? "closed" : state.drawer;
      return { ...state, ...closedPanels, [key]: true, drawer };
    }
    case "debug":
      return { ...state, debugOpen: action.open };
    case "preview":
      return { ...state, previewOpen: action.open };
    case "subtitle": {
      const { subtitle } = action;
      const track = subtitle.speaker === "user" ? "userSubtitle" : "assistantSubtitle";
      const activeSpeaker = action.activate === false ? state.activeSpeaker : subtitle.speaker;
      return { ...state, [track]: subtitle, activeSpeaker };
    }
    case "clearSubtitles":
      return { ...state, userSubtitle: null, assistantSubtitle: null, activeSpeaker: null };
    case "botStarted":
      return { ...state, activeSpeaker: "assistant" };
    case "userStarted":
      return { ...state, userSubtitle: null, activeSpeaker: "user" };
    case "pill": {
      if (action.item) return { ...state, pills: { ...state.pills, [action.id]: action.item } };
      const pills = { ...state.pills };
      delete pills[action.id];
      return { ...state, pills };
    }
    case "toast":
      return { ...state, toast: action.toast };
    case "dismissToast":
      return state.toast?.dismissible ? { ...state, toast: null } : state;
    case "escape":
      if (state.previewOpen) return { ...state, previewOpen: false };
      for (const key of Object.values(panelKeys)) {
        if (state[key]) return { ...state, [key]: false };
      }
      return state.drawer === "overlay" ? { ...state, drawer: "closed" } : state;
  }
}
