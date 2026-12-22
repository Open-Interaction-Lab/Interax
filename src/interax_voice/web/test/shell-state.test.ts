import assert from "node:assert/strict";
import test from "node:test";

import { createShellState, nextShellState, shellStage, visibleStatusPill } from "../src/shell/shell-state.ts";

test("opens on the empty stage and returns to it when pages clear", () => {
  const state = createShellState();
  assert.equal(shellStage(state), "empty");
  assert.equal(state.drawer, "closed");
  assert.equal(state.settingsOpen, false);

  const board = nextShellState(state, { type: "pages", hasPages: true });
  assert.equal(shellStage(board), "board");
  assert.equal(shellStage(nextShellState(board, { type: "pages", hasPages: false })), "empty");
});

test("keeps the conversation as the stage when the board is disabled", () => {
  const voiceOnly = createShellState("?board=off");
  assert.equal(shellStage(voiceOnly), "voice-only");
  const afterPage = nextShellState(voiceOnly, { type: "pages", hasPages: true });
  assert.equal(shellStage(afterPage), "voice-only");
  assert.equal(afterPage.hasPages, false);
  assert.equal(shellStage(createShellState("?board=other")), "empty");
});

test("opens the drawer on the selected tab, pins it, and falls back below 768px", () => {
  const initial = createShellState("", 768);
  const opened = nextShellState(initial, { type: "drawer", mode: "overlay" });
  assert.equal(opened.drawer, "overlay");
  assert.equal(opened.drawerTab, "current");

  const history = nextShellState(opened, { type: "drawerTab", tab: "history" });
  assert.equal(history.drawerTab, "history");
  const pinned = nextShellState(history, { type: "drawer", mode: "pinned" });
  assert.equal(pinned.drawer, "pinned");

  const narrow = nextShellState(pinned, { type: "viewport", width: 767 });
  assert.equal(narrow.drawer, "overlay");
  assert.equal(narrow.drawerTab, "history");
  assert.equal(nextShellState(narrow, { type: "drawer", mode: "pinned" }).drawer, "overlay");
  assert.equal(nextShellState(narrow, { type: "viewport", width: 768 }).drawer, "overlay");
  assert.equal(nextShellState(narrow, { type: "drawer", mode: "closed" }).drawer, "closed");
  assert.equal(nextShellState(narrow, { type: "drawerTab", tab: "current" }).drawerTab, "current");
});

test("opening one floating panel closes the other floating panels", () => {
  let state = nextShellState(createShellState(), { type: "pages", hasPages: true });
  state = nextShellState(state, { type: "drawer", mode: "overlay" });
  state = nextShellState(state, { type: "panel", panel: "settings", open: true });
  assert.equal(state.drawer, "closed");
  assert.equal(state.settingsOpen, true);

  state = nextShellState(state, { type: "panel", panel: "pagePicker", open: true });
  assert.equal(state.settingsOpen, false);
  assert.equal(state.pagePickerOpen, true);
  state = nextShellState(state, { type: "panel", panel: "collectionMenu", open: true });
  assert.equal(state.pagePickerOpen, false);
  assert.equal(state.collectionMenuOpen, true);
  state = nextShellState(state, { type: "panel", panel: "extension", open: true });
  assert.equal(state.collectionMenuOpen, false);
  assert.equal(state.extensionOpen, true);

  state = nextShellState(state, { type: "drawer", mode: "overlay" });
  assert.equal(state.extensionOpen, false);
  state = nextShellState(state, { type: "drawer", mode: "pinned" });
  state = nextShellState(state, { type: "panel", panel: "settings", open: true });
  assert.equal(state.drawer, "pinned");
});

test("Escape dismisses the preview first, then its parent, and leaves a pinned drawer in place", () => {
  let state = nextShellState(createShellState(), { type: "panel", panel: "extension", open: true });
  state = nextShellState(state, { type: "preview", open: true });
  state = nextShellState(state, { type: "escape" });
  assert.equal(state.previewOpen, false);
  assert.equal(state.extensionOpen, true);
  state = nextShellState(state, { type: "escape" });
  assert.equal(state.extensionOpen, false);

  for (const [panel, key] of [
    ["pagePicker", "pagePickerOpen"],
    ["collectionMenu", "collectionMenuOpen"],
    ["settings", "settingsOpen"],
  ] as const) {
    const opened = nextShellState(state, { type: "panel", panel, open: true });
    assert.equal(nextShellState(opened, { type: "escape" })[key], false);
  }
  const overlay = nextShellState(state, { type: "drawer", mode: "overlay" });
  assert.equal(nextShellState(overlay, { type: "escape" }).drawer, "closed");
  const pinned = nextShellState(state, { type: "drawer", mode: "pinned" });
  assert.equal(nextShellState(pinned, { type: "escape" }).drawer, "pinned");
});

test("keeps both subtitle tracks when a late user final arrives during playback", () => {
  const user = { speaker: "user", text: "画一张图", final: true } as const;
  const assistant = { speaker: "assistant", text: "这是第一张图", final: false } as const;
  let state = createShellState();
  assert.equal(state.activeSpeaker, null);
  state = nextShellState(state, { type: "subtitle", subtitle: assistant });
  state = nextShellState(state, { type: "subtitle", subtitle: user, activate: false });
  assert.deepEqual(state.userSubtitle, user);
  assert.deepEqual(state.assistantSubtitle, assistant);
  assert.equal(state.activeSpeaker, "assistant");

  state = nextShellState(state, { type: "userStarted" });
  assert.equal(state.activeSpeaker, "user");
  assert.deepEqual(state.assistantSubtitle, assistant);
  state = nextShellState(state, { type: "subtitle", subtitle: user });
  state = nextShellState(state, { type: "clearSubtitles" });
  assert.equal(state.userSubtitle, null);
  assert.equal(state.assistantSubtitle, null);
  assert.equal(state.activeSpeaker, null);
});

test("shows only the highest-priority status and reveals the next one on clear", () => {
  const pill = (id: string, priority: number) =>
    ({ id, priority, tone: "active", label: id }) as const;
  let state = createShellState();
  assert.equal(visibleStatusPill(state), null);
  const delegation = pill("delegation", 30);
  const intent = pill("intent", 10);
  const writing = pill("writing", 20);
  for (const item of [writing, delegation, intent]) {
    state = nextShellState(state, { type: "pill", id: item.id, item });
  }
  assert.equal(visibleStatusPill(state), delegation);
  state = nextShellState(state, { type: "pill", id: delegation.id, item: null });
  assert.equal(visibleStatusPill(state), writing);
  state = nextShellState(state, { type: "pill", id: writing.id, item: null });
  assert.equal(visibleStatusPill(state), intent);
  state = nextShellState(state, { type: "pill", id: intent.id, item: null });
  assert.equal(visibleStatusPill(state), null);
});

test("shows a toast and respects whether it can be dismissed", () => {
  const error = { id: "socket", tone: "error", text: "连接失败", dismissible: true } as const;
  const info = { id: "reconnect", tone: "info", text: "正在重试", dismissible: false } as const;
  let state = createShellState();
  assert.equal(state.toast, null);
  state = nextShellState(state, { type: "toast", toast: error });
  assert.equal(state.toast, error);
  state = nextShellState(state, { type: "dismissToast" });
  assert.equal(state.toast, null);
  state = nextShellState(state, { type: "toast", toast: info });
  assert.equal(nextShellState(state, { type: "dismissToast" }).toast, info);
  assert.equal(nextShellState(state, { type: "toast", toast: null }).toast, null);
});
