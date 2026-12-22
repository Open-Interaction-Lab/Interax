import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { test } from "node:test";

const frameworkView = new URL(
  "../../../../../../src/interax_voice/web/src/renderable-html-view.ts", import.meta.url,
);
// The framework uses bundler resolution for its extensionless import.
const hooks = registerHooks({
  resolve(specifier, context, nextResolve) {
    return nextResolve(
      context.parentURL === frameworkView.href && specifier === "./renderable-html"
        ? "./renderable-html.ts" : specifier,
      context,
    );
  },
});
const board = await import("../src/lecture-board.ts").finally(() => hooks.deregister());

test("the first quiz choice is reported as option zero", () => {
  assert.equal(board.tappedOption({
    type: "interax-component-event", topic: "lecture:choice", payload: { option: 0 },
  }), 0);
});

test("choice messages reject other topics and non-integer or negative options", () => {
  const report = (option: unknown, topic = "lecture:choice") => ({
    type: "interax-component-event", topic, payload: { option },
  });
  assert.equal(board.tappedOption(report(2)), 2);
  for (const option of ["1", -1, 1.5, NaN, Infinity, null]) {
    assert.equal(board.tappedOption(report(option)), null);
  }
  assert.equal(board.tappedOption(report(1, "lecture:cue")), null);
  assert.equal(board.tappedOption({ type: "lecture:choice", payload: { option: 1 } }), null);
  assert.equal(board.tappedOption(null), null);
});

test("a lecture cue reveals its step or the whole page", () => {
  assert.deepEqual(board.cueMessage(0), {
    type: "interax-component-event", topic: "lecture:cue", payload: { mode: "step", step: 0 },
  });
  assert.deepEqual(board.cueMessage(null), {
    type: "interax-component-event", topic: "lecture:cue", payload: { mode: "all" },
  });
});

test("the page in view compares collection, page and title", () => {
  const page = { htmlId: "deck", pageId: "p1", title: "练习" };
  assert.equal(board.samePage(page, { ...page }), true);
  assert.equal(board.samePage(page, { ...page, htmlId: "another" }), false);
  assert.equal(board.samePage(page, { ...page, pageId: "p2" }), false);
  assert.equal(board.samePage(page, { ...page, title: "新练习" }), false);
  assert.equal(board.samePage(null, page), false);
  assert.equal(board.samePage(null, null), true);
});

test("playback toggles only while the lecture is active", () => {
  for (const state of ["playing", "waiting", "listening", "answering"]) {
    assert.equal(board.playbackToggle(state), "pause");
  }
  assert.equal(board.playbackToggle("paused"), "resume");
  for (const state of ["", "idle", "ended"]) {
    assert.equal(board.playbackToggle(state), null);
  }
});

test("browsing during a lecture stays detached through pause and interruptions", () => {
  const following = new board.Following();
  following.turned("playing", false);
  for (const state of ["paused", "listening", "answering", "playing", "waiting"]) {
    following.state(state);
    assert.equal(following.cued(false), false);
  }
  assert.equal(following.away, true);
});

test("returning to the narrated page, asking for a cue or using the return control restores following", () => {
  const following = new board.Following();
  following.turned("playing", false);
  following.turned("playing", true);
  assert.equal(following.cued(false), true);
  following.turned("playing", false);
  assert.equal(following.cued(true), true);
  following.turned("playing", false);
  following.rejoin();
  assert.equal(following.cued(false), true);
});

test("ending narration resets following and browsing outside a lecture leaves no return action", () => {
  const following = new board.Following();
  following.turned("playing", false);
  following.state("ended");
  assert.equal(following.away, false);
  following.turned("ended", false);
  assert.equal(following.away, false);
});

test("the board badge labels narration state", () => {
  assert.deepEqual(
    ["playing", "paused", "waiting", "listening", "answering", "ended", "", "constructor"]
      .map(board.lectureStateLabel),
    ["讲解中", "已暂停", "等你回答", "在听你说", "回答中", "讲完了", "", ""],
  );
});

test("active page writing publishes progress at priority 20", () => {
  assert.deepEqual(board.writingStatusPill(true, 2), {
    id: "writing", priority: 20, tone: "active",
    label: "正在写下一页", detail: "已写好 2 页，后面的还在写",
  });
  assert.equal(board.writingStatusPill(false, 2), null);
});

test("English writing progress and preview controls", async () => {
  const { lectureLanguage } = await import("../src/language.ts");
  const pill = board.writingStatusPill(true, 2)!;
  assert.equal(lectureLanguage.translate(pill.label), "Writing the next page");
  assert.equal(lectureLanguage.translate(pill.detail!), "2 pages ready. More are being prepared");
  assert.equal(lectureLanguage.translate("预加载课程"), "Course previews");
});

test("English reconnect notices retain attempt counts and leave authored text alone", async () => {
  const { lectureLanguage } = await import("../src/language.ts");
  assert.equal(lectureLanguage.translate("连接中断，正在自动重连（第 2 / 5 次）…"),
    "Connection lost. Reconnecting (attempt 2 of 5)…");
  assert.equal(lectureLanguage.translate("自动重连 5 次均未成功。请检查网络后点击“开始通话”。"),
    "Reconnection failed after 5 attempts. Check your network and click “Start call”.");
  assert.equal(lectureLanguage.translate("自动重连的原理"), "自动重连的原理");
});
