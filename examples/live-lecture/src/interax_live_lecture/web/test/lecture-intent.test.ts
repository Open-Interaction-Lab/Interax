import assert from "node:assert/strict";
import { test } from "node:test";
import { createLectureIntentController } from "../src/lecture-intent.ts";
import type { ShellAction } from "../../../../../../src/interax_voice/web/src/shell/shell-state.ts";

test("lecture preparation publishes a learner-facing pill at priority 10", () => {
  let action: ShellAction | undefined;
  const intent = createLectureIntentController({ dispatch: (next) => { action = next; } });

  intent.receive({
    type: "voice_intent",
    intent: "浮力入门",
    summary: "开篇例题已经准备好",
    preparation: { owner: "intent", state: "working" },
  });

  assert.deepEqual(action, {
    type: "pill", id: "intent", item: {
      id: "intent", priority: 10, tone: "active", label: "正在准备",
      detail: "开篇例题已经准备好", targetDrawer: false,
    },
  });
});

const preparation = {
  agent: "interax", context_id: "c1", task_id: "t1", owner: "intent", state: "working",
};

test("lecture preparation removes internal context identifiers and instructions", () => {
  const intent = createLectureIntentController({ dispatch: () => {} });
  const memo = "双指针课正常播报中（当前第 2 页），双指针 Context（db41bf43...）在 yielded_contexts，禁止写入。" +
    "若有延伸需求，再另起独立 Context 准备两页补充内容。";
  const view = intent.receive({ type: "voice_intent", intent: memo, summary: memo, preparation });

  assert.equal(view?.title, "提前准备");
  assert.match(view?.summary ?? "", /双指针课正常播报中（当前第 2 页）/);
  assert.match(view?.summary ?? "", /在后台准备两页补充内容/);
  assert.doesNotMatch(view?.summary ?? "", /Context|db41bf43|yielded_contexts|禁止写入/);
});

test("lecture preparation supplies status-specific text when it has no learner-facing memo", () => {
  const intent = createLectureIntentController({ dispatch: () => {} });
  const event = { type: "voice_intent", preparation };
  assert.equal(intent.receive(event)?.summary, "正在后台准备补充内容，就绪后可随时上板讲解。");
  assert.deepEqual(intent.receive({ ...event, preparation: { ...preparation, state: "completed" } }), {
    title: "提前准备", status: "资料已备好", tone: "ready",
    summary: "后台补充内容已准备好，需要时可直接放到黑板上讲。",
  });
  assert.equal(intent.receive({
    ...event,
    summary: "Context db41bf43 在 yielded_contexts，禁止写入。",
    preparation: { ...preparation, owner: "main" },
  })?.summary, "已交由当前课堂主对话处理，后台继续观察后续需求。");
  assert.equal(intent.receive({ ...event, submission_uncertain: true })?.summary,
    "后台预备请求已发出，正在等待确认。");
});

test("lecture preparation retains a missing summary for the same preparation key", () => {
  const intent = createLectureIntentController({ dispatch: () => {} });
  const event = { type: "voice_intent", preparation };
  const request = "香农公式与信道利用率";
  intent.receive({ ...event, preparation: { ...preparation, request } });
  assert.equal(intent.receive(event)?.summary, request);

  const changedTask = { ...event, preparation: { ...preparation, task_id: "t2" } };
  assert.equal(intent.receive(changedTask)?.summary, "正在后台准备补充内容，就绪后可随时上板讲解。");
  intent.receive({ ...event, summary: request });
  assert.equal(intent.receive({
    ...event, preparation: { ...preparation, state: "completed" },
  })?.summary, "后台补充内容已准备好，需要时可直接放到黑板上讲。");
});

test("empty intent events clear both the pill and the retained summary", () => {
  let action: ShellAction | undefined;
  const intent = createLectureIntentController({ dispatch: (next) => { action = next; } });
  const event = { type: "voice_intent", preparation };
  intent.receive({ ...event, summary: "已有一页练习" });

  assert.equal(intent.receive({ type: "voice_intent", intent: "没有预备", summary: "", preparation: null }), null);
  assert.deepEqual(action, { type: "pill", id: "intent", item: null });
  assert.equal(intent.receive(event)?.summary, "正在后台准备补充内容，就绪后可随时上板讲解。");
  intent.receive({ ...event, summary: "更新的练习" });
  intent.clear();
  assert.deepEqual(action, { type: "pill", id: "intent", item: null });
  assert.equal(intent.receive(event)?.summary, "正在后台准备补充内容，就绪后可随时上板讲解。");
});

test("lecture preparation ignores malformed records and keeps status flags boolean", () => {
  const intent = createLectureIntentController({ dispatch: () => {} });
  assert.equal(intent.receive({ type: "voice_intent", preparation: [] }), null);
  assert.equal(intent.receive({ type: "unrelated" }), null);
  const event = { type: "voice_intent", submission_uncertain: "false" };
  assert.equal(intent.receive({ ...event, preparation: { ...preparation, error: "false" } })?.status,
    "正在准备");
  assert.equal(intent.receive({ ...event, preparation: { ...preparation, error: true } })?.status,
    "停止尚未确认");
});

test("English progress retains the original wording and punctuation", () => {
  const intent = createLectureIntentController({ dispatch: () => {} }, () => "en");
  const summary = "Task completed for the solar system";
  const view = intent.receive({ type: "voice_intent", summary, preparation });
  assert.equal(view?.summary, summary);
  assert.equal(view?.status, "Preparing");
  intent.clear();
  assert.doesNotMatch(intent.receive({ type: "voice_intent", preparation })!.summary, /[一-鿿]/);
});
