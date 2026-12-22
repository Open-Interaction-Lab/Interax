import assert from "node:assert/strict";
import test from "node:test";
import { intentStatusPill, intentView } from "../src/intent-view.ts";

test("ordinary delegation and clear intent do not become preparation cards", () => {
  assert.equal(intentView({ type: "a2a_task" }), null);
  assert.equal(intentView({ type: "voice_intent", intent: "明确请求", summary: "" }), null);
});

test("preparation distinguishes running, stopped, unconfirmed and handed off", () => {
  const event = { type: "voice_intent", intent: "比较方案", summary: "已找到差异",
    preparation: { owner: "intent", state: "working", error: "" } };
  assert.equal(intentView(event)?.status, "正在准备");
  event.preparation.state = "canceled";
  assert.equal(intentView(event)?.status, "准备已停止");
  event.preparation.error = "not confirmed";
  assert.equal(intentView(event)?.status, "停止尚未确认");
  event.preparation.owner = "main";
  assert.equal(intentView(event)?.status, "主对话已接手");
  assert.equal(intentView({ ...event, submission_uncertain: true })?.status, "委托尚未确认");
});

test("blank intent events clear the status pill", () => {
  assert.equal(intentView(null), null);
  assert.equal(intentView({ type: "voice_intent", summary: "  ", preparation: {} }), null);
  assert.equal(intentStatusPill(null), null);
});

test("intent projects its status and summary to a low-priority pill", () => {
  const event = { type: "voice_intent", preparation: { state: "working", request: "比较方案" } };
  assert.deepEqual(intentStatusPill(intentView(event)), {
    id: "intent", priority: 10, tone: "active", label: "正在准备", detail: "比较方案", targetDrawer: false,
  });
  const completed = { ...event, preparation: { ...event.preparation, state: "completed" } };
  assert.deepEqual(intentStatusPill(intentView(completed), { targetDrawer: true }), {
    id: "intent", priority: 10, tone: "ready", label: "资料已备好", detail: "比较方案", targetDrawer: true,
  });
});

test("pill tone follows the highest-priority preparation state", () => {
  const event = { type: "voice_intent",
    preparation: { state: "completed", owner: "intent", error: "unconfirmed" } };
  assert.equal(intentStatusPill(intentView(event))?.tone, "warning");
  event.preparation.owner = "main";
  assert.equal(intentStatusPill(intentView(event))?.tone, "ready");
  assert.equal(intentStatusPill(intentView({ ...event, submission_uncertain: true }))?.tone, "warning");
});

test("an adapter can format the title and clean the resolved summary", () => {
  const view = intentView({
    type: "voice_intent", preparation: { request: "internal: compare plans" },
  }, ({ summary, status }) => ({
    title: status,
    summary: summary.replace(/^internal: /, ""),
  }));
  assert.equal(view?.title, "正在准备");
  assert.equal(intentStatusPill(view)?.detail, "compare plans");
});
