import assert from "node:assert/strict";
import { test } from "node:test";
import { stateView, TaskStates } from "../src/task-view.ts";

test("task badges distinguish completion, failure and a saved conversation", () => {
  assert.equal(stateView("completed").tone, "ok");
  assert.equal(stateView("failed").tone, "fail");
  assert.equal(stateView("historical").label, "历史记录");
  assert.equal(stateView("input_required").label, "等待补充信息");
  assert.equal(stateView("auth_required").label, "等待授权");
  assert.deepEqual(stateView("unknown"), { label: "unknown", tone: "neutral", icon: "·" });
});

test("an unconfirmed follow-up keeps its identity until a terminal snapshot arrives", () => {
  const states = new TaskStates();
  const pending = { status: "error", request_id: "wire", agent: "slides", task_id: "task" };
  states.update("slides", "task", "working");
  assert.equal(states.submission(pending), "unconfirmed");
  assert.equal(stateView("unconfirmed").label, "未确认");
  states.update("slides", "task", "TASK_STATE_FAILED");
  assert.equal(states.submission(pending), "failed");
  assert.equal(states.update("slides", "task", "working"), "failed");
  assert.equal(states.submission({ ...pending, agent: "other" }), "unconfirmed");
  states.clear();
  assert.equal(states.submission(pending), "unconfirmed");
});
