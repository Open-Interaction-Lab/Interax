import assert from "node:assert/strict";
import { test } from "node:test";
import { stateView } from "../src/task-view.ts";

test("task badges distinguish completion, failure and a saved conversation", () => {
  assert.equal(stateView("completed").tone, "ok");
  assert.equal(stateView("failed").tone, "fail");
  assert.equal(stateView("historical").label, "历史记录");
  assert.equal(stateView("input_required").label, "等待补充信息");
  assert.equal(stateView("auth_required").label, "等待授权");
  assert.deepEqual(stateView("unknown"), { label: "unknown", tone: "neutral", icon: "·" });
});
