import assert from "node:assert/strict";
import test from "node:test";
import { JobSnapshots, jobStateView } from "../src/job-view.ts";

const job = {
  id: "j1", title: "太阳系", goal: "等待确认", status: "pending", notes: "",
  created_at: "2026-11-10T10:00:00.000000Z", updated_at: "2026-11-10T10:00:00.000001Z",
  remind_at: "2026-11-10T11:00:00Z",
};

test("history and live updates share one card identity and ignore old snapshots", () => {
  const state = new JobSnapshots();
  assert.equal(state.update(job)?.title, "太阳系");
  assert.equal(state.update({ ...job }), null);
  assert.equal(state.update({ ...job, updated_at: job.created_at }), null);
  assert.equal(state.update({ ...job, updated_at: "2026-11-10T10:00:00.000002Z", status: "active" })?.status, "active");
  assert.equal(state.entries.size, 1);
  const archived = { ...job, updated_at: "2026-11-10T10:01:00Z", status: "archived", remind_at: null };
  assert.equal(state.update(archived)?.remind_at, null);
  assert.equal(state.entries.get("j1")?.status, "archived");
  state.clear();
  assert.equal(state.entries.size, 0);
  assert.ok(state.update(job));
});

test("invalid events cannot create cards and local states have their own labels", () => {
  const state = new JobSnapshots();
  for (const value of [null, {}, { ...job, status: "completed" }, { ...job, title: {} },
    { ...job, updated_at: "bad" }, { ...job, remind_at: 1 }]) {
    assert.equal(state.update(value), null);
  }
  assert.equal(state.entries.size, 0);
  assert.equal(jobStateView("pending").label, "待决定");
  assert.equal(jobStateView("active").label, "持续跟进");
  assert.equal(jobStateView("archived").label, "已归档");
});

test("whole-second history snapshots can advance within the same millisecond", () => {
  const state = new JobSnapshots();
  assert.ok(state.update({ ...job, updated_at: "2026-11-10T10:00:00Z" }));
  assert.ok(state.update(job));
  assert.equal(state.update({ ...job, updated_at: "2026-11-10T10:00:00Z" }), null);
});
