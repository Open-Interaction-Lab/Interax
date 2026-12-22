import assert from "node:assert/strict";
import { test } from "node:test";
import {
  type MemoryHits,
  type MemoryList,
  memoryView,
  parseMemoryHits,
} from "../src/memory-view.ts";

const HITS: MemoryHits = {
  type: "memory_hits",
  route: "deep",
  left: [{ id: "m1", text: "用户想去云南旅游", date: "2026-10-01", score: 0.912 }],
  right: [{ content: "喜欢安静的地方", slot: "喜好与厌恶" }],
};

const LIST: MemoryList = {
  status: "ready",
  space: "default",
  left: [
    { id: "m1", text: "用户想去云南旅游", date: "2026-10-01", slot: "goals", hit: false },
    { id: "m2", text: "用户住在北京", date: "", slot: "daily_life", hit: true },
    { id: "m3", text: "用户在学吉他", date: "2026-10-28", slot: "hobby", hit: false },
  ],
  right: [{ id: "t1", content: "压力大时想被安抚", slot: "应对方式", hit: false }],
};

test("parses only memory_hits server messages", () => {
  assert.deepEqual(parseMemoryHits(HITS), HITS);
  assert.equal(parseMemoryHits({ type: "interax_session", sessionId: "s1" }), null);
  assert.equal(parseMemoryHits(null), null);
});

test("shows this turn's hits and highlights them in the list", () => {
  const view = memoryView(LIST, HITS);
  assert.deepEqual(view.hits, [
    { key: "fact:m1", text: "用户想去云南旅游", detail: "2026-10-01 · 相关度 0.91", highlighted: true },
    { key: "note:0", text: "喜欢安静的地方", detail: "喜好与厌恶", highlighted: true },
  ]);
  assert.deepEqual(
    view.facts.map((row) => [row.key, row.detail, row.highlighted]),
    [
      ["m1", "2026-10-01 · 目标", true],
      ["m2", "日常", true],
      ["m3", "2026-10-28 · hobby", false],
    ],
  );
  assert.deepEqual(view.notes, [
    { key: "t1", text: "压力大时想被安抚", detail: "应对方式", highlighted: false },
  ]);
  assert.equal(view.notice, null);
  assert.equal(view.editable, true);
  assert.equal(view.summary, "3 条事实 · 1 条画像，本轮用到 2 条");
});

test("disabled memory says so and offers no edits", () => {
  const view = memoryView({ status: "disabled" }, null);
  assert.equal(view.notice, "记忆未启用");
  assert.equal(view.summary, "记忆未启用");
  assert.equal(view.editable, false);
  assert.deepEqual([view.hits, view.facts, view.notes], [[], [], []]);
});

test("empty, loading and clearing spaces get a notice", () => {
  assert.equal(memoryView({ status: "ready", left: [], right: [] }, null).notice, "还没有记忆");
  assert.equal(memoryView(null, null).notice, "记忆正在加载");
  const clearing = memoryView({ status: "clearing", left: [], right: [] }, HITS);
  assert.equal(clearing.notice, "正在清空记忆");
  assert.equal(clearing.editable, false);
  assert.equal(clearing.hits.length, 2);
});

test("with the audio layer, facts show their speaker and emotion", () => {
  const hits: MemoryHits = {
    type: "memory_hits",
    route: "deep",
    left: [
      { id: "m1", text: "用户喜欢美式咖啡", date: "", score: 0.8, speaker: "speaker_2", emotion: "开心" },
      { id: "m2", text: "用户住在北京", date: "", score: 0.7, speaker: null, emotion: "" },
    ],
    right: [],
    speaker: "speaker_2",
  };
  const list: MemoryList = {
    status: "ready",
    left: [
      { id: "m1", text: "用户喜欢美式咖啡", date: "", slot: "daily_life", hit: true,
        speaker: "speaker_2", emotion: "开心" },
      { id: "m3", text: "用户今天很累", date: "", slot: "health", hit: false,
        speaker: "speaker_1", emotion: "悲伤" },
    ],
    right: [],
  };
  const view = memoryView(list, hits);
  assert.deepEqual(
    view.hits.map((row) => row.detail),
    ["相关度 0.80 · 说话人 2 · 开心", "相关度 0.70"],
  );
  assert.deepEqual(
    view.facts.map((row) => row.detail),
    ["日常 · 说话人 2 · 开心", "健康 · 说话人 1 · 悲伤"],
  );
  assert.equal(view.summary, "2 条事实 · 0 条画像，本轮用到 2 条（说话人 2）");
  const stranger = memoryView(list, { ...hits, speaker: null });
  assert.equal(stranger.summary, "2 条事实 · 0 条画像，本轮用到 2 条（未认出说话人）");
});
