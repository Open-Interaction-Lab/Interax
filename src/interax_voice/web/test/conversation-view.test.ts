import assert from "node:assert/strict";
import { test } from "node:test";
import {
  connectLabel,
  conversationSocketUrl,
  historyTime,
  searchCardView,
  transcriptEntries,
} from "../src/conversation-view.ts";

const ID = "a".repeat(32);

test("the session URL keeps the proxy prefix and carries the conversation", () => {
  assert.equal(
    conversationSocketUrl("https://ide.example.com/proxy/8081/", ID),
    `wss://ide.example.com/proxy/8081/ws-client?conversation=${ID}`,
  );
  assert.equal(
    conversationSocketUrl("http://10.0.0.1:8081/?board=off", ID),
    `ws://10.0.0.1:8081/ws-client?conversation=${ID}`,
  );
});

test("turns become transcript lines and delegation cards", () => {
  assert.deepEqual(
    transcriptEntries([
      { role: "user", text: "帮我做两页幻灯片" },
      { role: "delegation", text: "做两页幻灯片" },
      { role: "assistant", text: "好的，已经开始做了。" },
      { role: "delegation", text: "改标题" },
    ]),
    [
      { kind: "user", text: "帮我做两页幻灯片" },
      { kind: "delegation", goal: "做两页幻灯片" },
      { kind: "bot", text: "好的，已经开始做了。" },
      { kind: "delegation", goal: "改标题" },
    ],
  );
  assert.deepEqual(transcriptEntries([]), []);
});

test("history times say today or the date, in local time", () => {
  const now = new Date(2026, 9, 30, 18, 0);
  assert.equal(historyTime(new Date(2026, 9, 30, 9, 5).toISOString(), now), "今天 09:05");
  assert.equal(historyTime(new Date(2026, 9, 28, 14, 3).toISOString(), now), "10-28 14:03");
  assert.equal(historyTime(new Date(2025, 9, 30, 14, 3).toISOString(), now), "10-30 14:03");
});

test("the main button ends, continues or connects", () => {
  assert.equal(connectLabel(true, true), "结束");
  assert.equal(connectLabel(true, false), "结束");
  assert.equal(connectLabel(false, true), "继续");
  assert.equal(connectLabel(false, false), "连接");
});

test("a search card spins, then shows how the search ended", () => {
  const card = { startedAt: 1000, stoppedAt: null, cancelled: false, outcome: null };
  assert.deepEqual(searchCardView(card), { label: "搜索中", tone: "running", icon: "◔" });
  // The server's outcome may come before the call's stop.
  assert.equal(searchCardView({ ...card, outcome: "ok" }).label, "搜索中");
  const stopped = { ...card, stoppedAt: 1540 };
  assert.deepEqual(searchCardView({ ...stopped, outcome: "ok" }), {
    label: "完成 0.5 s",
    tone: "ok",
    icon: "✓",
  });
  assert.equal(searchCardView(stopped).label, "完成 0.5 s");
  assert.equal(searchCardView({ ...stopped, outcome: "empty" }).label, "没找到");
  assert.equal(searchCardView({ ...stopped, outcome: "timeout" }).label, "失败");
  assert.equal(searchCardView({ ...stopped, outcome: "failed" }).tone, "fail");
  assert.equal(searchCardView({ ...stopped, cancelled: true }).label, "已取消");
});
