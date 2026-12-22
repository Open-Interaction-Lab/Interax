import assert from "node:assert/strict";
import { test } from "node:test";
import { translateUi } from "../src/language.ts";

for (const [source, expected] of [
  ["当前对话", "Conversation"],
  ["第 1 页，共 2 页，打开页面目录", "Page 1 of 2, open page list"],
  ["历史对话", "Conversation history"],
  ["聆听中", "Listening"],
  ["任务完成", "Task completed"],
  ["完成 1.2 s", "Completed 1.2 s"],
]) {
  test(`English interface translates ${source}`, () => {
    assert.equal(translateUi(source, "en"), expected);
    assert.equal(translateUi(source, "zh"), source);
  });
}

test("unrecognized content retains its own language", () => {
  assert.equal(translateUi("自定义页面标题", "en"), "自定义页面标题");
  assert.equal(translateUi("A user's sentence", "zh"), "A user's sentence");
});

test("English status localizes the reported schemes without translating user text", async () => {
  const { schemesLabel } = await import("../src/turn-schemes.ts");
  const label = schemesLabel({
    type: "turn-schemes",
    eot: { scheme: "model", requested: "model", fallback: false },
    barge_in: { scheme: "lexicon", requested: "voxturn", fallback: true },
  })!;
  assert.equal(translateUi(label, "en"), "End of turn Realtime model · Interruption VoxTurn unavailable, using Lexicon");
  assert.equal(translateUi("实时模型与词表", "en"), "实时模型与词表");
});
