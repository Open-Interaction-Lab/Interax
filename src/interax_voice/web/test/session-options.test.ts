import assert from "node:assert/strict";
import { test } from "node:test";
import {
  MEMORY_AUDIO,
  RECORD,
  type MemoryAudio,
  memoryAudioLabel,
  pickOption,
  recordLabel,
} from "../src/session-options.ts";

const pickMemoryAudio = (search: string, chosen: string | null, serverDefault: MemoryAudio) =>
  pickOption(search, "memory_audio", MEMORY_AUDIO, chosen, serverDefault);

test("memory audio: the URL wins over the page's choice, which wins over the server's default", () => {
  assert.equal(pickMemoryAudio("?memory_audio=both", "emotion", "off"), "both");
  assert.equal(pickMemoryAudio("?board=off", "emotion", "off"), "emotion");
  assert.equal(pickMemoryAudio("", null, "voiceprint"), "voiceprint");
});

test("memory audio: an unknown URL value is an error, an unknown stored one the default", () => {
  assert.deepEqual(pickMemoryAudio("?memory_audio=loud", "both", "off"), {
    error: "地址里的语音记忆 memory_audio=loud 不存在",
  });
  assert.equal(pickMemoryAudio("", "loud", "emotion"), "emotion");
});

test("record: the URL wins over the page's choice, which wins over the server's default", () => {
  assert.equal(pickOption("?record=off", "record", RECORD, "on", "on"), "off");
  assert.equal(pickOption("?record=on", "record", RECORD, "off", "off"), "on");
  assert.equal(pickOption("?memory_audio=both", "record", RECORD, "off", "on"), "off");
  assert.equal(pickOption("", "record", RECORD, null, "on"), "on");
  assert.equal(pickOption("", "record", RECORD, null, "off"), "off");
});

test("record: an unknown URL value is an error, an unknown stored one the default", () => {
  assert.deepEqual(pickOption("?record=maybe", "record", RECORD, "on", "on"), {
    error: "地址里的录制 record=maybe 不存在",
  });
  assert.equal(pickOption("", "record", RECORD, "yes", "off"), "off");
});

test("before the server's defaults load, only a URL or stored choice is sent", () => {
  assert.equal(pickOption("", "record", RECORD, null, null), null);
  assert.equal(pickOption("", "record", RECORD, "unknown", null), null);
  assert.equal(pickOption("", "record", RECORD, "off", null), "off");
  assert.equal(pickOption("?record=on", "record", RECORD, null, null), "on");
  assert.equal(pickOption("", "memory_audio", MEMORY_AUDIO, null, null), null);
});

test("the session's recording reads as part of the status line, failures included", () => {
  assert.equal(recordLabel({ requested: "on", effective: "on", error: "" }), "录制中");
  assert.equal(recordLabel({ requested: "off", effective: "off", error: "" }), "未录制");
  assert.equal(
    recordLabel({ requested: "on", effective: "off", error: "PermissionError: [Errno 13]" }),
    "录制失败，未录制",
  );
  assert.equal(recordLabel(undefined), null);
});

test("the session's memory audio reads as part of the status line, fallbacks included", () => {
  const report = { requested: "both", effective: "both", state: "on", error: "" } as const;
  assert.equal(memoryAudioLabel(report), "语音记忆 都开");
  assert.equal(
    memoryAudioLabel({ ...report, requested: "off", effective: "off", state: "off" }),
    "语音记忆 关",
  );
  assert.equal(
    memoryAudioLabel({ ...report, requested: "voiceprint", effective: "off", state: "loading" }),
    "语音记忆 声纹（加载中，暂用纯文字）",
  );
  assert.equal(
    memoryAudioLabel({
      ...report,
      effective: "off",
      state: "unavailable",
      error: "ModuleNotFoundError: No module named 'sherpa_onnx'",
    }),
    "语音记忆 都开 不可用，已用纯文字",
  );
  assert.equal(memoryAudioLabel(undefined), null);
});
