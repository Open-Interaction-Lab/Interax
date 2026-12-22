import assert from "node:assert/strict";
import { test } from "node:test";
import { pickSchemes, schemesLabel } from "../src/turn-schemes.ts";

test("without URL parameters no scheme is sent, so the server's defaults apply", () => {
  assert.deepEqual(pickSchemes(""), {});
  assert.deepEqual(pickSchemes("?board=off&memory_audio=both"), {});
});

test("URL parameters override the server's defaults, each layer on its own", () => {
  assert.deepEqual(pickSchemes("?eot=smartturn&barge_in=lexicon"), {
    eot: "smartturn",
    barge_in: "lexicon",
  });
  assert.deepEqual(pickSchemes("?barge_in=lexicon"), { barge_in: "lexicon" });
  assert.deepEqual(pickSchemes("?eot=voxturn"), { eot: "voxturn" });
});

test("an unknown URL scheme is an error", () => {
  assert.deepEqual(pickSchemes("?eot=foo"), { error: "地址里的判停方案 eot=foo 不存在" });
  assert.ok("error" in pickSchemes("?barge_in=words"));
});

test("the server report becomes a status line, fallbacks included", () => {
  assert.equal(
    schemesLabel({
      type: "turn-schemes",
      eot: { scheme: "voxturn", requested: "voxturn", fallback: false },
      barge_in: { scheme: "voxturn", requested: "voxturn", fallback: false },
    }),
    "判停 VoxTurn · 打断 VoxTurn",
  );
  assert.equal(
    schemesLabel({
      type: "turn-schemes",
      eot: { scheme: "smartturn", requested: "voxturn", fallback: true },
      barge_in: { scheme: "lexicon", requested: "voxturn", fallback: true },
    }),
    "判停 VoxTurn 不可用，已用 SmartTurn · 打断 VoxTurn 不可用，已用 词表",
  );
  assert.equal(schemesLabel({ type: "interax_session", sessionId: "s1" }), null);
  assert.equal(
    schemesLabel({
      type: "turn-schemes",
      eot: { scheme: "model", requested: "model", fallback: false },
      barge_in: { scheme: "model", requested: "model", fallback: false },
    }),
    "判停 实时模型 · 打断 实时模型",
  );
});
