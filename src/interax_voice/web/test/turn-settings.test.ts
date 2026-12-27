import assert from "node:assert/strict";
import { test } from "node:test";
import { pickSettings, settingsLine } from "../src/turn-settings.ts";

test("URL values win over stored ones; unset settings are not sent", () => {
  assert.deepEqual(
    pickSettings("?vad_stop_secs=0.1", { vad_stop_secs: "0.3", voxturn_eot_threshold: "0.7" }),
    { overrides: { vad_stop_secs: 0.1, voxturn_eot_threshold: 0.7 } },
  );
  assert.deepEqual(pickSettings("", {}), { overrides: {} });
});

test("an out-of-range URL value is an error, a bad stored one is dropped", () => {
  assert.ok("error" in pickSettings("?vad_stop_secs=0", {}));
  assert.ok("error" in pickSettings("?voxturn_eot_threshold=abc", {}));
  assert.ok("error" in pickSettings("?voxturn_barge_consecutive=1.5", {}));
  assert.deepEqual(pickSettings("", { voxturn_barge_consecutive: "0" }), { overrides: {} });
  assert.deepEqual(pickSettings("", { voxturn_barge_consecutive: "1.5" }), { overrides: {} });
});

test("the session's settings read as one line", () => {
  assert.equal(
    settingsLine({ vad_stop_secs: 0.2, voxturn_eot_threshold: 0.6, voxturn_barge_consecutive: 2 }),
    "VAD 静音时长 0.2 s · 判停阈值 0.6 · 打断连续次数 2",
  );
});
