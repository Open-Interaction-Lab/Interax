import assert from "node:assert/strict";
import { test } from "node:test";
import {
  type Attr,
  criticalPath,
  decisionLine,
  describe,
  isTraceMessage,
  MAX_EVENTS,
  MAX_TURNS,
  mergeEvents,
  shownTurn,
  stageBars,
  timeline,
  totalLabel,
  type TraceEvent,
  turnBlocks,
  turnCalls,
  turnDecisions,
  turnMemory,
} from "../src/latency-view.ts";

let nextId = 1;

function ev(
  turn: number | null,
  track: string,
  kind: string,
  start: number,
  end: number | null = null,
  attrs: Record<string, Attr> = {},
): TraceEvent {
  return { id: nextId++, turn, track, kind, start, end, attrs };
}

function llm(turn: number, start: number, end: number, attrs: Record<string, Attr>): TraceEvent {
  return ev(turn, "llm", "request", start, end, {
    purpose: "user",
    outcome: "completed",
    first_token_ms: null,
    prompt_tokens: 3100,
    cached_tokens: 2800,
    completion_tokens: 40,
    ...attrs,
  });
}

function rounded(events: TraceEvent[], turn: number): [string, number][] {
  return criticalPath(events, turn).segments.map((s) => [s.name, Math.round(s.ms)]);
}

/** A plain turn: the user stops at 10.8, the bot's first audio leaves at 12.45. */
function plainTurn(turn = 1): TraceEvent[] {
  return [
    ev(turn, "turn", "user_started", 10.0),
    ev(turn, "asr", "commit", 11.0, null, { vad_stop_secs: 0.2 }),
    ev(turn, "voxturn", "eot", 11.0, 11.02, { ok: true, p_eot: 0.9 }),
    ev(turn, "turn", "eot", 11.02, null, {
      scheme: "voxturn",
      fallback: false,
      verdict: "complete",
      probability: 0.9,
      decision: "end",
      hold_s: null,
      recheck_ms: null,
    }),
    ev(turn, "asr", "final", 11.05, null, { num_chars: 7 }),
    ev(turn, "turn", "user_stopped", 11.3),
    ev(turn, "memory", "recall", 11.3, 11.45, {
      outcome: "ok",
      route: "deep",
      num_facts: 2,
      num_notes: 1,
    }),
    llm(turn, 11.45, 12.5, { first_token_ms: 600 }),
    ev(turn, "tts", "sentence", 12.3, 13.0, {
      outcome: "completed",
      num_chars: 6,
      first_audio_ms: 60,
      audio_s: 1.8,
    }),
    ev(turn, "output", "bot_started", 12.45),
    ev(turn, "browser", "playback_started", 12.9, null, { wait_ms: 200 }),
    ev(turn, "output", "bot_stopped", 14.5),
  ];
}

test("a plain turn's critical path sums to its total", () => {
  const events = plainTurn();
  assert.deepEqual(rounded(events, 1), [
    ["VAD 等静音", 200],
    ["ASR 定稿", 50],
    ["判停等待（VoxTurn 1 次）", 250],
    ["记忆召回", 150],
    ["LLM 首字", 600],
    ["凑第一句", 250],
    ["TTS 首包", 60],
    ["发送", 90],
  ]);
  const path = criticalPath(events, 1);
  assert.equal(Math.round(path.totalMs ?? 0), 1650);
  assert.equal(path.browserMs, 200);
  assert.equal(path.speculation, null);
  assert.deepEqual(turnDecisions(events, 1), ["判停（voxturn）：说完了 p=0.90 → 结束"]);
});

test("a kept speculation counts only the first token after the turn ended", () => {
  const events = [
    ev(1, "turn", "user_started", 10.0),
    ev(1, "asr", "commit", 10.8, null, { vad_stop_secs: 0.2 }),
    ev(1, "voxturn", "eot", 10.8, 10.82, { ok: true, p_eot: 0.3 }),
    ev(1, "asr", "final", 10.85, null, { num_chars: 7 }),
    ev(1, "memory", "recall", 10.9, 11.0, {
      outcome: "ok",
      route: "shallow",
      num_facts: 0,
      num_notes: 0,
    }),
    llm(1, 11.0, 11.9, { purpose: "speculative", outcome: "released", first_token_ms: 1500 }),
    ...[11.3, 11.6, 11.9].map((t) =>
      ev(1, "voxturn", "recheck", t, t + 0.02, { ok: true, p_eot: 0.5 }),
    ),
    ev(1, "turn", "user_stopped", 12.2),
    ev(1, "tts", "sentence", 12.55, 13.0, {
      outcome: "completed",
      num_chars: 6,
      first_audio_ms: 50,
      audio_s: 1,
    }),
    ev(1, "output", "bot_started", 12.65),
  ];
  const path = criticalPath(events, 1);
  assert.deepEqual(rounded(events, 1), [
    ["VAD 等静音", 200],
    ["ASR 定稿", 50],
    ["判停等待（VoxTurn 4 次）", 1350],
    ["LLM 首字", 300],
    ["凑第一句", 50],
    ["TTS 首包", 50],
    ["发送", 50],
  ]);
  assert.equal(path.speculation, "投机提前 1.2 s，已沿用");
  assert.equal(Math.round(path.totalMs ?? 0), 2050);
});

test("a withdrawn speculation is named and the answering request is timed", () => {
  const events = [
    ev(1, "turn", "user_started", 10.0),
    ev(1, "asr", "commit", 10.8, null, { vad_stop_secs: 0.2 }),
    ev(1, "asr", "final", 10.85, null, { num_chars: 7 }),
    llm(1, 11.0, 11.4, { purpose: "speculative", outcome: "withdrawn", first_token_ms: 300 }),
    ev(1, "turn", "user_stopped", 11.4),
    llm(1, 11.4, 12.2, { first_token_ms: 500 }),
    ev(1, "tts", "sentence", 12.0, 12.5, {
      outcome: "completed",
      num_chars: 6,
      first_audio_ms: 50,
      audio_s: 1,
    }),
    ev(1, "output", "bot_started", 12.1),
  ];
  const path = criticalPath(events, 1);
  assert.equal(path.speculation, "投机提前 0.4 s，已撤掉");
  assert.deepEqual(rounded(events, 1).slice(3), [
    ["LLM 首字", 500],
    ["凑第一句", 100],
    ["TTS 首包", 50],
    ["发送", 50],
  ]);
});

/** The user turn of plainTurn up to its recall, which ends at 11.45; the reply is added. */
function userTurnUntilRecall(): TraceEvent[] {
  return plainTurn().filter((e) => e.start < 11.45 && e.track !== "llm");
}

function sentence(start: number, firstAudioMs: number): TraceEvent {
  return ev(1, "tts", "sentence", start, start + 1, {
    outcome: "completed",
    num_chars: 8,
    first_audio_ms: firstAudioMs,
    audio_s: 1.2,
  });
}

test("a search turn goes through the call, the filler and the rerun", () => {
  const events = [
    ...userTurnUntilRecall(),
    llm(1, 11.45, 11.9, { first_token_ms: 150 }),
    ev(1, "llm", "function_call", 11.9, 12.4, {
      function: "web_search",
      cancelled: false,
    }),
    ev(1, "search", "query", 11.9, 12.4, { outcome: "ok", num_results: 5 }),
    // The filler, spoken while the search runs.
    sentence(11.92, 300),
    ev(1, "output", "bot_started", 12.25),
    ev(1, "output", "bot_stopped", 13.5),
    llm(1, 13.55, 14.2, { purpose: "tool_rerun", first_token_ms: 200 }),
    sentence(13.9, 60),
    ev(1, "output", "bot_started", 14.0),
  ].sort((a, b) => a.start - b.start);
  assert.deepEqual(rounded(events, 1), [
    ["VAD 等静音", 200],
    ["ASR 定稿", 50],
    ["判停等待（VoxTurn 1 次）", 250],
    ["记忆召回", 150],
    ["决定调用工具", 450],
    ["搜索", 500],
    ["等填充句播完", 1150],
    ["LLM 首字", 200],
    ["凑第一句", 150],
    ["TTS 首包", 60],
    ["发送", 40],
  ]);
  const path = criticalPath(events, 1);
  assert.equal(Math.round(path.totalMs ?? 0), 3200);
  assert.equal(Math.round(path.firstSoundMs ?? 0), 1450);
  assert.equal(
    totalLabel(path, false),
    "说完到首次出声 1450 ms · 到答案出声 3200 ms（填充句和工具执行同时进行）",
  );
  const block = turnBlocks(events)[0];
  assert.ok(turnCalls(events, block).some((row) => row.component === "搜索" && row.ms === 500));
  assert.ok(timeline(events, 60).rows.find((row) => row.name === "搜索")?.items.length === 1);
});

test("an accepted delegation's filler is its answer, with no second request", () => {
  const events = [
    ...userTurnUntilRecall(),
    llm(1, 11.45, 12.9, { first_token_ms: 140 }),
    ev(1, "llm", "function_call", 12.9, 13.2, {
      function: "send_message",
      cancelled: false,
    }),
    ev(1, "delegation", "submit", 12.9, 13.2, { outcome: "accepted" }),
    sentence(12.92, 300),
    ev(1, "output", "bot_started", 13.25),
  ].sort((a, b) => a.start - b.start);
  assert.deepEqual(rounded(events, 1).slice(4), [
    ["决定调用工具", 1450],
    ["后台消息", 300],
    ["其余", 50],
  ]);
  const path = criticalPath(events, 1);
  assert.equal(path.totalMs, path.firstSoundMs);
  assert.equal(Math.round(path.totalMs ?? 0), 2450);
  assert.equal(
    totalLabel(path, false),
    "说完到首次出声 2450 ms · 到答案出声 2450 ms（填充句和工具执行同时进行）",
  );
});

test("a submission slower than the filler counts only until the filler starts", () => {
  const events = [
    ...userTurnUntilRecall(),
    llm(1, 11.45, 12.9, { first_token_ms: 140 }),
    ev(1, "llm", "function_call", 12.9, 13.6, { function: "send_message", cancelled: false }),
    sentence(12.92, 300),
    ev(1, "output", "bot_started", 13.25),
  ].sort((a, b) => a.start - b.start);
  const path = criticalPath(events, 1);
  const submit = path.segments.find((s) => s.name === "后台消息");
  assert.equal(Math.round(submit?.ms ?? 0), 350);
  assert.equal(submit?.note, "实际 700 ms");
  assert.equal(Math.round(path.segments.reduce((sum, s) => sum + s.ms, 0)), 2450);
});

test("a cancelled search has no answer", () => {
  const events = [
    ...userTurnUntilRecall(),
    llm(1, 11.45, 11.9, { first_token_ms: 150 }),
    ev(1, "llm", "function_call", 11.9, 12.5, { function: "web_search", cancelled: true }),
    sentence(11.92, 300),
    ev(1, "output", "bot_started", 12.25),
  ].sort((a, b) => a.start - b.start);
  assert.equal(
    totalLabel(criticalPath(events, 1), false),
    "说完到首次出声 1450 ms（工具调用被打断，没有答案）",
  );
});

test("a search turn whose answer is not out yet shows the filler only", () => {
  const events = [
    ...userTurnUntilRecall(),
    llm(1, 11.45, 11.9, { first_token_ms: 150 }),
    ev(1, "llm", "function_call", 11.9, 12.4, {
      function: "web_search",
      cancelled: false,
    }),
    sentence(11.92, 300),
    ev(1, "output", "bot_started", 12.25),
  ].sort((a, b) => a.start - b.start);
  const path = criticalPath(events, 1);
  assert.equal(path.totalMs, null);
  assert.equal(
    totalLabel(path, false),
    "说完到首次出声 1450 ms · 答案还没出声（填充句和工具执行同时进行）",
  );
});

test("a delegation recorded before fillers goes through its call to the rerun", () => {
  const events = [
    ...plainTurn().filter((e) => e.track !== "llm"),
    llm(1, 11.45, 11.9, { first_token_ms: 400 }),
    ev(1, "llm", "function_call", 11.9, 12.0, {
      function: "send_message",
      cancelled: false,
    }),
    ev(1, "delegation", "submit", 11.9, 12.0, { outcome: "accepted" }),
    llm(1, 12.0, 12.4, { purpose: "tool_rerun", first_token_ms: 200 }),
  ].sort((a, b) => a.start - b.start);
  const names = rounded(events, 1).map(([name, ms]) => `${name} ${ms}`);
  assert.deepEqual(names.slice(3, 7), [
    "记忆召回 150",
    "决定调用工具 450",
    "后台消息 100",
    "LLM 首字 200",
  ]);
  assert.equal(totalLabel(criticalPath(plainTurn(), 1), false), "说完到发出首包 1650 ms");
});

test("an announcement turn starts at its LLM request", () => {
  const events = [
    ev(2, "turn", "announcement", 20.0),
    llm(2, 20.0, 20.8, { purpose: "announcement", first_token_ms: 700 }),
    ev(2, "tts", "sentence", 20.9, 21.5, {
      outcome: "completed",
      num_chars: 6,
      first_audio_ms: 60,
      audio_s: 1,
    }),
    ev(2, "output", "bot_started", 21.0),
  ];
  assert.deepEqual(rounded(events, 2), [
    ["LLM 首字", 700],
    ["凑第一句", 200],
    ["TTS 首包", 60],
    ["发送", 40],
  ]);
  assert.equal(Math.round(criticalPath(events, 2).totalMs ?? 0), 1000);
});

test("a write finishing in the next turn is drawn into that turn's block", () => {
  const events = [
    ev(3, "turn", "user_started", 30.0),
    ev(3, "output", "bot_started", 31.0),
    ev(3, "output", "bot_stopped", 33.0),
    ev(3, "memory", "write", 33.2, 37.0, { outcome: "stored", num_stored: 2 }),
    ev(4, "turn", "user_started", 35.0),
    ev(4, "output", "bot_started", 36.0),
    ev(4, "output", "bot_stopped", 38.0),
  ];
  const view = timeline(events, 100);
  const [third, fourth] = view.blocks;
  assert.equal(third.width, 300);
  const memory = view.rows.find((row) => row.name === "记忆");
  const [write] = memory?.items ?? [];
  assert.equal(write.turn, 3);
  assert.ok(write.left > third.left + third.width && write.left < fourth.left);
  assert.ok(write.left + (write.width ?? 0) > fourth.left);
  // Bot speech is one bar from its start to its stop.
  const output = view.rows.find((row) => row.name === "播放");
  assert.deepEqual(
    output?.items.map((item) => [item.left, item.width]),
    [
      [100, 200],
      [600, 200],
    ],
  );
});

test("a two-minute delegation draws only its status changes", () => {
  const events = [
    ev(1, "delegation", "submit", 0, 0.1, { outcome: "accepted" }),
    ...[20, 40, 60, 80, 100, 120].map((t) =>
      ev(null, "delegation", "status", t, null, {
        outcome: "changed",
        num_done_items: 1,
        finished: t === 120,
        num_polls: 80,
        fetch_ms: 12.5,
        num_bytes: 420000,
      }),
    ),
    ev(null, "delegation", "progress", 61, null, { num_notes: 2 }),
    ev(null, "delegation", "announce", 65, null, { milestone: "first_page", num_milestones: 1 }),
  ];
  const row = timeline(events, 10).rows.find((r) => r.name === "委托");
  assert.equal(row?.items.length, 9);
  assert.equal(row?.items.filter((item) => item.title.includes("状态变化")).length, 6);
  assert.ok(row?.items.every((item) => item.width === null || item.title.includes("提交委托")));
});

test("token counts the service did not return read 未返回", () => {
  const events = plainTurn().map((e) =>
    e.track === "llm" ? { ...e, attrs: { ...e.attrs, cached_tokens: null } } : e,
  );
  const [block] = turnBlocks(events);
  const [call] = turnCalls(events, block).filter((row) => row.component === "LLM");
  assert.match(call.detail, /输入 3100 · 缓存命中 未返回 · 输出 40/);
  assert.match(describe(events.find((e) => e.track === "llm") as TraceEvent), /缓存命中 未返回/);
  assert.equal(Math.round(call.offsetMs), 1450);
});

test("barge-in decisions read as one line", () => {
  const event = ev(1, "turn", "barge_in", 1, null, {
    scheme: "voxturn",
    fallback: false,
    decision: "interrupt",
    rule: "voxturn",
    state: "interrupt",
    p_interrupt: 0.83,
    num_calls: 6,
    after_ms: 618.4,
  });
  assert.equal(
    decisionLine(event),
    "打断门（voxturn）：打断 · p=0.83 · 状态 interrupt · 6 次调用 · 开口后 618 ms",
  );
  const lexicon = ev(1, "turn", "barge_in", 1, null, {
    scheme: "lexicon",
    fallback: false,
    decision: "backchannel",
    rule: "backchannel",
    state: null,
    p_interrupt: null,
    num_calls: null,
    after_ms: null,
  });
  assert.equal(decisionLine(lexicon), "打断门（lexicon）：附和 · 附和词");
  const recheck = ev(1, "turn", "eot", 1, null, {
    scheme: "voxturn",
    fallback: true,
    verdict: "incomplete",
    probability: null,
    decision: "hold",
    hold_s: 0.7,
    recheck_ms: null,
  });
  assert.equal(decisionLine(recheck), "判停（voxturn，回退到 smartturn）：没说完 → 保持 0.7 s");
});

test("merging dedupes by id and keeps the latest turns", () => {
  const first = ev(1, "asr", "open", 1);
  const merged = mergeEvents(
    [first],
    [first, ev(null, "delegation", "progress", 0.5, null, { num_notes: 1 })],
  );
  assert.equal(merged.length, 2);
  assert.equal(merged[0].track, "delegation");
  const many = Array.from({ length: MAX_TURNS + 3 }, (_, i) =>
    ev(i + 1, "turn", "user_started", 100 + i),
  );
  const kept = mergeEvents(
    [],
    [ev(null, "delegation", "progress", 50, null, { num_notes: 1 }), ...many],
  );
  assert.equal(kept.length, MAX_TURNS);
  assert.equal(kept[0].turn, 4);
  assert.ok(isTraceMessage({ type: "turn-debug", kind: "trace", events: [] }));
  assert.ok(!isTraceMessage({ type: "turn-schemes" }));
});

test("merging keeps the latest MAX_EVENTS events", () => {
  const interims = Array.from({ length: MAX_EVENTS + 10 }, (_, i) =>
    ev(1, "asr", "interim", i / 100, null, { num_chars: 1 }),
  );
  const kept = mergeEvents([], interims);
  assert.equal(kept.length, MAX_EVENTS);
  assert.equal(kept[0].id, interims[10].id);
});

test("a pinned turn stays shown as new turns arrive, until following resumes", () => {
  const events = [...plainTurn(1), ...plainTurn(2).map((e) => ({ ...e, start: e.start + 10 }))];
  const blocks = turnBlocks(events);
  assert.equal(shownTurn(blocks, null), 2);
  assert.equal(shownTurn(blocks, 1), 1);
  const later = turnBlocks([
    ...events,
    ...plainTurn(3).map((e) => ({ ...e, start: e.start + 20 })),
  ]);
  assert.equal(shownTurn(later, 1), 1);
  // 跟随最新 clears the pin, and the latest turn is shown again.
  assert.equal(shownTurn(later, null), 3);
  // A pinned turn that has aged out falls back to the latest.
  assert.equal(shownTurn(later.slice(1), 1), 3);
  assert.equal(shownTurn([], null), null);
});

test("the browser's wait follows the unmeasured network on the detail bar", () => {
  const bars = stageBars(criticalPath(plainTurn(), 1));
  const last = bars.at(-1);
  assert.equal(last?.label, "网络（未测） → 浏览器起播 200 ms");
  assert.equal(bars[0].label, "VAD 等静音 200 ms");
  assert.ok(Math.abs((last?.left ?? 0) + (last?.width ?? 0) - 100) < 1e-9);
  assert.ok(Math.abs(bars.reduce((sum, bar) => sum + bar.width, 0) - 100) < 1e-9);
  const unplayed = stageBars({ ...criticalPath(plainTurn(), 1), browserMs: null });
  assert.ok(!unplayed.some((bar) => bar.label.includes("网络")));
});

test("each stage carries its explanation for the hover", () => {
  const path = criticalPath(plainTurn(), 1);
  for (const segment of path.segments) assert.ok(segment.help.length > 0, segment.name);
  const bars = stageBars(path);
  assert.ok(bars.every((bar) => bar.help.length > 0));
  assert.match(bars.find((bar) => bar.label.startsWith("判停等待"))?.help ?? "", /VoxTurn/);
});

/** A speculative turn: recall 10.86-11.0 feeds a request whose first token lands at 12.5. */
function speculativeTurn(): TraceEvent[] {
  return [
    ev(1, "turn", "user_started", 10.0),
    ev(1, "asr", "commit", 10.8, null, { vad_stop_secs: 0.2 }),
    ev(1, "asr", "final", 10.85, null, { num_chars: 7 }),
    ev(1, "memory", "recall", 10.86, 11.0, {
      outcome: "ok",
      route: "deep",
      num_facts: 5,
      num_notes: 3,
    }),
    llm(1, 11.0, 12.9, { purpose: "speculative", outcome: "released", first_token_ms: 1500 }),
    ev(1, "turn", "user_stopped", 11.2),
    ev(1, "tts", "sentence", 12.6, 13.0, { outcome: "completed", first_audio_ms: 50 }),
    ev(1, "output", "bot_started", 12.7),
  ];
}

test("a speculative first token shows the LLM's actual first-token time", () => {
  const events = speculativeTurn();
  const path = criticalPath(events, 1);
  const first = path.segments.find((s) => s.name === "LLM 首字");
  assert.equal(Math.round(first?.ms ?? 0), 1300);
  assert.equal(first?.note, "实际 1500 ms");
  assert.ok(stageBars(path).some((bar) => bar.label === "LLM 首字 1300 ms（实际 1500 ms）"));
  // The recall finished before the turn ended, but the request waited for it.
  assert.equal(path.recallId, null);
  assert.ok(!path.segments.some((s) => s.name === "记忆召回"));
  assert.deepEqual(turnMemory(events, 1, path), [
    "记忆召回 140 ms · 分流 deep · 事实 5 条 · 画像 3 条 · 和判停同时进行，请求等它做完才发出，回复因此晚 140 ms",
  ]);
});

test("a recall whose request answers before the turn ends did not delay the reply", () => {
  const events = speculativeTurn().map((e) =>
    e.kind === "request" ? { ...e, attrs: { ...e.attrs, first_token_ms: 100 } } : e,
  );
  assert.match(turnMemory(events, 1, criticalPath(events, 1))[0], /和判停同时进行，没有拖慢回复$/);
});

test("a recall still running when the turn ends counts its tail on the path", () => {
  const events = [
    ev(6, "turn", "user_started", 60.0),
    ev(6, "asr", "commit", 61.0, null, { vad_stop_secs: 0.1 }),
    ev(6, "asr", "final", 61.02, null, { num_chars: 4 }),
    ev(6, "memory", "recall", 61.03, 61.05, {
      outcome: "ok",
      route: "shallow",
      num_facts: 0,
      num_notes: 0,
    }),
    llm(6, 61.05, 61.2, { purpose: "speculative", outcome: "withdrawn" }),
    ev(6, "memory", "recall", 61.3, 61.6, { outcome: "timeout" }),
    ev(6, "turn", "user_stopped", 61.5),
    llm(6, 61.6, 63.0, { purpose: "speculative", outcome: "released", first_token_ms: 1200 }),
    ev(6, "tts", "sentence", 62.95, 63.4, { outcome: "completed", first_audio_ms: 50 }),
    ev(6, "output", "bot_started", 63.05),
  ];
  const path = criticalPath(events, 6);
  const recall = path.segments.find((s) => s.name === "记忆召回");
  assert.equal(Math.round(recall?.ms ?? 0), 100);
  const first = path.segments.find((s) => s.name === "LLM 首字");
  assert.equal(Math.round(first?.ms ?? 0), 1200);
  assert.equal(first?.note, undefined);
  assert.equal(path.speculation, "投机请求在判停后 100 ms 才发出，已沿用");
  assert.deepEqual(turnMemory(events, 6, path), [
    "记忆召回 20 ms · 分流 shallow · 事实 0 条 · 画像 0 条 · 所属投机已撤掉，结果未用",
    "记忆召回 300 ms · 超时，回复没带记忆 · 在关键路径上",
  ]);
});

test("a plain turn's first token shows no actual time and its recall is on the path", () => {
  const events = plainTurn();
  const path = criticalPath(events, 1);
  assert.equal(path.segments.find((s) => s.name === "LLM 首字")?.note, undefined);
  const recall = events.find((e) => e.kind === "recall");
  assert.equal(path.recallId, recall?.id);
  assert.deepEqual(turnMemory(events, 1, path), [
    "记忆召回 150 ms · 分流 deep · 事实 2 条 · 画像 1 条 · 在关键路径上",
  ]);
});

test("the turn's background write reads with its queueing, failure or progress", () => {
  const events = [
    ev(5, "turn", "user_started", 50.0),
    ev(5, "turn", "user_stopped", 52.0),
    ev(5, "output", "bot_started", 53.0),
    ev(5, "output", "bot_stopped", 55.0),
    ev(5, "memory", "write_queue", 55.1, 70.1),
    ev(5, "memory", "write", 70.1, 92.6, { outcome: "stored", num_stored: 1 }),
    ev(6, "memory", "write", 93.0, 94.0, { outcome: "failed" }),
    ev(7, "memory", "write_queue", 94.0, 94.0),
  ];
  const lines = (turn: number) => turnMemory(events, turn, criticalPath(events, turn));
  assert.deepEqual(lines(5), ["记忆写入 22.5 s（之前排队 15.0 s） · 存入 1 条 · 后台进行"]);
  assert.deepEqual(lines(6), ["记忆写入 1000 ms · 写入失败 · 后台进行"]);
  assert.deepEqual(lines(7), ["记忆写入进行中（之前排队 0 ms） · 后台进行"]);
});
