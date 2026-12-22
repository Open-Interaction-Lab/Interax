import assert from "node:assert/strict";
import { test } from "node:test";
import { Attempts, type Line, rejoinLine } from "../src/rejoin.ts";

const WAITS = [500, 2_000, 5_000, 10_000];

/** A promise that never settles: the client's connect after a line closed before the bot was ready. */
const never = <T>() => new Promise<T>(() => {});

test("an attempt succeeds once the bot is ready", async () => {
  const attempts = new Attempts();
  assert.equal(await attempts.run(Promise.resolve("ready"), 1_000), "ready");
  // Nothing is under way any more: a later cut is not this attempt's.
  assert.equal(attempts.fail("websocket connection closed. Code: 1006"), false);
});

test("a line that closes before the bot is ready fails the attempt instead of leaving it waiting", async () => {
  const attempts = new Attempts();
  const attempt = attempts.run(never<string>(), 60_000);
  assert.equal(attempts.fail("websocket connection closed. Code: 1006"), true);
  await assert.rejects(attempt, /connection closed/);
});

test("an attempt whose bot never says it is ready fails when its time runs out", async () => {
  const attempts = new Attempts();
  await assert.rejects(attempts.run(never<string>(), 20), /not ready within/);
});

test("an attempt that ended is not revived by its connect settling later", async () => {
  const attempts = new Attempts();
  let late!: (value: string) => void;
  const first = attempts.run(new Promise<string>((resolve) => { late = resolve; }), 60_000);
  attempts.fail("websocket connection closed. Code: 1006");
  await assert.rejects(first);
  // The next attempt is under way when the first one's connect resolves after all.
  const second = attempts.run(never<string>(), 60_000);
  late("stale");
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(attempts.fail("websocket error"), true);
  await assert.rejects(second, /websocket error/);
});

/** A page and client for a rejoin: each attempt's outcome is scripted, the waits take no time. */
class FakeLine implements Line {
  transport = "disconnected";
  lineWanted = true;
  byHand = false;
  slept: number[] = [];
  reports: number[] = [];
  tries = 0;

  private readonly outcomes: (() => Promise<boolean>)[];

  constructor(outcomes: (() => Promise<boolean>)[]) {
    this.outcomes = outcomes;
  }

  wanted(): boolean { return this.lineWanted; }
  state(): string { return this.transport; }
  connecting(): boolean { return this.byHand; }
  report(attempt: number): void { this.reports.push(attempt); }
  async sleep(ms: number): Promise<void> { this.slept.push(ms); }
  connect(): Promise<boolean> {
    const outcome = this.outcomes[this.tries++];
    assert.ok(outcome, "no more attempts were expected");
    return outcome();
  }
}

/** What main.ts's connect does with one attempt: true once ready, false when it failed. */
function connectWith(attempts: Attempts, ready: () => Promise<string>, limitMs = 60_000) {
  return () => attempts.run(ready(), limitMs).then(() => true, () => false);
}

test("a rejoin whose attempt is closed before the bot is ready goes on to the next attempt", async () => {
  const attempts = new Attempts();
  const line = new FakeLine([
    () => {
      const tried = connectWith(attempts, () => never<string>())();
      // The socket opened and closed again before the bot said it was ready.
      attempts.fail("websocket connection closed. Code: 1006");
      return tried;
    },
    connectWith(attempts, () => Promise.resolve("ready")),
  ]);

  const result = await rejoinLine(line, WAITS, 0, 5_000);

  assert.deepEqual(result, { outcome: "joined", attempts: 2 });
  assert.deepEqual(line.reports, [1, 2]);
});

test("a rejoin whose attempt never hears the bot times out and tries again", async () => {
  const attempts = new Attempts();
  const line = new FakeLine([
    connectWith(attempts, () => never<string>(), 10),
    connectWith(attempts, () => Promise.resolve("ready")),
  ]);

  assert.deepEqual(await rejoinLine(line, WAITS, 0, 5_000), { outcome: "joined", attempts: 2 });
});

test("a line still hanging up after the limit costs the attempt and is not taken for joined", async () => {
  const line = new FakeLine([async () => true]);
  line.transport = "disconnecting";
  let hangingUp = 0;
  line.sleep = async (ms: number) => {
    line.slept.push(ms);
    // Still hanging up through the whole first wait; done before the second attempt.
    if (ms === 100 && ++hangingUp > 50) line.transport = "disconnected";
  };

  const result = await rejoinLine(line, WAITS, 0, 5_000);

  assert.deepEqual(result, { outcome: "joined", attempts: 2 });
  assert.equal(line.tries, 1);
});

test("every attempt failing ends the rejoin as failed, after the attempts left", async () => {
  const attempts = new Attempts();
  const line = new FakeLine([
    connectWith(attempts, () => Promise.reject(new Error("refused"))),
    connectWith(attempts, () => never<string>(), 10),
  ]);

  // A cut soon after the last rejoin goes on with the two attempts that rejoin had left.
  assert.deepEqual(await rejoinLine(line, WAITS, 2, 5_000), { outcome: "failed", attempts: 4 });
  assert.deepEqual(line.slept, [5_000, 10_000]);
});

test("a learner who hangs up during an attempt ends the rejoin without another attempt", async () => {
  const attempts = new Attempts();
  const line = new FakeLine([
    () => {
      const tried = connectWith(attempts, () => never<string>())();
      line.lineWanted = false;
      attempts.fail("the line went disconnected before the bot was ready");
      return tried;
    },
  ]);

  assert.deepEqual(await rejoinLine(line, WAITS, 0, 5_000), { outcome: "left", attempts: 1 });
});

test("a connection made by hand during the wait is left to itself", async () => {
  const line = new FakeLine([]);
  line.sleep = async () => { line.byHand = true; };

  assert.deepEqual(await rejoinLine(line, WAITS, 0, 5_000), { outcome: "taken", attempts: 1 });
});
