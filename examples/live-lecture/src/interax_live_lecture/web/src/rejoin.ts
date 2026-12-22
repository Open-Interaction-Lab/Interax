/** Joining the voice line: one attempt at a time, and joining again after the line was cut. */

/** The transport states in which the client holds no line and a connection may be made. */
export const IDLE_STATES: readonly string[] = ["disconnected", "initialized", "error"];

/**
 * The attempt to connect under way. The client's `connect` resolves only once the bot says it
 * is ready; a line closed before that leaves it pending for good. So an attempt also ends when
 * the line fails, or when the bot has not been ready for `limitMs`. An attempt that ended stays
 * ended: whatever its `connect` does later changes nothing.
 */
export class Attempts {
  private failCurrent: ((error: Error) => void) | null = null;

  /** Resolve with `ready`, or reject when the line fails first or `limitMs` passes. */
  run<T>(ready: Promise<T>, limitMs: number): Promise<T> {
    this.fail("another attempt began");
    return new Promise<T>((resolve, reject) => {
      let ended = false;
      const end = (settle: () => void): void => {
        if (ended) return;
        ended = true;
        clearTimeout(timer);
        if (this.failCurrent === fail) this.failCurrent = null;
        settle();
      };
      const fail = (error: Error): void => end(() => reject(error));
      const timer = setTimeout(
        () => fail(new Error(`the bot was not ready within ${limitMs / 1000} s`)),
        limitMs,
      );
      this.failCurrent = fail;
      ready.then(
        (value) => end(() => resolve(value)),
        (error: unknown) => fail(error instanceof Error ? error : new Error(String(error))),
      );
    });
  }

  /** The line failed: the attempt under way, if any, fails with `reason`. True if one did. */
  fail(reason: string): boolean {
    const fail = this.failCurrent;
    if (fail === null) return false;
    fail(new Error(reason));
    return true;
  }
}

/** What a rejoin needs of the page and its client. */
export interface Line {
  /** Whether the learner still means to be connected. */
  wanted(): boolean;
  /** The client's transport state. */
  state(): string;
  /** Whether a connection is being made by hand. */
  connecting(): boolean;
  /** One attempt to join the conversation; true once the bot is ready. */
  connect(): Promise<boolean>;
  /** The rejoin is about to make attempt `attempt` of `of`. */
  report(attempt: number, of: number): void;
  sleep(ms: number): Promise<void>;
}

/**
 * How a rejoin ended: the line is up again, the learner connected by hand meanwhile, the
 * learner left the conversation, or every attempt failed.
 */
export type RejoinOutcome = "joined" | "taken" | "left" | "failed";

/** Wait until the next retry, or wake as soon as the learner leaves the call. */
export function rejoinWait(ms: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted) return Promise.resolve();
  return new Promise((resolve) => {
    function finish(): void {
      clearTimeout(timer);
      signal.removeEventListener("abort", finish);
      resolve();
    }
    const timer = setTimeout(finish, ms);
    signal.addEventListener("abort", finish, { once: true });
  });
}

/**
 * Join again after a cut, waiting `waits[n]` before attempt n. `made` attempts were already
 * spent by a rejoin that ended moments ago. A line still being hung up `hangUpLimitMs` after
 * the wait costs that attempt: a connection opened then would be closed along with the old one.
 */
export async function rejoinLine(
  line: Line, waits: readonly number[], made: number, hangUpLimitMs: number,
): Promise<{ outcome: RejoinOutcome; attempts: number }> {
  let attempts = made;
  while (attempts < waits.length) {
    const wait = waits[attempts];
    attempts += 1;
    line.report(attempts, waits.length);
    await line.sleep(wait);
    for (let waited = 0;
      line.wanted() && line.state() === "disconnecting" && waited < hangUpLimitMs;
      waited += 100
    ) {
      await line.sleep(100);
    }
    if (!line.wanted()) return { outcome: "left", attempts };
    if (line.connecting() || line.state() === "ready") return { outcome: "taken", attempts };
    if (!IDLE_STATES.includes(line.state())) continue;
    if (await line.connect()) return { outcome: "joined", attempts };
    if (!line.wanted()) return { outcome: "left", attempts };
  }
  return { outcome: "failed", attempts };
}
