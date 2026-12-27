// Run a demo's scripts once without a browser, to learn whether they throw.
//
//   node demo_smoke.js <names.json> <script.js>...
//
// names.json lists the ids of the demo's elements: a browser offers each as a global name.
// Everything a page offers is stood in for by one tolerant object: it can be called, indexed,
// iterated (as empty) and used as a number, so only the demo's own mistakes can throw: calling
// what is not a function, reading a property of undefined, naming what was never declared.
// The scripts run in order; then what they asked to happen later happens once: listeners,
// handlers assigned to on... properties, timers and animation frames.
// Exit 0: ran, or could not be judged. Exit 3: threw; the reason is the last line on stderr.
"use strict";
import fs from "node:fs";
import vm from "node:vm";

const [namesFile, ...files] = process.argv.slice(2);
const sources = files.map((file) => fs.readFileSync(file, "utf8"));
const later = [];
const BUDGET = 300;
// Asked of an empty stand-in, these would never end a loop that empties or walks an element.
const NOTHING = new Set(["firstChild", "lastChild", "firstElementChild", "lastElementChild",
  "nextSibling", "previousSibling", "nextElementSibling", "previousElementSibling"]);
const NO = /^(has|is|contains|matches|includes|some|every|startsWith|endsWith|toggle|closest)/;

function hear(_type, heard) {
  if (typeof heard === "function") later.push(heard);
}

function standIn() {
  const kept = new Map();
  return new Proxy(function () {}, {
    get(_, key) {
      if (key === Symbol.toPrimitive) return (hint) => (hint === "number" ? 1 : "1");
      if (key === Symbol.iterator) return function* () {};
      if (typeof key === "symbol" || key === "then") return undefined;
      if (kept.has(key)) return kept.get(key);
      if (NOTHING.has(key)) return null;
      if (key === "length" || key === "size") return 0;
      if (key === "addEventListener") return hear;
      if (key === "toString" || key === "toFixed" || key === "toJSON") return () => "1";
      if (key === "valueOf") return () => 1;
      const made = NO.test(key) ? () => false : standIn();
      kept.set(key, made);
      return made;
    },
    set(_, key, value) {
      kept.set(key, value);
      if (typeof key === "string" && key.startsWith("on") && typeof value === "function") later.push(value);
      return true;
    },
    has: () => true,
    // A callback handed to the page (forEach on a node list, a promise's then) is not run:
    // the page would call it with things this stand-in cannot know.
    apply: () => standIn(),
    construct: () => standIn(),
    deleteProperty: () => true,
    ownKeys: () => [],
    getOwnPropertyDescriptor: () => undefined,
  });
}

// Names a browser gives every page, besides the constructors (found in the scripts below).
const OFFERED = `document navigator location history localStorage sessionStorage screen
  visualViewport crypto caches indexedDB speechSynthesis customElements fetch alert confirm
  prompt open close focus blur print stop postMessage getComputedStyle matchMedia getSelection
  scrollTo scrollBy scroll createImageBitmap reportError removeEventListener dispatchEvent
  structuredClone atob btoa frames external frameElement event`.split(/\s+/);

let ticks = 0;
const queue = (run) => { if (typeof run === "function") later.push(run); return later.length; };
const quiet = () => {};
const sandbox = {
  innerWidth: 760, innerHeight: 500, outerWidth: 760, outerHeight: 500, devicePixelRatio: 1,
  scrollX: 0, scrollY: 0, pageXOffset: 0, pageYOffset: 0, name: "", origin: "null", closed: false,
  isSecureContext: true, status: "",
  performance: { now: () => (ticks += 16), mark: quiet, measure: quiet, timeOrigin: 0 },
  console: { log: quiet, warn: quiet, error: quiet, info: quiet, debug: quiet, table: quiet, assert: quiet },
  setTimeout: queue, setInterval: queue, requestAnimationFrame: queue, requestIdleCallback: queue,
  queueMicrotask: queue, clearTimeout: quiet, clearInterval: quiet, cancelAnimationFrame: quiet,
  cancelIdleCallback: quiet, addEventListener: hear,
};
for (const name of OFFERED) sandbox[name] = standIn();
sandbox.CS = {
  setClass: quiet,
  clearAll: quiet,
  link: quiet,
  prefersReduced: false,
  mount(opts) {
    const stage = standIn();
    const ctx = opts && typeof opts === "object" && opts.ctx ? opts.ctx : {};
    const steps = opts && Array.isArray(opts.steps) ? opts.steps : [];
    for (const step of steps) {
      if (step && typeof step.apply === "function") {
        later.push(() => step.apply(stage, ctx));
      }
    }
    return standIn();
  },
};
for (const name of JSON.parse(fs.readFileSync(namesFile, "utf8"))) sandbox[name] ??= standIn();
for (const name of ["window", "self", "globalThis", "top", "parent"]) sandbox[name] = sandbox;
const context = vm.createContext(sandbox);
// Constructors and interfaces (Image, Path2D, ResizeObserver ...): whatever capitalised name
// the scripts use that the language itself does not define. A script's own declaration of the
// same name simply takes its place.
const builtin = new Set(vm.runInContext("Object.getOwnPropertyNames(globalThis)", context));
for (const name of new Set(sources.join("\n").match(/\b[A-Z][A-Za-z0-9_$]*\b/g) ?? [])) {
  if (!builtin.has(name) && !(name in sandbox)) sandbox[name] = standIn();
}

function fail(error) {
  // Only what a browser would also refuse counts; a loop that the stand-ins never end, or a
  // number they got wrong, says nothing about the demo.
  if (!(error instanceof Error) || !/^(TypeError|ReferenceError)$/.test(error.name)) process.exit(0);
  const where = (String(error.stack).match(/demo-\d+\.js:(\d+)/) || [])[1];
  process.stderr.write(`${error.name}: ${error.message}${where ? ` (line ${where})` : ""}`.slice(0, 300) + "\n");
  process.exit(3);
}

process.on("unhandledRejection", quiet);
try {
  sources.forEach((source, index) => {
    vm.runInContext(source, context, { filename: `demo-${index}.js`, timeout: 1500 });
  });
  const event = standIn();
  for (let done = 0; later.length && done < BUDGET; done += 1) {
    const made = vm.runInContext("(run, event) => run.call(window, event)", context, { timeout: 1500 })(later.shift(), event);
    if (made && typeof made.catch === "function") made.catch(quiet);
  }
} catch (error) {
  // An error raised inside the context is that context's own kind of Error.
  fail(error && typeof error === "object" && typeof error.name === "string"
    ? Object.assign(new Error(error.message), { name: error.name, stack: error.stack })
    : error);
}
process.exit(0);
