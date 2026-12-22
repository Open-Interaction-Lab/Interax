// Lecture preview: follow the narration a live-lecture Session carries in its slides.
// The player owns no page state. It asks the host to show a Page, cues the step being narrated
// through the Page's component-event channel, and hands each sentence to a voice.

const SCRIPT = /<script type="application\/json" id="lecture-script">([\s\S]*?)<\/script>/;
export const CUE_TOPIC = "lecture:cue";
export const CHOICE_TOPIC = "lecture:choice";

/** The spoken steps of every finished slide, in Page order. */
export function lectureOutline(snapshot) {
  const pages = (snapshot?.renderboard?.pages ?? [])
    .filter((page) => page.status === "active")
    .sort((first, second) => first.index - second.index || first.pageid - second.pageid);
  const outline = [];
  for (const page of pages) {
    const slide = (snapshot.items ?? []).find((item) => item.pageid === page.pageid
      && item.contract_kind === "slide" && !item.deleted && !item.hidden);
    const content = slide?.revisions.find((entry) => entry.revision === slide.active_revision)?.content;
    const match = typeof content === "string" ? SCRIPT.exec(content) : null;
    if (!match) continue;
    JSON.parse(match[1]).steps.forEach((step, index) => {
      if (!step.say) return;
      const entry = { pageid: page.pageid, title: page.title, step: index, say: step.say };
      // A step with choices is a question: the lecture waits there for the learner's answer.
      if (Array.isArray(step.choice)) entry.choice = step.choice;
      outline.push(entry);
    });
  }
  return outline;
}

/** What the backend asked the learner before teaching, while that question is still open. */
export function pendingQuestion(snapshot) {
  const taught = (snapshot?.renderboard?.pages ?? []).some((page) => page.status === "active");
  const last = (snapshot?.requests ?? []).at(-1);
  return !taught && last?.state === "completed" && last.answer ? last.answer : null;
}

/**
 * Split a question that offers choices into its parts. The backend writes it as one line:
 * "开讲前先问两件事。 ① 你在哪个阶段？〔小学｜初中〕 ② 学过多少？〔没学过｜学过〕".
 * A question without choices comes back as the opening alone.
 */
export function askedChoices(text) {
  const shape = /([^①②③④⑤〔〕]+)〔([^〔〕]+)〕/g;
  const questions = [];
  let opening = null;
  for (const match of text.matchAll(shape)) {
    opening ??= text.slice(0, match.index).replace(/[①②③④⑤\s]+$/, "").trim();
    const options = match[2].split("｜").map((option) => option.trim()).filter(Boolean);
    if (options.length > 1) questions.push({ q: match[1].trim(), options });
  }
  return questions.length ? { opening, questions } : { opening: text.trim(), questions: [] };
}

/** Tell the Page in `frame` which step is being narrated; `null` shows every step. */
export function cueStep(frame, step) {
  frame.contentWindow?.postMessage({
    type: "interax-component-event",
    topic: CUE_TOPIC,
    payload: step === null ? { mode: "all" } : { mode: "step", step },
  }, "*");
}

export class LecturePlayer {
  #run = 0;
  #wake = () => {};
  #picks = [];

  /**
   * show(pageid) displays a Page and resolves once it is rendered; cue(step) reveals up to a
   * step; voice.start(text) resolves when the sentence has been spoken and voice.stop() cuts it.
   */
  constructor({ show, cue, voice, onChange = () => {} }) {
    Object.assign(this, { show, cue, voice, onChange });
    this.outline = [];
    this.index = 0;
    this.playing = false;
    this.more = false;
    this.waiting = false;
    this.saying = undefined;
  }

  get current() { return this.outline[this.index]; }

  /** What is being said right now: the step's narration, or the verdict on a choice. */
  get caption() { return this.saying ?? this.current?.say; }

  /** The learner picked a choice on the page being narrated. */
  choose(option) {
    if (!this.playing || !this.current?.choice) return;
    this.#picks.push(option);
    this.voice.stop();
    this.#wake();
  }

  // Stay on a question until the right choice is picked, saying why each pick is right or wrong.
  async #answer(entry, live) {
    while (live()) {
      if (!this.#picks.length) {
        this.waiting = true;
        this.onChange();
        await new Promise((resolve) => { this.#wake = resolve; });
        continue;
      }
      const picked = entry.choice[this.#picks.shift()];
      if (!picked) continue;
      this.waiting = false;
      this.saying = picked.say;
      this.onChange();
      await this.voice.start(picked.say);
      if (picked.right) break;
    }
    this.waiting = false;
    this.saying = undefined;
  }

  /** Replace the outline as the lecture grows; `more` means further pages may still arrive. */
  setOutline(outline, more) {
    this.outline = outline;
    this.more = more;
    this.index = Math.min(this.index, outline.length);
    this.#wake();
    this.onChange();
  }

  async play() {
    if (this.playing) return;
    if (this.index >= this.outline.length && !this.more) this.index = 0;
    this.playing = true;
    const run = ++this.#run;
    const live = () => this.playing && run === this.#run;
    while (live()) {
      const entry = this.current;
      if (!entry) {
        if (!this.more) break;
        await new Promise((resolve) => { this.#wake = resolve; setTimeout(resolve, 300); });
        continue;
      }
      await this.show(entry.pageid);
      if (!live()) return;
      this.cue(entry.step);
      this.#picks = [];
      this.onChange();
      // Fetch what is said next while this step is being spoken, so pages follow without a gap.
      this.voice.prepare?.([
        ...(entry.choice ?? []).map((choice) => choice.say),
        ...this.outline.slice(this.index + 1, this.index + 3).map((next) => next.say),
      ]);
      await this.voice.start(entry.say);
      if (!live()) return;
      if (entry.choice) {
        await this.#answer(entry, live);
        if (!live()) return;
      }
      this.index += 1;
    }
    if (run === this.#run) this.playing = false;
    this.onChange();
  }

  pause() {
    this.playing = false;
    this.#run += 1;
    this.waiting = false;
    this.saying = undefined;
    this.voice.stop();
    this.#wake();
    this.onChange();
  }

  /** Move by whole steps; a running lecture continues from the new position. */
  async seek(offset) {
    const resume = this.playing;
    this.pause();
    this.index = Math.max(0, Math.min(this.outline.length - 1, this.index + offset));
    const entry = this.current;
    if (entry) {
      await this.show(entry.pageid);
      this.cue(entry.step);
    }
    this.onChange();
    if (resume) return this.play();
  }
}

/** Narration cut into sentences: some browser voices fall silent partway through a long one. */
export function sentences(text) {
  return (text.match(/[^。！？!?；;]+[。！？!?；;”’」）)]*/g) ?? [text])
    .map((part) => part.trim()).filter(Boolean);
}

// Voices that only sound natural are worth preferring; novelty voices are worth avoiding.
const NATURAL = /natural|neural|online|premium|enhanced|siri|google/i;
const NOVELTY = /eddy|flo\b|grandma|grandpa|reed|rocko|sandy|shelley|bubbles|bells|bahh|boing|whisper|zarvox|trinoids|organ|cellos|jester|wobble|albert|bad news|good news|superstar|junior|ralph|fred\b/i;

/** The most natural installed voice for `lang`, or undefined to leave the choice to the browser. */
export function pickVoice(voices, lang) {
  const family = lang.slice(0, 2).toLowerCase();
  const score = (voice) => (voice.lang.replace("_", "-").toLowerCase() === lang.toLowerCase() ? 2 : 0)
    + (NATURAL.test(voice.name) ? 4 : 0) - (NOVELTY.test(voice.name) ? 8 : 0);
  return voices
    .filter((voice) => voice.lang.toLowerCase().startsWith(family))
    .map((voice, index) => ({ voice, rank: score(voice), index }))
    .sort((first, second) => second.rank - first.rank || first.index - second.index)[0]?.voice;
}

const readingTime = (text) => Math.max(1200, text.length * 230);
const spokenLanguage = (text) => (/[一-鿿]/.test(text) ? "zh-CN" : "en-US");

/** Speak with the browser's own voice; fall back to reading time when it stays silent. */
export function browserVoice(synthesis = globalThis.speechSynthesis) {
  let finish = () => {};
  return {
    available: Boolean(synthesis),
    spoken: Boolean(synthesis),
    start(text) {
      return new Promise((resolve) => {
        const timer = setTimeout(resolve, this.spoken ? readingTime(text) * 2 + 3000 : readingTime(text));
        finish = () => { clearTimeout(timer); resolve(); };
        if (!this.spoken) return;
        const lang = spokenLanguage(text);
        const chosen = pickVoice(synthesis.getVoices?.() ?? [], lang);
        const parts = sentences(text);
        parts.forEach((part, index) => {
          const utterance = new SpeechSynthesisUtterance(part);
          utterance.lang = lang;
          if (chosen) utterance.voice = chosen;
          utterance.onerror = finish;
          if (index === parts.length - 1) utterance.onend = finish;
          synthesis.speak(utterance);
        });
      });
    },
    stop() {
      if (this.spoken) synthesis.cancel();
      finish();
    },
  };
}

// The shortest valid recording; playing it inside a tap lets later narration start by itself.
const SILENCE = "data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQAAAAA=";

/**
 * Speak with a voice the host synthesises: POST {text} to `endpoint` answers with audio. The
 * voice is used once probe() finds the endpoint; until then, and whenever a sentence cannot be
 * fetched or played, `fallback` speaks instead.
 */
export function serverVoice({ endpoint, fallback, request = globalThis.fetch?.bind(globalThis), player }) {
  const clips = new Map();
  let audio = player;
  let finish = () => {};
  let turn = 0;
  let on = true;
  let rate = 1;
  let chosen = null;
  const clip = (text) => {
    const key = `${chosen ?? ""}\n${text}`;
    if (!clips.has(key)) {
      clips.set(key, request(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(chosen ? { text, voice: chosen } : { text }),
      }).then((response) => (response.ok ? response.blob() : null))
        .then((blob) => (blob ? URL.createObjectURL(blob) : null))
        .catch(() => null));
      for (const [known, pending] of clips) {
        if (clips.size <= 48) break;
        clips.delete(known);
        pending.then((url) => url && URL.revokeObjectURL(url));
      }
    }
    return clips.get(key);
  };
  return {
    remote: false,
    /** The voices the host offers, as [{id, label}]; empty until probe() has found them. */
    voices: [],
    /** Speak with one of the host's voices, or with the browser's own when `id` is "browser". */
    use(id) {
      this.stop();
      this.local = id === "browser";
      chosen = this.local || !id ? null : id;
    },
    local: false,
    /** Playback speed, 1 being the voice's own pace. */
    set rate(value) { rate = Number(value) || 1; if (audio) audio.playbackRate = rate; },
    get rate() { return rate; },
    get spoken() { return on; },
    set spoken(value) { on = Boolean(value); fallback.spoken = on && fallback.available; },
    /** Ask the host whether it offers a voice; resolves to whether it does. */
    async probe() {
      try {
        const response = await request(endpoint);
        const offered = response.ok ? await response.json() : {};
        this.remote = Boolean(offered.voice);
        this.voices = offered.voices ?? [];
      } catch { this.remote = false; }
      return this.remote;
    },
    /** Call from a tap: browsers only let audio start by itself after one. */
    unlock() {
      if (!this.remote || audio) return;
      audio = new Audio(SILENCE);
      audio.play().catch(() => {});
    },
    prepare(texts) {
      if (this.remote && !this.local && on) texts.filter(Boolean).forEach(clip);
    },
    async start(text) {
      if (!this.remote || this.local || !on) return fallback.start(text);
      const mine = ++turn;
      finish();
      const url = await clip(text);
      if (mine !== turn) return undefined;
      if (!url) return fallback.start(text);
      audio ??= new Audio();
      return new Promise((resolve) => {
        // Everything that can end this sentence ends this one only, never a later sentence.
        let over = false;
        const done = () => {
          if (over) return;
          over = true;
          clearTimeout(timer);
          if (finish === done) finish = () => {};
          resolve();
        };
        const timer = setTimeout(done, readingTime(text) * 2 + 5000);
        finish = done;
        const unheard = () => { if (mine === turn && !over) fallback.start(text).then(done); };
        audio.onended = done;
        audio.onerror = unheard;
        audio.src = url;
        // Set after the source: loading a new clip puts the speed back to normal.
        audio.playbackRate = rate;
        Promise.resolve(audio.play()).catch(unheard);
      });
    },
    stop() {
      turn += 1;
      if (audio) { audio.onended = null; audio.onerror = null; audio.pause(); }
      fallback.stop();
      finish();
    },
  };
}

// A request may carry the learner's own material between these marks (see the Skill's notes).
const MATERIAL_OPENS = "【材料】";
const MATERIAL_CLOSES = "【材料结束】";
const unmarked = (text) => text.replaceAll(MATERIAL_OPENS, "〔材料〕").replaceAll(MATERIAL_CLOSES, "〔材料结束〕");

/** The request for a lecture on `material` ({name, text}), or `words` alone without one. */
export function withMaterial(words, material) {
  if (!material) return words;
  const asked = words.trim() || "请按我给的这份材料讲一堂课。";
  return `${asked}\n${MATERIAL_OPENS}《${unmarked(material.name)}》\n${unmarked(material.text)}\n${MATERIAL_CLOSES}`;
}

/**
 * GET offers handout formats and their size limit; POST with the file as
 * the body answers with its text ({text, pages, ocrPages, truncated}) or with {error}.
 */
export function materialReader({ endpoint, request = globalThis.fetch?.bind(globalThis) }) {
  let limit = Infinity;
  let accept = ".pdf";
  return {
    get accept() { return accept; },
    /** Ask the host whether it reads files; resolves to whether it does. */
    async probe() {
      try {
        const response = await request(endpoint);
        if (!response.ok) return false;
        const offer = await response.json();
        limit = Number(offer.maxBytes) || Infinity;
        accept = offer.accept || ".pdf";
        return Boolean(offer.enabled);
      } catch { return false; }
    },
    /** The extracted text and its source metadata, or an error to show the learner. */
    async read(file) {
      if (file.size > limit) throw new Error(`文件太大，最多 ${Math.floor(limit / 1048576)} MB。`);
      let response;
      try {
        const separator = String(endpoint).includes("?") ? "&" : "?";
        response = await request(`${endpoint}${separator}name=${encodeURIComponent(file.name)}`, {
          method: "POST", headers: { "Content-Type": file.type || "application/octet-stream" },
          body: file,
        });
      } catch { throw new Error("现在读不了文件，稍后再试。"); }
      const answer = await response.json().catch(() => ({}));
      if (!response.ok || typeof answer.text !== "string") {
        throw new Error(answer.error || "现在读不了文件，稍后再试。");
      }
      return {
        name: file.name, text: answer.text, pages: answer.pages ?? null,
        ocrPages: answer.ocrPages ?? 0, truncated: Boolean(answer.truncated),
      };
    },
  };
}
