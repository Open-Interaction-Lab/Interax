(() => {
  // A lecture player cues the step it is narrating through the host's component-event channel.
  // Without a cue the page is being browsed, so every step is shown after a short grace period.
  const steps = [...document.querySelectorAll("[data-step]")];
  // A code page keeps one section per program state and shows exactly one of them.
  const states = [...document.querySelectorAll("[data-at]")];
  const lines = [...document.querySelectorAll("[data-line]")];
  const root = document.documentElement;
  let state = 0;
  const showState = (current) => {
    if (!states.length) return;
    let chosen = states[0];
    for (const entry of states) if (Number(entry.dataset.at) <= current) chosen = entry;
    state = Number(chosen.dataset.at);
    states.forEach((entry) => { entry.hidden = entry !== chosen; });
    lines.forEach((line) => line.classList.toggle("on", line.dataset.line === chosen.dataset.hl));
    const count = document.querySelector(".stepper-count");
    if (count) count.textContent = `${state} / ${states.length - 1}`;
  };
  const ready = () => root.classList.add("lec-ready");
  const showAll = () => {
    steps.forEach((element) => element.classList.remove("is-hidden", "is-current"));
    root.classList.add("lec-browse");
    showState(Infinity);
    ready();
  };
  const showUntil = (current) => {
    steps.forEach((element) => {
      const step = Number(element.dataset.step);
      element.classList.toggle("is-hidden", step > current);
      element.classList.toggle("is-current", step === current && step > 0);
    });
    root.classList.remove("lec-browse");
    showState(current);
    ready();
  };
  // While browsing, the learner steps through the program by hand.
  document.querySelector(".stepper-prev")?.addEventListener("click", () => showState(Math.max(0, state - 1)));
  document.querySelector(".stepper-next")?.addEventListener("click", () => showState(state + 1));
  // A quiz is answered on the page itself; the pick is also announced so a lecture player that
  // is waiting on this question can speak the verdict and move on.
  const quiz = document.querySelector(".qz");
  const verdict = document.querySelector(".qz-verdict");
  quiz?.querySelectorAll(".qz-opt").forEach((option) => option.addEventListener("click", () => {
    if (quiz.classList.contains("is-solved")) return;
    const right = option.hasAttribute("data-right");
    option.classList.add(right ? "is-right" : "is-wrong");
    verdict.textContent = `${right ? "✓ " : "✗ "}${option.dataset.why}`;
    verdict.classList.toggle("is-right", right);
    verdict.classList.toggle("is-wrong", !right);
    if (right) quiz.classList.add("is-solved");
    parent.postMessage({
      type: "interax-component-event",
      topic: "lecture:choice",
      payload: { option: Number(option.dataset.opt), right },
    }, "*");
  }));
  const browse = setTimeout(showAll, 240);
  addEventListener("message", (event) => {
    const message = event.data;
    if (message?.type !== "interax-component-event" || message.topic !== "lecture:cue") return;
    clearTimeout(browse);
    const cue = message.payload ?? {};
    if (cue.mode === "step" && Number.isInteger(cue.step)) showUntil(cue.step);
    else showAll();
  });
})();
