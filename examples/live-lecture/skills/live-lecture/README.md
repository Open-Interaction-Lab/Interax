# Live Lecture Skill

English | [中文](README.zh-CN.md)

This Skill turns a topic into narrated pages whose points appear as they are spoken. Start a session with `application: "live-lecture"`. The application backend loads this Skill from `examples/live-lecture/skills`.

## Files

| File | Purpose |
| --- | --- |
| `SKILL.md` | Teaching sequence, page scope, narration, and illustration instructions |
| `items.json`, `visual.json` | Slide, figure, demo and canvas item kinds and 1280×720 canvas slots |
| `config.toml`, `tools.json` | Streaming workflow and allowed tools |
| `layouts.json`, `example.py` | Layout registry, page validation, normalization, renderers, and workflow |
| `materials/` | Page shell, inline styles, and progressive reveal runtime |

## Planning records

The planning stream accepts `page`, `learner`, and learner-question records. `PageSpec` validates each page before normalization into a slide and optional visual PlanItems. A point's `text` is visible content and its `say` is spoken narration. The host supplies item identity, bounds, dependencies, and acceptance criteria. Matching page titles update existing pages.

Voice requests carry `[Start lesson]` after the request text when the tutor owns clarification.
`[Opening example]` and `【开课例子】` start a private context and allow one content page;
`[Short supplement]` and `【简短补充】` still allow two pages for an independent interlude.

Layouts include title, points, steps, compare, formula, and figure. The registry controls supported fields and rendering. Standard plan items remain supported by the workflow normalizer.

Each planning line is a JSON record. A page has a title, layout, spoken introduction, and layout-specific fields. A point has screen text and narration, and appears when its narration step plays. `PageSpec` validates records. `normalize_record` turns a page into a `slide` PlanItem and adds a `figure`, `demo` or `canvas` PlanItem when requested. The host assigns Item identity, bounds, dependencies, and acceptance criteria. A title matching an existing page updates that page. Standard `plan_item` records and direct answers still pass through the normalizer.

## Learner and presentation

A new lesson establishes the learner's stage and prior knowledge. Missing information produces a short choice-based question. A `learner` record stores audience, known material, prerequisite gaps, and teaching style.

The styles are `popular` for intuitive introductions, `framework` for structured study and practice, and `theory` for definitions, derivations, assumptions, and worked examples. Prerequisite gaps receive their own pages before they are used.

When the request does not identify the learner and does not ask to begin immediately, the first turn asks one short multiple-choice clarification and creates no page. The learner's answer becomes the next delegation, and the lecture does not ask again. Questions contain one to three prompts, each with two to five choices. Clients that do not recognize the choice format can display or speak it as text. The workbench turns it into buttons and sends the question and selected answer in the next delegation.

Before the first page, the planner records `audience`, `known`, `style`, and prerequisite `gaps`. The host stores that learner record in the first page's `lecture-script` and includes it in later planning requests. `popular` lessons usually have 5–8 pages, `framework` lessons 8–12, and `theory` lessons 8–12. Each missing prerequisite receives a page before the lesson relies on it.

## Page types and layout fields

The `learner` record can select `editorial`, `storybook`, `blueprint`, `studio` or `chalkboard` with `theme`. Use `art_direction` for a custom design. Pages inherit the lesson design unless the planner specifies a page override. A new theme on a later page leaves earlier pages unchanged.

Use `cards` to group examples, `timeline` for sequences, `callout` for a key idea and `split` to put text beside a visual. A `canvas` page can show a sketch while the worker builds the full visual. If generation exhausts its retries, the static page remains visible.

The six introductory layouts are `title`, `points`, `steps`, `compare`, `formula`, and `figure`. Structured and theory lessons can also use `derive`, `code`, `plot`, `flow`, `forces`, `circuit`, `lens`, `light`, `demo`, and `quiz`. The page schema and supported fields are validated by `PageSpec` in `example.py`; `layouts.json` is the registry for layout purposes, content blocks, rendering owners, and visual slots.

- `derive` contains two to six `lines`, each with LaTeX `tex`, an on-screen `note`, and spoken `say`. Longer derivations continue on another page.
- `formula.tex` renders LaTeX. `formula.text` accepts a plain-text formula. Wrap inline math in `$...$` in `text`, `lead.text`, and `note`. A `lead` is a definition or theorem shown before the other page content.
- A `demo` contains a `build` request for an interactive visualization, simulation, 3D scene, or algorithm. Each page has either a figure or a demo, not both. With up to three points they can share a page in a wide figure slot. Otherwise the demo uses a full-width slot or moves to the following page.
- `code` describes a complete program and run. Each step uses `at`, `say`, `stack`, `heap`, and `out`. `at` matches the source line text, not a line number. Omitted state fields carry over from the previous step. The host highlights the closest matching line and can leave it unhighlighted when no line matches.
- `plot`, `flow`, `forces`, `circuit`, `lens`, and `light` are rendered by the host from validated parameters. Their schemas define bounded curves and marks, graph nodes and edges, force directions, circuit components, lens rays, and reflection/refraction steps.
- `quiz` presents a single-choice question with two to four options. A correct option uses `right: true`; each option can include a feedback explanation. The page can be answered without narration playback. If a quiz is embedded in another layout, the host moves it to a following “Title · Think about it” page.

Formula output uses inline SVG from ziamath with STIX Two Math glyphs, so the page does not depend on browser math fonts or external resources. Without the optional `lecture` extra, formulas display their LaTeX source. The host measures rendered content and rejects records that do not fit. It instead preserves readable output where possible: formulas that cannot render stay as source, long derivations continue on another page, wide single-line formulas shrink, and extra points move to a continuation page. Rejected records and source-formula fallbacks produce WARNING logs.

Demo scripts must be present and pass `node --check`. When Node is available, `materials/demo_smoke.js` runs them against a browser-like stub and triggers registered handlers, timers, and animation frames once. This catches common immediate `TypeError` and `ReferenceError` failures, but does not validate calculations or visual correctness. The worker gets up to three retries for syntax failures. A final smoke-only failure does not block the lesson. The page reports runtime errors and scales content that exceeds its slot.

Quiz choices are single-select. Results are not sent to the backend, so later pages do not adapt to right or wrong answers. Code execution states are model-authored and are not run for verification. Current factual topics do not receive web research by default.

Narration artifacts associate page/step identities with spoken text and reveal cues. The voice application synchronizes pages, choices, pauses, interruptions, and resumption. Figure and interactive demo workers populate the configured visual slots.

## Verify

Run from the repository root. The last command requires configured services and credentials.

```bash
.venv/bin/python -m pytest examples/live-lecture/tests/test_lecture.py -q
node --test examples/live-lecture/tests/demo_lecture.test.mjs
.venv/bin/python -m pytest examples/live-lecture/tests/test_lecture_live.py -m integration -q -s
```

The detailed Chinese reference contains planning examples and layout-specific fields. Runtime prompt resources retain their original language to preserve lesson generation behavior. See the [application guide](../../README.md).

The first measure checks narration arrival time. Live behavior also checks page readiness during normal-speed narration and workbench step display and manual navigation.

## Known limitations

- Complex geometry diagrams that require several precisely aligned shapes can be unreliable. Simple diagrams work better.
- Generated figures appear when ready and do not yet reveal in sync with narration steps.
- A new lesson can stop after only a few pages without an error. For a new lesson shorter than five pages, the host asks for one continuation from the stopping point. If the retry is still short, the request completes with the available pages. Clarification turns, follow-up questions, and page edits do not use this retry.
- Demo code is generated by a model. Syntax errors and errors caught by the smoke check are retried, while incorrect calculations, labels, and visuals are not detected.
- Demos do not currently follow narration cues in the lecture preview.
