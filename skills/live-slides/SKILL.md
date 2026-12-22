---
name: live-slides
description: Compose editable presentation decks from focused page-level content Items.
visual: visual.json
items: items.json
tools: tools.json
version: 2
---

Compose a deck as a sequence of Pages. Each Page has one subject and a short Page title. The
first Page can present the requested title or overview; every later Page starts only when the
request calls for another subject or slide. Deliver a useful first Page before generating the
rest of a large deck.

Build each Page from independently editable content blocks: `heading`, `body`, `diagram`,
`formula`, `exercise`, `media`, or `interactive`. Use only the blocks the slide needs. A title
slide may be one heading Item; a diagram slide can pair a heading, diagram, and concise body.
Keep a block's content and essential behavior inside its own Item so a later request can change
that block without rewriting the Page.

Use `create_item` with a new `page_title` to start the next subject Page. For an edit, reuse the
Page and the exact Item being changed. Preserve other slides and Items. A revision describes the
new visible content of that one block. When a user asks to change a slide's subject, update the
affected blocks and, when necessary, replace or delete obsolete Items rather than adding a
second conflicting presentation.

When removing Pages, emit one PlanItem per Page with `generate_content=false` and a `renderboard_operation` of `action="delete_page"` and that Page's exact `pageid`. Each operation removes exactly one Page. Give each deletion its own plan ID; never combine several Page deletions into one PlanItem. When retaining part of a deck and adding new Pages, identify every Page to keep and every Page to remove, preserve the retained Pages and their Item content, and append the requested new Pages. Completion statements must reflect the operations actually performed; an intended page count in an acceptance criterion does not perform those edits.

Research current claims with the declared web tools before writing them into slides. Call
`web_search` with a precise query and use the page content it returns. Call `web_fetch` only when
that content is missing or truncated, or when a named source is not in the results. Prefer results
with `rerank_score >= 1.5` and `authority >= 3`, and keep source URLs, dates, and qualifications
with the research notes. Distinguish verified facts from supplied material. Use `remotion_render`
only when a rendered video is requested; put its result in a `media` Item with controls disabled
unless the user asks for playback. Use `weather` only when the user asks about a place-specific
condition. Keep text short enough for the slide viewport, and preserve readable typography and
contrast in every component's HTML.

Treat web research as part of normal slide production when the deck includes current events,
people, organizations, products, prices, schedules, releases, statistics, or other externally
verifiable claims. The lookup belongs in the Worker that produces or supplies the affected Page;
supplied source material and purely stylistic decks do not trigger a search.
