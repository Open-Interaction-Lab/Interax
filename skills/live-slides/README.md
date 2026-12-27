# Live Slides Skill

English | [中文](README.zh-CN.md)

Create a session with `client.createSession({ application: "live-slides" })` to build editable slide decks and revise individual content blocks.

## Files

- `SKILL.md` defines page organization, editing, research, media, and summaries.
- `items.json` defines heading, body, diagram, formula, exercise, media, and interactive Items.
- `visual.json` defines a 1280×720 canvas and title, body, column, and grid slots.
- `config.toml` configures multi-page streaming and concurrency.
- `tools.json` lists the public tools `renderboard_operation`, `web_search`, `web_fetch` and `weather`, plus the private tool `workspace_read`.
- `example.py` selects initial-slide, new-page, and targeted-edit behavior and validates page titles.
- `materials/page.html` supplies the page shell.

## Requests and delivery

For example, ask for a title slide about the solar system and a second slide about Earth. A later request can update only the diagram labels on the Earth slide. Each new subject receives a Page. Edits preserve unaffected Pages and Items, and the first useful Page is delivered before the complete deck finishes.

Capability names in `tools.json` are declarations. The framework supplies the corresponding tools. Search supports factual research, with fetch used for missing, truncated, or explicitly requested source content.

## Example requests

```text
Create a concise two-slide deck about the solar system. Use a title slide first and explain Earth on the second slide.
Change only the labels in the Earth diagram and preserve the title slide and other content.
```

Each new subject receives a Page. Edits preserve unaffected Pages and Items. The first useful Page can be delivered before the whole deck finishes. `example.py` selects between the first slide, a new Page, and a targeted edit. The plan validator rejects a new subject title on an already occupied Page. A new subject is never silently merged into an old Page. A Page is removed only after the user explicitly asks for replacement or deletion.

## Page routing contract

- The first title Item uses `page_title` to identify its subject.
- `create_item` with a `page_title` matching an existing Page routes to that Page.
- A different `page_title` on an occupied Page receives a new `pageid`.
- Items admitted during the same planning turn count when the host chooses a Page.
- Skill slots with the same name can be reused on separate Pages because occupancy is tracked per `pageid`.
- Edits to existing content preserve the Page and Item identity and append an Item revision.

Content blocks are independent Items that can be previewed and restored separately. Layout uses named slots from `visual.json`, then tries a free rectangle when a slot cannot fit the content. If no space remains, the host asks the model to correct the layout.

For factual slides, the worker searches with a precise query and uses returned text when available. It fetches a source page when the text is missing, truncated, or the user requested a particular page. Source URLs and dates remain in the research summary. If the user supplied complete material or only requested layout changes, the worker proceeds directly to layout.
