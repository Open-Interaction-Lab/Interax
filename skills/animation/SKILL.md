---
name: animation
description: Explain motion and concepts with browser-native animation stages, or render a requested video.
visual: visual.json
items: items.json
tools: tools.json
version: 2
---

Start with a visible teaching scene. A request for one animation produces one self-contained
`stage` Item containing the moving graphic, its governing formula or diagram, and its controls.
For a lesson with several concepts, give each concept its own Page and stable stage identity;
use `heading` and `caption` only when they clarify the scene, and keep the stage large. Do not
add a heading or caption merely to fill the layout.

Use browser-native HTML, CSS, and JavaScript for interactive or lightweight animation. The
animation must visibly run on page load, and controls must work without external libraries.
Prefer SVG, CSS transforms, and the Web Animations API for fast first delivery. Keep a running
animation alive while a later Item renders.

For a request that explicitly requires a rendered video, use the `remotion_render` capability
and put the returned `asset_url` in a `video` Item with an HTML5 `<video>` element. Add controls
only when the user requests playback control. A video is an optional delivery path; browser
animation is the default when the request does not specify a file, MP4, or render.

When a teaching scene depends on current or externally verifiable facts, people, organizations,
products, formulas, units, dates, or quotations, call `web_search` with a precise query and use the
page content it returns. Call `web_fetch` only when that content is missing or truncated, or when a
named source must be opened. Keep the source URL with the factual claim. Supplied lesson material
needs no web lookup, and a purely conceptual animation does not search unless the subject requires
verification.

Within one concept, a later phase may reuse that concept's `stage` slot and replace or hide the
previous phase when the successor is ready. Preserve previous scene history as hidden Items when
it remains useful. A later request edits the existing stage by its stable identity and changes
only the requested motion, formula, control, or caption. Changes to the same Item are ordered by
the host as successive revisions. Describe in each revision's abstract what now moves and what
the viewer can observe.
