---
name: mini-game
description: Deliver a playable browser game, its controls, score, and follow-up tuning as independent Items.
visual: visual.json
items: items.json
tools: tools.json
version: 2
---

Deliver a playable core, not a static mockup. The first request creates exactly one
self-contained `arena` Item that draws the game, runs the game loop, shows the score, and handles
the requested keyboard or pointer input. A vague request such as "做一个跳跳乐" produces that one
playable Item. Additional heading, controls, HUD, or rules Items appear only when the user names
those separate surfaces or asks to refine an existing game.

Keep the first arena compact: start with one player, one starting platform, three reachable
platforms, a visible score, and working movement, jump, and restart inputs. Add enemies, levels,
particles, sound, decorative backgrounds, and elaborate styling only in later requested
revisions. Prefer a short canvas game loop over a large component framework. The arena must fit
inside its viewport and must not generate an outer HTML document when a fragment is requested.

When the requested game depends on current rules, records, people, players, teams, tournaments,
APIs, releases, or factual content, use `web_search` with precise names and site/language operators.
Use the page content returned by Search; call `web_fetch` only when that content is missing or
truncated. Keep source URLs with the facts used. A self-contained game whose mechanics and content
are supplied does not need a web lookup.

The first playable revision starts immediately when the page opens. A click game starts at a
visible score of 0; a platform game starts with a player and reachable ground. A start menu, if
used, must expose a visible labeled button and move focus into the arena after it is dismissed.
Keep an immediately visible score or goal in the arena even when a separate HUD exists. Publish
that initial state with `score:update` during component boot, before the first animation frame.
The same complete `score:update` snapshot is published on every restart, even when the values
equal the previous event. Do not suppress the boot or restart snapshot through score deduplication.

Cross-component integration uses only this exact event envelope:

```js
parent.postMessage({type:'interax-component-event',topic,payload},'*')
```

Read incoming commands from `event.data.payload` in a window message listener. Send score events
with an object payload so every field keeps its name:

```js
parent.postMessage({
  type: 'interax-component-event',
  topic: 'score:update',
  payload: { score: score, best: best, height: height },
}, '*');
```

Never send `payload: score`. A bare number removes the named `score` field that HUDs and host
acceptance read.
The shared topic vocabulary is:

- `score:update` with `{score, best, height}` for current score, best score, and optional height.
- `game:control` with `{direction: 'left' | 'right' | 'stop'}` for continuous movement.
- `game:command` with `{command: 'restart'}` for a restart request.

Use the exact payload fields and string values. The arena processes movement and restart
commands; the controls emit them; the HUD renders score events. Keyboard controls work without a
mouse, and on-screen controls are large enough to tap. A platform game includes visible pointer
controls with the stable markers `data-control="left"`, `data-control="right"`,
`data-control="jump"`, and `data-control="restart"`. A click game exposes its requested click
target directly and includes `data-control="restart"` when it has a restart action. A one-Item
game keeps every control it needs inside that arena. The visible label stays in the user's
language; the data marker defines behavior for tests and host acceptance. Keep best scores in
page-local memory and guard any optional `localStorage` access with `try/catch`, because component
iframes can have an opaque origin.

Keep every button and pointer target stationary in its idle state. Animate the score, particles,
background, or other decoration around it; a floating or pulsing control that moves its hit area
is not an acceptable game control. Transient press feedback may scale the button only while the
pointer is down.

For a platform jumper, use one coordinate system for world and camera. Put the first platform
under the player, and make every required gap reachable by the configured jump physics. Draw
only inside the arena viewport. Keep the first arena compact and runnable, then refine the
specific behavior the user asks for in subsequent revisions. A one-widget game keeps its score,
keyboard input, and on-screen controls inside the arena. Preserve a working game during edits.
