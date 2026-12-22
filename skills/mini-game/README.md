# Mini Game Skill

English | [中文](README.zh-CN.md)

Create a session with `client.createSession({ application: "mini-game" })` to generate browser games with independent game, controls, and HUD Items.

## Files

- `SKILL.md` defines playable game delivery and control contracts.
- `items.json` defines Item types and generation limits.
- `visual.json` defines canvas slots and focus behavior.
- `config.toml` configures the agent.
- `tools.json` declares permitted capabilities.
- `example.py` implements application workflow behavior.
- `materials/page.html` supplies game and touch-control styles.

## Browser contracts

The game is playable when its Page loads. Clicker games show an initial score of zero, and platform games provide a player and reachable ground. Startup and every restart publish a complete `score:update` snapshot, including when values match the previous event.

Support keyboard and pointer input. Platform controls use stable `data-control` values `left`, `right`, `jump`, and `restart`. Clicker games expose their requested click target and a restart control where supported. Visible labels follow the user's language.

Controls keep fixed hit targets while idle. Animation can affect scores, particles, backgrounds, and short press feedback. The arena content limit is 20,000 characters, and controls use 9,000. `auto_focus=true` gives the arena keyboard focus after rendering. The domain protocol constrains event envelopes, topics, and payloads. Verify actual input and restart behavior in a browser.

## Example requests

```text
Make a small clicker game where the Star button increases the visible score from zero.
Make a platform game with arrow keys and touch controls, a score, and a restart button.
Lower the jump height so the second platform remains reachable.
```

The first build should be playable as soon as the Page loads. A vague request defaults to one self-contained `arena` Item. Add separate controls, HUD, or rules Items only when the user explicitly asks for separate surfaces or needs targeted edits later.

## Component events

Components send events through this envelope:

```js
parent.postMessage({ type: "interax-component-event", topic, payload }, "*");
```

| Topic | Payload |
| --- | --- |
| `score:update` | `{score, best, height}` |
| `game:control` | `{direction: "left" | "right" | "stop"}` |
| `game:command` | `{command: "restart"}` |

The arena publishes a complete `score:update` snapshot at startup and on each restart, including when values match the previous event. Consumers read commands from `event.data.payload`. The page shell forwards events to other components without echoing them to the source iframe and replays the latest topic when a component loads.

## Research

For requests about current rules, records, people, events, APIs, or versions, the worker searches with a precise query and uses returned Search text when available. It fetches key pages when Search text is missing or truncated. It can build game mechanics directly when the user supplies all material or the request needs no current facts.
