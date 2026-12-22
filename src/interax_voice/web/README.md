# Interax Voice browser

English | [中文](README.zh-CN.md)

The header opens the conversation drawer and settings. Click the collection title to switch between available collections.

## Using the shell

- The board stage shows suggested voice prompts while empty and a sandboxed 16:9 HTML board when pages arrive. Use the arrows at its lower edge or click the page counter to open the page list.
- The orb starts a call or toggles mute. The hang-up button ends it. The call bar shows the voice phase and two subtitle tracks. Each shows the latest two lines, scrolls smoothly as text arrives and highlights the active speaker. Above the bar, the status pill shows the highest-priority activity, such as an A2A task or intent preparation. Click it when available for details.
- Open the conversation drawer from the header or call bar for the full transcript, action tags, task, Job and search cards, or saved conversations. The drawer starts closed and opens as an overlay. On a wide screen, pin it beside the board. With `?board=off`, the board is hidden and the full conversation becomes the centered main view.
- Settings contain voice memory, recording and a new conversation action. Expand the collapsed Developer Debugging section for end-of-turn and interruption controls, the latency timeline with its `intent` track, and memory details. URL overrides such as `?memory_audio=`, `?record=` and `?vad_stop_secs=` take precedence over the corresponding controls. Error toasts appear at the top center.

Below 768 px, the drawer and settings use the full width. One subtitle track floats above the call controls and switches when the current speaker's text arrives.

## Extending and building

[`shell-state.ts`](src/shell/shell-state.ts) defines state transitions without the DOM. [`shell-view.ts`](src/shell/shell-view.ts) mounts the shell and exposes five optional slots. The reference browser uses the defaults.

| Slot | Host |
| --- | --- |
| `topLeft` | Actions beside the conversation button |
| `headerBadge` | Status beside the collection title |
| `stageEmpty` | Empty board stage |
| `boardControls` | Left side of the board's lower controls |
| `overlays` | Drawers and dialogs |

[`style.css`](style.css) defines shared design tokens for the warm off-white surface, forest green accent, amber speaking state and coral alerts. After building, open [`preview.html`](preview.html) directly to try the empty and populated boards, overlay and pinned drawers, expanded settings, and narrow layout without a backend.

Run from this directory with Node.js 22.18 or newer.

```bash
npm ci
npm run typecheck
npm test
npm run build
```

[`build.mjs`](build.mjs) bundles the client, AudioWorklet and CSS into `dist/` for the Python server. The generated `index.html` adds content hashes to the JavaScript and CSS URLs for cache invalidation.

## Interface language

The interface starts in English. Choose English or Chinese in the header before connecting. Both clients remember the choice in local storage on the same origin. The button locks while connecting, during a call and whenever the conversation contains messages or pages. Choose **Settings → New conversation** to end the call and unlock the button. Existing content keeps its original language.
