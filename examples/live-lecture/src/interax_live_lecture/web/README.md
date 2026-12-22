# Live Lecture voice browser

English | [中文](README.zh-CN.md)

The Live Lecture browser uses the [shared Interax Voice shell](../../../../../src/interax_voice/web/README.md). Lecture-specific controls occupy the five shell slots. The standard conversation drawer, settings and `?board=off` work in both clients.

## Starting a lecture

The empty board shows three sample prompts. Click the microphone and say what you want to learn. The call bar shows two lines per speaker on wide screens and follows the active speaker on narrow screens.

Use **Courses and handouts** in the upper-left corner to preload courses, search and preview animations, or upload a handout. The button shows the selection count.

The upload accepts UTF-8 `.txt` and `.md` files up to 15 MB, plus PDF when `[lecture].reader` is configured. The server reads the file over HTTP, so you can upload while the voice call is disconnected. The browser shows the filename, character count and PDF page count when available. It holds the extracted text until the call is ready, then sends it once through `lecture-material`.

## Following a lecture

Switch collections from the header and browse a collection from the board's lower edge. Use the arrows to turn pages or click the counter to open the page list. A marker in the list identifies the page being taught. The badge beside the collection title shows lecture status.

On the left of the same controls, **Pause** and **Resume** preserve the page on screen. Use **Repeat this page** on the page being taught or **Teach this page** on another page. The controls send `repeat` or `goto` with `htmlId` and `pageId` through `lecture-control`. Playback follows once that page starts. While browsing, **Back to lecture** or manually selecting the current narrated page restores following while preserving playback state. Spoken requests to teach the previous or next page also work.

While following, `lecture_cue` selects the page and sends its step into the iframe through `lecture:cue`. The browser resends the step after a reload. An explicit cue with `asked: true` restores following, and `step: null` shows the whole page. The browser reports the viewed page through `lecture-view` and forwards `lecture:choice` events through `lecture-choice`. `lecture_duck` lowers playback volume during interruptions.

Above the call bar, the status pill shows only the highest-priority activity. From highest to lowest, the priorities are active A2A delegation (30), next-page writing (20) and intent preparation (10). A top-center toast shows retry progress during automatic rejoin. It clears after a successful rejoin. If retries run out, a toast prompts you to start a new call.

## Modules and build

| Module | Responsibility |
| --- | --- |
| [`main.ts`](src/main.ts) | Mount the shared shell and connect the transport, `topLeft`, `stageEmpty` and `overlays` |
| [`lecture-board.ts`](src/lecture-board.ts) | Adapt the shared board and fill `headerBadge` and `boardControls` |
| [`lecture-intent.ts`](src/lecture-intent.ts) | Format learner-facing preparation summaries |
| [`courses.ts`](src/courses.ts) | Select courses and search or preview animations |
| [`material.ts`](src/material.ts) | Upload handouts and hold extracted text for the call |
| [`rejoin.ts`](src/rejoin.ts) | Retry an interrupted call |

Run here with Node.js 22.18 or newer.

```bash
npm ci
npm run typecheck
npm test
npm run build
```

The build imports the shared TypeScript, AudioWorklet and CSS from the framework directory. It bundles those assets with the application and writes content-hashed asset URLs into `dist/index.html`. The application voice server serves that directory. [Application setup](../../../README.md)

## Interface language

The interface starts in English. Choose English or Chinese in the header before connecting. Both clients remember the choice in local storage on the same origin. The button locks while connecting, during a call and whenever the conversation contains messages or pages. Choose **Settings → New conversation** to end the call and unlock the button. Existing content keeps its original language.
