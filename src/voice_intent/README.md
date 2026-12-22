# Voice Intent

English | [中文](README.zh-CN.md)

Voice Intent observes an ongoing conversation and asks backend agents to prepare useful results ahead of time. While the user discusses a topic, an agent can gather material, draft a document, or evaluate an approach. The main model can continue that work when the user needs it.

The main model handles the conversation. Voice Intent observes, prepares, and reports independently. It does not speak to the user or block the main model. Unused preparation and independently created tasks are acceptable outcomes.

## Two independent A2A clients

Voice Intent and the main model use separate backend connections and task state, sharing the same A2A implementation. The backend can be Interax Work or another A2A agent. Agent Cards describe available capabilities; the module does not prescribe a particular deliverable.

Both clients can send messages, query tasks, request cancellation, and follow task updates, notification timelines, and artifacts. Notification timelines and renderable HTML are optional extensions. Ordinary A2A tasks and direct Message responses are supported.

Voice Intent can manage multiple agents, contexts, and tasks. Work is associated with an agent, context ID, and task ID. A context associates interactions; shared files, memory, and workspace behavior depend on the backend.

Preparation results remain in the intent client's state. They do not automatically enter the main model's context or open a page in the UI. Reports and explicit handoff connect the two clients.

## Conversation and decisions

Voice Intent maintains a model conversation for each voice session. A fixed system prompt contains its responsibilities, operation semantics, output schema, and agent capabilities. Observations and assistant decisions then alternate in history, preserving how user goals and preparation choices developed.

Each user message includes newly observed dialogue and the current work state, recent main-model operations, and yielded contexts. Each assistant message retains the complete structured decision. Operation results arrive in the next observation; a historical operation or report is a proposal until later evidence confirms execution or delivery. The memo holds short current goals and next steps alongside the conversation history.

The runtime retains full task snapshots. A per-observation character budget prioritizes recent work details and marks omissions. Current observations determine task state, ownership, and permissions. Historical records help explain earlier choices but cannot restore handed-off tasks or establish current artifact state.

The model produces:

| Output | Purpose |
| --- | --- |
| Operations | A list of send, get, cancel, or local archive operations; it may be empty |
| Reports | Reusable results, important additions, or corrections for the main model |
| Memo | Goals, constraints, and next steps needed for the next decision |

The runtime follows task updates automatically, so the model normally needs no `get_task` polling. A query is optional, and its result becomes input for the next decision. There is no model-tool reasoning loop within one decision.

Operations execute in list order. Their results update work state. Operations requiring newly returned IDs wait for the next decision. Sending supports either text or a standard A2A Message with parts and metadata. Direct Message responses are retained too.

An active task can be continued using its task ID. Terminal tasks cannot be restarted; subsequent work can use the context ID. The backend determines how it creates tasks and reuses results.

## History compaction

Before a new request, the runtime checks the context's character count. Above `compact_trigger_chars`, the same model summarizes older complete rounds together with any existing summary. The latest `compact_keep_rounds` observation/decision pairs remain unchanged afterward. Defaults are 192000 characters, three retained rounds, and an 8000-character summary limit. A round is an observation and its assistant decision, not a user utterance.

The summary preserves changes in goals and preferences, preparation results, exact agent/context/task identifiers, unresolved work, failures, uncertain results, reports, and handoffs. It follows the fixed system prompt as historical reference and does not change instructions or permissions. Ordinary rounds append to a stable message prefix; compaction requires rebuilding the cache from the summary onward.

Compaction is a separate summarization request. It executes no operations and sends no reports to the main model. Only a valid summary replaces earlier history. A failed summary leaves history intact and issues no new operations in that round. The character threshold triggers compaction; it is not a provider token limit. Allow space for retained rounds, the latest input, fixed instructions, and output. When no older rounds can be compressed, recent history stays intact.

The trace records actual model messages under `intent.request` and summaries and round counts under `intent.compact`. History belongs to the current voice session; a service restart or new session does not restore the previous Intent decision chain.

## Archiving and handoff in decision context

When a finished task no longer needs detailed attention, the intent model can emit `archive_task` with a `task_id` and a `summary` describing its results, uses, and limitations. An optional `context_id` checks the task's context. Summaries are limited to 1500 characters.

Only Intent-owned tasks in completed, failed, canceled, or rejected states can be archived. Tasks awaiting input or authorization remain active. In subsequent state observations, an archived work item exposes only agent, context, and task identifiers, terminal state, an archive flag, and the summary. Subsequent observations omit notifications, artifact details, operation records, and the last report. Earlier rounds remain unchanged until history compaction. Archiving is local context management: it makes no backend request, deletes no remote results, and sends no report to the main model.

An explicit successful `get_task` restores the details. A failed query preserves the summary and supplies an error for the next decision. Subscription updates do not expand archived tasks. Underlying client snapshots and report deduplication data may remain in runtime memory; archiving controls subsequent state observations.

Handed-off tasks immediately leave Intent's current work state and cannot be reclaimed by querying them. Historical records remain as context and grant no operation permissions. The runtime retains ownership and lifecycle metadata to prevent further operations and determine when a yielded context becomes available. Reports already in main-model history remain unchanged.

The memo holds current preparation goals, constraints, and next steps. Archived summaries hold finished-task history; handed-off task details and obsolete steps should not be copied into the memo. The model chooses when to archive and writes the summary. The runtime enforces terminal-state checks, compact input, and removal after handoff.

## Scheduling

Dialogue and backend updates trigger decisions. These include finalized user transcripts, completed model text responses, task updates, and operation results. Task handoff and context release also update the decision input.

Each session has at most one decision request in flight. Routine updates coalesce until the
configured minimum interval expires. A completed preparation or a report rejected after a Task
revision change can wake the next decision early. That decision sees the current work and whether
a report is still pending.

Before a new preparation is submitted, the runtime checks for user turns and main-model
delegations that arrived during the decision. A newer event triggers reconsideration before
submission. The runtime retains the message ID for an unconfirmed send and suppresses identical
repeated preparation requests.

## Observing the main flow

Voice Intent observes both dialogue and the main model's A2A operations. Dialogue provides user goals, tool requests show what the main model is doing, and backend responses and task updates establish execution state. This includes new delegations that do not reference prepared work.

The decision input's `main_operations` contains at most eight recent A2A operations. Each record includes the agent, method, requested context, task and skill, a request text excerpt, and returned identifiers, task state and status-message text. Direct Message responses contribute a text excerpt. Later task status updates replace the corresponding result summary. The window does not copy main-client artifacts, file content, metadata, or a growing event history.

Call status is separate from task state: pending, returned, error, interrupted with an uncertain outcome, or no confirmed response. A returned call does not imply task completion, and a returned cancellation request does not imply cancellation. An unconfirmed result does not establish that the remote operation never ran. Spoken promises, generated responses, and completed tasks do not establish what the user has heard or seen.

Intent compares actual main requests with its preparation goals to decide what remains useful. Observation itself neither cancels preparation nor changes ownership. Handoff still follows task identity and the configured context policy. Observing a main-client task grants no permission to operate on it.

Recent operations use at most one quarter of the input character budget. Long text is clipped and older records are omitted when necessary; relevant goals and constraints can remain in the short memo. Request starts, call outcomes, and task status changes use the existing minimum-interval scheduler without additional polling or blocking the main flow. Artifact-only updates do not trigger decisions through this observation channel.

## Reports in the main conversation

A decision may produce no reports. The prompt requires the first report to describe a complete, directly reusable result supported by backend evidence. A page with completed body content qualifies; a title, footer, or partial element does not. A first-visible-content notification or a completed task state alone does not establish completeness. Later reports cover newly completed results, material changes affecting reuse, or corrections. Reports identify the agent, context, task, reusable results, and remaining limitations. The intent model decides when to report.

Voice Intent stores the latest report as work state. The main model receives each new report as an appended history message. Later reports can correct earlier ones without replacing them. Reports do not request a response or interrupt speech.

The main model treats reports as internal reference. During ordinary questions, follow-ups, or topic corrections, it answers the user without volunteering preparation updates or asking whether to display the results. It uses reports when the user explicitly requests relevant creation, viewing, or use, or asks about preparation progress. Existing explicit delegations continue normally.

The prompt requires a new or corrected fact for each report; rephrasing the same results does not warrant another report. Result counts and status must come from backend responses for the corresponding agent, context, and task. Voice Intent cannot use its own results to infer what another context has delivered.

Text models receive reports through Pipecat's context-append interface. GPT-Live receives silent context updates, including its delegation context, while local history retains the same reports. Both paths observe finalized user transcripts.

## Handoff

A request to explain something verbally first limits the current response mode. Voice Intent may continue preparing silently as new interests emerge, without waiting for a request to create an artifact. An explicit cancellation of background preparation must be respected. Duplicate preparation stops when the main model takes responsibility for producing or delivering the same result; oral explanation alone does not constitute that handoff.

When creation or display is requested, the main model first checks preparation reports and prefers suitable existing results. A different page count or outline can be handled by editing and extending the existing context. The user need not know about preparation or explicitly request reuse. Incompatible results or applications, or a request for an independent new work, can justify a fresh context.

When suitable preparation exists, the main model must include its reported IDs in tool arguments and describe what to retain, edit, and deliver. Reusing an outline while regenerating the artifacts is not reuse; not yet displayed does not mean not yet created. Writing “reuse the existing results” in the message does not identify the work; omitting both IDs creates independent work. The prompt also asks Voice Intent to stop adding preparation for a request once the main model has taken responsibility for producing or delivering the same result, retaining existing results and waiting for new unmet needs. This preparation decision is made by the model; runtime handoff continues to follow explicit operation targets.

When the main model sends to, queries, or requests cancellation of a task, that task becomes main-owned immediately. Voice Intent issues no further operations against it. Already submitted remote requests may finish; the main model does not wait for them.

A task-specific operation releases only that task. Context-only continuations follow the compatibility setting described below. Other preparation can continue.

The main model and preparation assistant provide one continuous service to the user. On first delivery, describe the complete result without separating preparation from subsequent additions or assuming that the user has seen prepared pages. Describe version changes when the user has actually seen an earlier version and requested edits.

Handoff does not publish cached preparation artifacts to the UI. The main client receives its own delivery through A2A. For example, Interax Work can return renderable HTML again after a continuation request, allowing the normal display path to present it. Other agents use their own delivery behavior.

## Why context compatibility is configurable

Interax Work currently supports one active Task per Context. A message carrying only a context ID steers that active Task; it creates a subsequent Task after the previous one ends. Concurrent submissions from Voice Intent and the main model can therefore change the same work.

`yield_context_on_main_use` supports this backend behavior and defaults to `true`. It controls temporary context yielding and adds matching instructions to both models' prompts. The runtime enforces the operation restrictions.

| Setting | When the main model operates using only a context ID |
| --- | --- |
| `true` | Pauses Voice Intent operations in that context and hands off its existing preparation tasks |
| `false` | Preserves Voice Intent's work in that context; suitable for backends with independent concurrent Tasks and explicit routing semantics |

With either setting, directly operating on a Task hands it to the main model. Context yielding is temporary; task handoff is not automatically reversed. An old Task remaining main-owned does not block new work. The current yielded-context list determines which contexts are paused; a released context can accept subsequent Tasks. An independent new topic can start in a new context without waiting for the old context to be released or for an explicit creation request.

The runtime observes Tasks known to both clients. A yielded context becomes available when all known Tasks are terminal and no main-model operations or preparation requests remain in flight. Input-required, auth-required, and unknown states are not terminal. Release triggers a new preparation decision; the intent model decides whether new work is useful.

For example, preparation Task t1 has completed. The main model starts t2 in the same context c to refine and deliver the result. Voice Intent pauses operations in c until t2 ends. It may then start new preparation in c, but cannot resume operating on handed-off Tasks t1 or t2.

Main-client subscriptions provide call outcomes and task status for decisions and coordination; full artifacts remain with the main client. An uncertain submission keeps the context paused. The current implementation requires a subsequent successful context-only submission by the main model to resolve the uncertainty before release. Only Tasks observed by these two clients are known; the runtime does not automatically discover all Tasks created by third-party clients. Such deployments need appropriate backend coordination or discovery support.

## Hooks into the Interax Voice main flow

Assembly lives in `create_pipeline` in [pipeline.py](../interax_voice/pipeline.py), controlled by the intent configuration switch. A **read** takes information or a signal from the main flow for Voice Intent to use. A **write** changes the main flow's context, backend tracking scope, or UI output. Updating Voice Intent's own dialogue buffer counts as a read.

The two processors sit before and after the main model. With other processors omitted:

```text
User context aggregator → IntentContextProcessor → Main model → IntentOutputProcessor → Speech and UI output
```

Both processors forward incoming frames unchanged. User dialogue is read through an aggregator callback, model output through frames, and reports are written through the context-append interface. The full set of hooks is:

| Hook location | Read or write | Information and purpose |
| --- | --- | --- |
| Main-model prompt assembly | Write: model instructions | Uses `handoff_prompt` to append handoff guidance and the configured compatibility section, explaining preparation reports and how to use their agent, context, and task references. GPT-Live's delegation context receives these instructions too. |
| Session history restoration | Read: existing dialogue | Reads restored user and assistant text messages so preparation can follow the conversation's existing topic. |
| User aggregator's `on_user_turn_message_added` callback | Read: committed user text | `IntentContextProcessor` passes finalized user messages to Voice Intent as input for its next decision. |
| `IntentOutputProcessor`, immediately after the main model | Read: generated text and turn signals | Collects `LLMTextFrame` content and records it on `LLMFullResponseEndFrame`. Response-start and interruption signals clear the buffer. This keeps preparation informed by the main model's latest output; it does not confirm that the user has heard it. |
| A2A tool callback `delegate_application` | Read: request and operation target; write: ownership and tracking scope | Records main-model A2A requests, including new delegations without IDs. Before `send_message`, `get_task`, or `cancel_task`, tells Voice Intent to release the addressed work and enrolls matching contexts in main-client tracking. It then invokes the original tool handler with unchanged arguments and return path. Application operations through `VoiceSession.delegate` also use this callback. |
| Report callback `IntentContextProcessor.report` | Write: main-model history | Appends a preparation report as reference information using `LLMMessagesAppendFrame(run_llm=False)`. The main model can use it in later conversation without an immediate inference or speech request. |
| Main-client backend subscription | Read: task states and operation completion | Identifies terminal Tasks and waits for in-flight operations before releasing a yielded context. Updates call outcomes and task states in Intent’s decision input without copying main-client artifacts. |
| Backend processor's `on_ready` / `on_closed` callbacks | Read: session lifecycle signals | Starts preparation subscriptions and decision scheduling, then releases workers, connections, and the model client when the session closes. |
| UI emitter connected by `set_emitter`, and shared trace | Write: observability output | Sends `voice_intent` status over RTVI and records decisions, operations, and reports for inspection. These status messages do not deliver a page or enter main-model context. |

GPT-Live has two adaptations in [live.py](../interax_voice/live.py). With native speech input, finalized transcripts travel upstream to the user context aggregator for the user-message callback above, and downstream for captions. External ASR text already passes through the aggregator. Reports use `append_context` to update the remote conversation and delegation context silently, while retaining the same report in local history.

Backend task updates come from Voice Intent's own A2A client. It independently subscribes to notification timelines, reads tasks and artifacts, and reuses the main client's content extraction interfaces. Standard message support, context tracking, and task-state handling in the [backend module](../interax_voice/backend/README.md) are shared infrastructure. Voice Intent consumes its preparation results itself; only explicit reports enter main-model history.

## Configuration

Enable the module in the main configuration and register an A2A agent:

```toml
[intent]
enabled = true
yield_context_on_main_use = true
min_interval_s = 5
timeout_s = 20
compact_trigger_chars = 192000
compact_keep_rounds = 3
compact_summary_chars = 8000
base_url = "https://api.deepseek.com"
model = "deepseek-flash"
api_key_env = "DEEPSEEK_API_KEY"

[a2a.agents.interax]
url = "http://127.0.0.1:8766"
```

The decision service must support Chat Completions and JSON output. `history_turns` defaults to 24 recent dialogue entries per observation; `max_input_chars` defaults to 48000 characters per state observation, excluding fixed instructions and capabilities. The three `compact_*` settings above control multi-round history. Main-model delegation remains available when the module is disabled.

## Agent-specific guides

Markdown guides describe how to prepare and reuse an application's work. Each configured agent can have separate preparation and main-model handoff guides. Files are appended in list order to the respective stable system instructions and apply only to that agent. Available capabilities still come from its Agent Card.

```toml
[intent.agent_guidance.interax]
preparation = ["src/voice_intent/guidance/work-preparation.md", "src/voice_intent/guidance/live-slides.md"]
handoff = ["src/voice_intent/guidance/work-handoff.md"]
```

The key `interax` must name an entry in `[a2a.agents]`. UTF-8 file paths are relative to the service process working directory, or absolute. Files are read when a session is created; edits take effect in new sessions and do not change an existing Intent session's fixed prompt prefix. Invalid configuration or unreadable files raise errors. These are operator-maintained instructions. Disabling Intent also disables their injection.

The bundled [Work preparation guide](guidance/work-preparation.md) covers application prediction, Context reuse, and reporting. The [slides scenario](guidance/live-slides.md) selects live-slides by default for ordinary discussions. Without this supplement, the general guide prefers live-lecture for unspecified needs when available. The [Work handoff guide](guidance/work-handoff.md) helps the main model check application compatibility and select, revise, or add pages. English sessions use the adjacent `.en.md` version of each configured guide when available. Otherwise the configured file is used as written. Chinese sessions use the configured file directly.

For example, after eight pages are prepared, the main model can ask live-slides to retain five, delete the other three, and add two, delivering seven pages. Reports should list confirmed usable page titles with brief descriptions. The explicitly requested Skill also persists in work state and reports. The backend performs the edits, and actual delivery determines completion. This changes the original workspace; copying between Contexts and arbitrary live-lecture page removal are outside this capability.

## Reading the implementation

Start with [model.py](model.py) for conversation history, compaction, operations, and reports. Continue with [engine.py](engine.py) for task state, scheduling, and handoff. [processor.py](processor.py) observes dialogue and delivers reports; [prompt.py](prompt.py) holds both models' instructions, including input/output conventions, examples, and compatibility guidance.

See [Interax Voice](../interax_voice/README.md) for pipeline assembly and the [A2A backend module](../interax_voice/backend/README.md) for connections, notifications, and artifact consumers.

## Behavior checks

[Model tests](../../tests/voice/test_voice_intent_model.py) cover history append, incremental dialogue, retention of recent rounds during compaction, and history preservation after failed requests. [Runtime tests](../../tests/voice/test_voice_intent.py) cover scheduling, A2A state isolation, reports, archiving, main-flow observations, and handoff. Model-generated reuse choices need live conversation or recorded-request replay; offline tests verify deterministic interface and state behavior.
