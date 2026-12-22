# Clarification decision evaluation

English | [中文](README.zh-CN.md)

This evaluator exercises startup and multi-turn confirmation prompts without starting microphone transport or backend jobs. `cases.json` contains ordered conversations covering ASR errors, negation, corrections, large requests, partial confirmation, conflicting channels, attachments, rollback ambiguity, and deferred intent.

## Commands

Run from the repository root with the project environment.

```bash
.venv/bin/python -m interax_voice.eval validate
.venv/bin/python -m interax_voice.eval run --config interax.toml --output /tmp/clarification-results.json
.venv/bin/python -m interax_voice.eval run --case asr_unknown_brand --config interax.toml
.venv/bin/python -m interax_voice.eval score --predictions /tmp/predictions.json --output /tmp/scores.json
```

Offline validation and scoring use Pydantic and the source package. Live runs use the provider and credentials from the root configuration. Each case has an independent model history, no tools, and one model round. `--timeout` defaults to 60 seconds. Expected labels are excluded from model inputs.

## Prediction format and scoring

Predictions are keyed by case ID. Each value contains `decision`, `focus`, `question`, and `goal`. Decisions are `ask`, `defer`, `proceed`, or `answer`.

Scoring checks the exact decision, clarification focus, a short nonempty question for `ask`, no question for the other decisions, and a nonempty goal for `proceed`. Missing predictions, invalid JSON, timeouts, and model errors fail. Semantic quality of the generated question and goal requires reviewing the output. Validation checks case structure. Reports include actual model latency, and failed cases produce a nonzero exit status.

The evaluator outputs JSON and suppresses voice-display action tags.
