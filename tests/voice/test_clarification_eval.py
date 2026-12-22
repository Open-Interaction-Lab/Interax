"""Offline checks for the evaluation suite and scoring, without model claims."""

from pathlib import Path

from interax_voice.eval.__main__ import load_cases, score

CASES = Path(__file__).parents[2] / "src/interax_voice/eval/cases.json"


def test_suite_covers_decisions_and_channels() -> None:
    cases = load_cases(CASES)
    assert 10 <= len(cases) <= 20
    assert {case.expected.decision for case in cases} == {"ask", "defer", "proceed", "answer"}
    assert {turn.channel for case in cases for turn in case.prompt} == {
        "voice",
        "text",
        "attachment",
        "transcript",
    }


def test_wrong_routing_and_invalid_questions_fail() -> None:
    case = load_cases(CASES)[0]
    assert not score(
        case, {"decision": "proceed", "focus": "none", "goal": "Guess", "question": ""}
    )["passed"]
    assert not score(case, {"decision": "ask", "focus": "entity", "goal": "", "question": ""})[
        "passed"
    ]
    assert not score(case, None)["passed"]
    assert score(
        case, {"decision": "ask", "focus": "entity", "goal": "", "question": "Which brand?"}
    )["passed"]
