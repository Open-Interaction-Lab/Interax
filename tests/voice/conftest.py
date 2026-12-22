"""Shared setup for the voice tests."""

from __future__ import annotations

try:
    from pipecat.tests.utils import run_test
except ImportError:  # the voice extra is not installed; these tests skip themselves
    run_test = None

if run_test is not None and run_test.__kwdefaults__ is not None:
    # Pipecat's harness gives a test pipeline one second to start. On a machine busy at that
    # instant (several test runs starting together) a test misses it and fails, and because the
    # harness leaves that pipeline running, the whole run then never ends: one "F" and nothing
    # after it. A start that late is slow, not wrong.
    run_test.__kwdefaults__["start_timeout"] = 15.0
