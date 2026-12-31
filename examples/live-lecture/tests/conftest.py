"""Resource cleanup for Live Lecture tests."""

from collections.abc import AsyncIterator

import pytest
from interax_live_lecture.canvas_layout_gate import close_layout_gate


@pytest.fixture(autouse=True)
async def close_canvas_pool_after_test() -> AsyncIterator[None]:
    # Workflow tests bypass the backend shutdown hook. Once pytest closes the
    # test loop, the pool's idle timer can no longer reap its browser.
    yield
    await close_layout_gate()
