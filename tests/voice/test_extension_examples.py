"""Run the extension guide examples against the installed framework interfaces."""

import re
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("pipecat")
pytest.importorskip("a2a")

from interax_voice.application import VoiceApplication
from interax_work.status_view import BoardStatus, PlanStatus, SessionStatus, StatusSnapshot


@pytest.mark.parametrize("guide", ["extensions.md", "extensions.zh-CN.md"])
def test_extension_examples(guide: str) -> None:
    path = Path("docs") / guide
    examples = ModuleType("extension_examples")
    for snippet in re.findall(r"```python\n(.*?)```", path.read_text(), re.DOTALL):
        exec(compile(snippet, str(path), "exec"), examples.__dict__)

    snapshot = StatusSnapshot(
        session=SessionStatus(session_id="test"),
        plan_items=(
            PlanStatus(id="p", title="Report", abstract="", status="done", files=("report.md",)),
        ),
        renderboard=BoardStatus(mode="single"),
    )
    assert examples.ReportPublisher().initialize(snapshot) == frozenset({"report.md"})
    assert isinstance(examples.create_application({"language": "en"}), VoiceApplication)
