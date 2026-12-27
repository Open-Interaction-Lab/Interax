"""Run the Live Lecture A2A backend with narration projection enabled."""

from pathlib import Path

from a2a_adapters.__main__ import main
from interax_live_lecture.canvas_layout_gate import close_layout_gate
from interax_live_lecture.publisher import NarrationPublisher

if __name__ == "__main__":
    skill_root = Path(__file__).resolve().parents[2] / "skills"
    if not skill_root.is_dir():
        skill_root = Path(__file__).parent / "skills_builtin"
    main(
        artifact_publishers=(NarrationPublisher(),),
        application="live-lecture",
        allow_quick_answer=False,
        skill_root=skill_root,
        on_shutdown=(close_layout_gate,),
    )
