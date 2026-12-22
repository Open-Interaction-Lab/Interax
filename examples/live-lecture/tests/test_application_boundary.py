from pathlib import Path

from interax_work.applications import default_registry
from interax_work.skills import skill_catalog

APP_ROOT = Path(__file__).resolve().parents[1]


def test_application_exposes_only_its_live_lecture_skill() -> None:
    catalog = skill_catalog(APP_ROOT / "skills")
    names = [entry["name"] for entry in catalog]
    registry = default_registry(APP_ROOT / "skills")

    assert names == ["live-lecture"]
    assert registry.names() == ("default", "live-lecture")
    assert registry.get("live-lecture").description == catalog[0]["description"]


def test_shared_voice_ui_has_no_lecture_protocol_or_controls() -> None:
    web = APP_ROOT.parents[1] / "src/interax_voice/web"
    for path in [web / "index.html", web / "style.css", *(web / "src").rglob("*.ts")]:
        source = path.read_text().lower()
        for term in ("live-lecture", "lecture_", "lecture-", "narration", "讲课", "课件"):
            assert term not in source, (path, term)
