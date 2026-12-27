import json
from pathlib import Path

import pytest

from interax_work import RenderboardOperation
from interax_work.skills import ItemContract, Skill, skill_catalog
from interax_work.streaming import StreamingAgent
from interax_work.web_tools import WebToolRuntime
from tests.helpers import internal_renderboard, internal_session


def test_skill_loads_material_and_agent_initializes(tmp_path: Path) -> None:
    root = tmp_path / "skills"
    directory = root / "presentation"
    (directory / "materials").mkdir(parents=True)
    (directory / "SKILL.md").write_text("Use the presentation material.", encoding="utf-8")
    (directory / "visual.json").write_text(
        '{"version":1,"initialize":"materials/page.html",'
        '"templates":{"wide":"materials/page.html",'
        '"compact":"materials/compact.html"},'
        '"page_title":"Starter page",'
        '"initial_items":[{"item_id":"hero","title":"Hero",'
        '"abstract":"Initial hero", "material":"materials/hero.html"}]}',
        encoding="utf-8",
    )
    (directory / "tools.json").write_text(
        '{"version":1,"page_mode":"multi","public_tools":["renderboard_operation"]}',
        encoding="utf-8",
    )
    (directory / "materials/page.html").write_text("<main>{{items}}</main>", encoding="utf-8")
    (directory / "materials/compact.html").write_text(
        '<main class="compact">{{items}}</main>', encoding="utf-8"
    )
    (directory / "materials/hero.html").write_text("<h1>Skill hero</h1>", encoding="utf-8")
    skill = Skill(directory)
    assert skill.default_template == "<main>{{items}}</main>"
    assert skill_catalog(root)[0]["name"] == "presentation"
    agent = StreamingAgent(name="skilled", skill_root=root, skill_name="presentation")
    assert agent.instructions == "Use the presentation material."
    assert {tool.name for tool in agent.tools} == set()
    status_skill = agent.read_status().skill
    assert status_skill is not None
    assert status_skill.public_tools == ("renderboard_operation",)
    assert len(status_skill.page_templates) == 2
    page_template = next(entry for entry in status_skill.page_templates if entry.name == "wide")
    assert page_template.name == "wide"
    assert page_template.material_source == "materials/page.html"
    assert page_template.path == ("renderboard/materials/presentation/materials/page.html")
    private_state = (agent.workspace_root / ".interax/state.json").read_text()
    assert any(
        template["name"] == "wide"
        for template in json.loads(private_state)["skill"]["page_templates"]
    )
    assert page_template.path in private_state
    assert page_template.path not in agent.status_path.read_text()
    assert not agent.read_status().renderboard.enabled
    assert not (agent.workspace_root / "renderboard").exists()
    internal_renderboard(agent)
    assert (agent.workspace_root / page_template.path).read_text(encoding="utf-8") == (
        "<main>{{items}}</main>"
    )
    workspace = agent.workspace_root
    assert workspace.joinpath("renderboard/pages/page-0.html").exists()
    assert (
        workspace.joinpath("renderboard/materials/presentation/materials/page.html").read_text(
            encoding="utf-8"
        )
        == "<main>{{items}}</main>"
    )
    assert (
        workspace.joinpath("renderboard/materials/presentation/materials/hero.html").read_text(
            encoding="utf-8"
        )
        == "<h1>Skill hero</h1>"
    )
    status = agent.read_status()
    indexed_paths = {entry.path for entry in status.project_tree}
    assert {
        "README.md",
        "STATUS.md",
        "renderboard/assets.json",
        "renderboard/templates/page.html",
        "renderboard/pages/page-0.html",
        "renderboard/items/page-0/hero/revision-0.html",
        "renderboard/materials/presentation/materials/page.html",
        "renderboard/materials/presentation/materials/compact.html",
        "renderboard/materials/presentation/materials/hero.html",
    } <= indexed_paths
    assert status.renderboard.pages[0].material_source == (
        "renderboard/materials/presentation/materials/page.html"
    )
    item = status.renderboard.items[0]
    assert item.material_source == "renderboard/materials/presentation/materials/hero.html"
    assert item.revisions[0].material_source == item.material_source
    assert (workspace / item.revisions[0].html_path).read_text(encoding="utf-8") == (
        "<h1>Skill hero</h1>"
    )
    compact_template = next(
        entry for entry in status_skill.page_templates if entry.name == "compact"
    )
    internal_renderboard(agent).apply(
        RenderboardOperation(action="select_page_template", pageid=0, template_name="compact")
    )
    selected_page = agent.read_status().renderboard.pages[0]
    assert selected_page.material_source == compact_template.path
    assert selected_page.state_version == status.renderboard.pages[0].state_version + 1
    assert '<main class="compact">' in (workspace / selected_page.html_path).read_text(
        encoding="utf-8"
    )
    board = internal_renderboard(agent)
    board.create_page(1)
    created = board.state.pages[1]
    assert created.material_source == page_template.path
    assert "compact" not in (workspace / created.html_path).read_text()
    assert "<main>" in (workspace / created.html_path).read_text()


def test_live_slides_skill_exposes_only_declared_slide_tools() -> None:
    agent = StreamingAgent(name="slides", skill_root="skills", skill_name="live-slides")

    names = {tool.name for tool in agent.tools}
    assert "renderboard_operation" in Skill(Path("skills/live-slides")).tools.public_tools
    assert "remotion_render" not in names


@pytest.mark.parametrize(
    "skill_name",
    ["live-slides", None],
)
def test_deepseek_web_research_is_native_to_every_session(
    skill_name: str | None, tmp_path: Path
) -> None:
    agent = StreamingAgent(
        name="web-enabled",
        skill_root="skills" if skill_name is not None else None,
        skill_name=skill_name,
        workspace_parent=tmp_path,
        web_runtime=WebToolRuntime(api_key="secret", base_url="https://api.deepseek.com"),
    )

    names = {tool.name for tool in agent.tools}
    assert {"web_search", "web_fetch"} <= names


@pytest.mark.parametrize(
    "skill_name,triggers",
    [
        ("live-slides", ("current events", "supplied source material")),
    ],
)
def test_builtin_skills_define_web_research_policy(
    skill_name: str, triggers: tuple[str, str]
) -> None:
    skill = Skill(Path("skills") / skill_name)
    instructions = " ".join(skill.read("SKILL.md").split())
    tools = {*skill.tools.public_tools, *skill.tools.private_tools}

    assert {"web_search", "web_fetch"} <= tools
    assert "`web_search`" in instructions
    assert "`web_fetch`" in instructions
    assert "people" in instructions
    assert all(trigger in instructions for trigger in triggers)


@pytest.mark.parametrize("name", ["live-slides"])
def test_builtin_skill_item_contract_is_explicit(name: str) -> None:
    skill = Skill(Path("skills") / name)
    kinds = [entry.kind for entry in skill.items.kinds]

    assert skill.items.default_unit
    assert skill.items.plan_abstract
    assert kinds
    assert len(kinds) == len(set(kinds))
    assert all(
        entry.unit and entry.identity and entry.abstract and entry.revision
        for entry in skill.items.kinds
    )
    assert "answer" not in kinds


def test_item_contract_rejects_duplicate_kinds() -> None:
    with pytest.raises(ValueError, match="unique kind"):
        ItemContract.model_validate(
            {
                "kinds": [
                    {
                        "kind": "body",
                        "unit": "one card",
                        "identity": "named card",
                        "abstract": "what the card shows",
                        "revision": "one card surface",
                    },
                    {
                        "kind": "body",
                        "unit": "one card",
                        "identity": "named card",
                        "abstract": "what the card shows",
                        "revision": "one card surface",
                    },
                ]
            }
        )


def test_legacy_inactive_skill_session_creates_visual_materials(tmp_path: Path) -> None:
    agent = StreamingAgent(
        name="legacy", skill_root="skills", skill_name="live-slides", workspace_parent=tmp_path
    )
    internal_session(agent).store.update(lambda _: {"skill": None})
    reopened = StreamingAgent(
        name="legacy",
        skill_root="skills",
        skill_name="live-slides",
        workspace_root_path=agent.workspace_root,
    )
    assert not reopened.read_status().renderboard.enabled
    board = internal_renderboard(reopened)
    assert board.state.enabled
    page = board.state.pages[0]
    assert page.material_source == "renderboard/materials/live-slides/materials/page.html"
    assert (reopened.workspace_root / page.html_path).is_file()
    assert (reopened.workspace_root / page.material_source).is_file()


def test_live_slides_shared_facts_flow_through_worker_dependencies() -> None:
    instructions = Skill(Path("skills/live-slides")).read("SKILL.md")

    assert "depends_on" in instructions
    assert "completed result" in instructions
    assert "same values" in instructions
