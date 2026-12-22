"""Publish application purpose, delivery semantics and selection examples."""

from a2a.types import AgentSkill

from interax_work.applications import AgentApplication

# Built-in Skill guidance is keyed by the registered Skill, including aliased apps.
SKILL_GUIDANCE = {
    "live-slides": (
        "Slides and presentation pages",
        "Create and edit HTML slides, illustrated explanations and tables for display. "
        "Preserve the requested page count and topic order. Individual pages can be revised.",
        ["Make two slides on the solar system", "Show eight restaurants in a one-page table"],
    ),
    "mini-game": (
        "Browser games",
        "Build a playable game with controls, state and scoring. Adjust rules or difficulty.",
        ["Make a maze game with arrow keys"],
    ),
    "animation": (
        "Animated explanations",
        "Explain a concept or process with browser animation. Render video on request.",
        ["Animate Earth's orbit around the Sun"],
    ),
}

PERSISTENT_DELIVERY = (
    "Returns a trackable Task with timeline updates and renderable HTML artifacts. "
    "Omit IDs for new work. Use the Context ID to edit existing work or the Task ID "
    "to update an active task. The same application handles the entire context."
)


def application_skill(application: AgentApplication) -> AgentSkill:
    """Preserve custom descriptions and supplement built-in delivery guidance."""
    guidance = SKILL_GUIDANCE.get(application.skill or "")
    description = application.description
    if description == f"Skill application: {application.skill}":
        description = ""
    name = application.name
    examples: list[str] = []
    if guidance is not None:
        name, purpose, examples = guidance
        description = f"{description}\n{purpose}".strip()
    elif not description:
        description = f"Use {application.name} for work that needs a persistent workspace."
    return AgentSkill(
        id=application.name,
        name=name,
        description=f"{description}\n{PERSISTENT_DELIVERY}",
        tags=[application.skill or application.agent_type],
        examples=examples,
    )


def quick_answer_skill() -> AgentSkill:
    """Describe the standalone text path and its context and artifact boundaries."""
    return AgentSkill(
        id="quick-answer",
        name="Standalone text answers",
        description=(
            "Answer a standalone question using configured tools and MCP. Returns a text "
            "Message without a Task, HTML or workspace. Omit Context and Task IDs and supply "
            "all background in the message. For displayed or editable pages use a persistent "
            "skill. Select quick-answer via metadata.skill or JSON skill_hint."
        ),
        input_modes=["text/plain", "application/json"],
        output_modes=["text/plain"],
        tags=["question-answering", "text"],
        examples=["Explain the seasons in three sentences", "List three sorting algorithms"],
    )
