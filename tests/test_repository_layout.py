from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_root_skill_directory_contains_only_framework_skills() -> None:
    names = sorted(path.name for path in (ROOT / "skills").iterdir() if path.is_dir())

    assert names == ["animation", "live-slides", "mini-game"]


def test_executable_scripts_are_grouped_under_scripts() -> None:
    assert not list(ROOT.glob("*.sh"))
    assert not list(ROOT.glob("*.py"))
    assert (ROOT / "scripts" / "install.sh").is_file()
    assert (ROOT / "scripts" / "start-interax.sh").is_file()
    assert (ROOT / "scripts" / "framework" / "start-interax.sh").is_file()
    assert (ROOT / "scripts" / "start-cpu.sh").is_file()
    assert (ROOT / "scripts" / "start-work.sh").is_file()
    assert (ROOT / "scripts" / "framework" / "start-cpu.sh").is_file()
    assert (ROOT / "scripts" / "framework" / "start-work.sh").is_file()
    assert (ROOT / "scripts" / "start-demo.sh").is_file()
    assert (ROOT / "scripts" / "model-services" / "start-asr.sh").is_file()
    assert (ROOT / "scripts" / "start-tts.sh").is_file()
    assert (ROOT / "scripts" / "model-services" / "start-tts.sh").is_file()
    assert (ROOT / "scripts" / "model-services" / "start-voxturn.sh").is_file()
    assert (ROOT / "examples" / "live-lecture" / "scripts" / "start.sh").is_file()
    for launcher in (
        "start-a2a.sh",
        "start-asr.sh",
        "start-backend.sh",
        "start-frontend.sh",
        "start-tts.sh",
        "start-voice-services.sh",
        "start-voice.sh",
        "start-voxturn.sh",
    ):
        assert not (ROOT / "examples" / "live-lecture" / "scripts" / launcher).exists()
    assert (ROOT / "scripts" / "environment" / "update_indexes.py").is_file()


def test_shared_deployment_template_and_license_are_present() -> None:
    assert (ROOT / "interax.example.toml").is_file()
    assert not (ROOT / "voice.example.toml").exists()
    assert not (ROOT / "examples" / "live-lecture" / "voice.example.toml").exists()
    assert (ROOT / "LICENSE").is_file()
    assert not (ROOT / "Makefile").exists()
    assert not (ROOT / "CHANGELOG.md").exists()
    assert not (ROOT / "CONTRIBUTING.md").exists()
    assert not (ROOT / "SECURITY.md").exists()
    assert not (ROOT / "dist").exists()


def test_browser_sdk_is_in_framework_source() -> None:
    assert (ROOT / "src" / "interax_sdk" / "interax.js").is_file()
    assert not (ROOT / "sdk").exists()


def test_live_lecture_is_not_registered_as_a_framework_skill() -> None:
    assert not (ROOT / "skills" / "live-lecture").exists()
    assert (ROOT / "examples" / "live-lecture" / "skills" / "live-lecture" / "SKILL.md").is_file()


def test_examples_contain_only_the_retained_application() -> None:
    names = sorted(path.name for path in (ROOT / "examples").iterdir() if path.is_dir())

    assert names == ["live-lecture"]


def test_removed_application_and_upstream_manifests_are_absent() -> None:
    assert not (ROOT / "examples" / "live-coding").exists()
    assert not (ROOT / "examples" / "promo-video").exists()
    assert not (ROOT / "UPSTREAM.md").exists()
    assert not (ROOT / "upstream-manifest.json").exists()


def test_work_has_a_distribution_specific_import_name() -> None:
    assert (ROOT / "src" / "interax_work" / "__init__.py").is_file()
    assert not (ROOT / "src" / "agents").exists()
