from __future__ import annotations

import re
import stat
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from interax_work.config import load_config as load_work
from scripts import configure

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/configure.py"


def run_isolated(directory: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-IS", str(SCRIPT), "--preset", "cloud-bailian", *args],
        cwd=directory,
        text=True,
        capture_output=True,
    )


def test_standalone_defaults_and_safe_replacement(tmp_path: Path) -> None:
    first = run_isolated(tmp_path)
    assert first.returncode == 0, first.stderr
    output = tmp_path / "interax.toml"
    generated = output.read_bytes()
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    output.write_bytes(b"previous config")
    output.chmod(0o644)
    refused = run_isolated(tmp_path)
    assert refused.returncode and "--force" in refused.stderr
    assert output.read_bytes() == b"previous config"
    assert not list(tmp_path.glob("*.bak.*"))

    replaced = run_isolated(tmp_path, "--force")
    assert replaced.returncode == 0, replaced.stderr
    (backup,) = tmp_path.glob("interax.toml.bak.*")
    assert re.fullmatch(r"interax\.toml\.bak\.\d{8}-\d{6}", backup.name)
    assert backup.read_bytes() == b"previous config"
    assert output.read_bytes() == generated
    for path in (output, backup):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize(
    "args",
    [
        ("--validate",),
        ("--host", "localhost"),
        ("--bailian-key-env", 'bad"\n[unknown]'),
        ("--deepseek-key-env", "sk-invalid"),
        ("--openai-key-env", "1KEY"),
    ],
)
def test_bad_arguments_or_missing_models_leave_file_intact(
    tmp_path: Path, args: tuple[str, ...]
) -> None:
    output = tmp_path / "existing.toml"
    output.write_text("original")
    result = run_isolated(tmp_path, "--output", output.name, "--force", *args)
    assert result.returncode != 0
    assert output.read_text() == "original"
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("preset", ["cloud-bailian", "openai-live", "local-gpu"])
@pytest.mark.parametrize("lecture", [False, True])
def test_presets_load_with_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preset: str, lecture: bool
) -> None:
    output = tmp_path / "settings.toml"
    args = [str(SCRIPT), "--preset", preset, "--output", str(output)]
    if lecture:
        args.extend(["--live-lecture", "--deepseek-key-env", "WORK_KEY"])
    monkeypatch.setenv("WORK_KEY", "never-serialize-this")
    monkeypatch.setattr(sys, "argv", args)
    configure.main()
    text = output.read_text()
    assert "never-serialize-this" not in text and "api_key =" not in text
    work = load_work(output)
    deepseek = "WORK_KEY" if lecture else "DEEPSEEK_API_KEY"
    assert work.default_provider == "deepseek"
    assert work.providers["deepseek"].api_key_env == deepseek
    assert work.providers["deepseek"].api == "chat_completions"


def test_automatic_work_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "config.toml"
    args = [str(SCRIPT), "--preset", "cloud-bailian", "--output", str(output)]
    monkeypatch.setattr(sys, "argv", args)
    configure.main()
    assert load_work(output).default_provider == "deepseek"
    original = output.read_text()
    sys.argv.append("--force")
    invalid = original.replace("[providers.deepseek]", "[providers.deepseek]\nunknown = true")
    monkeypatch.setattr(configure, "render", Mock(return_value=invalid))
    with pytest.raises(SystemExit):
        configure.main()
    assert output.read_text() == original
    assert not list(tmp_path.glob("*.bak.*"))
