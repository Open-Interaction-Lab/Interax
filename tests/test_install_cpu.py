import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.mark.parametrize("is_available", [True, False])
def test_cpu_installer_checks_bailian_protocol(tmp_path: Path, is_available: bool) -> None:
    config = tmp_path / "interax.toml"
    config.write_text('[asr]\nprovider = "bailian"\napi_key = "test-key"\n')
    script = Path("scripts/install-cpu.sh").read_text()
    probe = script.split(".venv/bin/python - \"$config\" <<'PY'\n", 1)[1].split("\nPY", 1)[0]
    command = [sys.executable, "-m", "interax_voice", "--config", str(config), "--check-asr"]
    with patch.object(sys, "argv", ["-", str(config)]), patch("subprocess.run") as run:
        if is_available:
            with pytest.raises(SystemExit) as exit_status:
                exec(compile(probe, "install-cpu-asr-probe", "exec"), {})
            assert exit_status.value.code == 0
        else:
            run.side_effect = subprocess.CalledProcessError(1, command)
            with pytest.raises(subprocess.CalledProcessError):
                exec(compile(probe, "install-cpu-asr-probe", "exec"), {})
        run.assert_called_once_with(command, check=True)


def test_cpu_installer_skips_asr_for_native_live_transcripts(tmp_path: Path) -> None:
    config = tmp_path / "interax.toml"
    config.write_text('[llm]\nprovider = "openai_live"\nuse_external_asr = false\n')
    script = Path("scripts/install-cpu.sh").read_text()
    probe = script.split(".venv/bin/python - \"$config\" <<'PY'\n", 1)[1].split("\nPY", 1)[0]
    with patch.object(sys, "argv", ["-", str(config)]), patch("subprocess.run") as run:
        with pytest.raises(SystemExit) as status:
            exec(compile(probe, "install-cpu-asr-probe", "exec"), {})
        assert status.value.code == 0
        run.assert_not_called()


def test_install_scripts_expose_profiles_and_reject_unknown_flags() -> None:
    install_help = subprocess.run(
        ["bash", "scripts/install.sh", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--profile backend" in install_help.stdout
    assert "--profile voice-api" in install_help.stdout
    assert "--profile full" in install_help.stdout

    bad_profile = subprocess.run(
        ["bash", "scripts/install.sh", "--profile", "invalid"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_profile.returncode == 2

    cpu_help = subprocess.run(
        ["bash", "scripts/install-cpu.sh", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--skip-memory" in cpu_help.stdout

    bad_cpu_flag = subprocess.run(
        ["bash", "scripts/install-cpu.sh", "--unknown-flag"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_cpu_flag.returncode == 2


def test_backend_profile_installs_without_node(tmp_path: Path) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy("scripts/install.sh", scripts)
    presets = tmp_path / "config/presets"
    presets.mkdir(parents=True)
    preset = Path("config/presets/backend-a2a.toml")
    shutil.copy(preset, presets)
    for name in ("bash", "dirname", "grep", "env", "cp"):
        executable = shutil.which(name)
        assert executable
        (scripts / name).symlink_to(executable)
    uv = scripts / "uv"
    uv.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        '  --version) echo "uv 0.11.8" ;;\n'
        "  python) echo /mock/python3.12 ;;\n"
        "  venv) exit 0 ;;\n"
        '  sync) echo "$@" > sync-args ;;\n'
        "  *) exit 1 ;;\n"
        "esac\n"
    )
    uv.chmod(0o755)
    subprocess.run(
        ["bash", str(scripts / "install.sh"), "--profile", "backend"],
        env={"PATH": str(scripts)},
        check=True,
    )
    assert (tmp_path / "sync-args").read_text().split("--locked ")[1].strip() == "--extra a2a"
    assert (tmp_path / "interax.toml").read_bytes() == preset.read_bytes()
