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
