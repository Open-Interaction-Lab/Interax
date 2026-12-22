from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

SCRIPTS = {
    "asr": "start-asr.sh",
    "tts": "start-tts.sh",
    "voxturn": "start-voxturn.sh",
}
MODEL_REVISIONS = {
    "Qwen/Qwen3-ASR-1.7B": "7278e1e70fe206f11671096ffdd38061171dd6e5",
    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice": "0c0e3051f131929182e2c023b9537f8b1c68adfe",
    "Qwen/Qwen3-ASR-0.6B-hf": "7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c",
    "AustinXiao/voxturn": "fe3d4a319c4e74279544188bd0e8292325852dbc",
}


def make_checkout(tmp_path: Path, service: str) -> tuple[Path, dict[str, str]]:
    checkout = tmp_path / "checkout"
    scripts = checkout / "scripts" / "model-services"
    serving = checkout / "src" / "omni_serving"
    scripts.mkdir(parents=True)
    serving.mkdir(parents=True)
    script = scripts / SCRIPTS[service]
    source_scripts = Path(__file__).parents[2] / "scripts" / "model-services"
    shutil.copy(source_scripts / SCRIPTS[service], script)
    models = scripts / "omni-serving"
    models.mkdir()
    shutil.copy(source_scripts / "omni-serving" / "models.sh", models)
    (models / "env.sh").write_text("")
    fake_python = tmp_path / "fake-python"
    # The launcher stops the background ASR process as soon as the SSE process exits.
    fake_python.write_text(
        """#!/bin/bash
echo "fake python: $* HF_HUB_OFFLINE=$HF_HUB_OFFLINE"
case "${1##*/}" in
    asr.py) touch "$HF_HOME/asr-started" ;;
    asr_sse.py)
        for attempt in {1..500}; do
            if [[ -f "$HF_HOME/asr-started" ]]; then
                rm "$HF_HOME/asr-started"
                exit 0
            fi
            sleep 0.01
        done
        echo "Timed out waiting for the ASR command" >&2
        exit 1 ;;
esac
"""
    )
    fake_python.chmod(0o755)
    env = {key: value for key, value in os.environ.items() if key != "OMNI_LOG_DIR"}
    env["OMNI_PYTHON"] = str(fake_python)
    env["HF_HOME"] = str(tmp_path / "checkpoints")
    for repository, revision in MODEL_REVISIONS.items():
        repo_key = repository.replace("/", "--")
        (Path(env["HF_HOME"]) / "hub" / f"models--{repo_key}" / "snapshots" / revision).mkdir(
            parents=True
        )
    (Path(env["HF_HOME"]) / f".interax-{service}-ready").touch()
    return script, env


def run_script(script: Path, env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(script), *args], env=env, capture_output=True, text=True, timeout=30
    )


def test_each_gpu_launcher_prints_its_service_command(tmp_path: Path) -> None:
    expected = {
        "asr": ("--enable-realtime", "--port 8000", "OMNI_ASR_BACKEND_PORT"),
        "tts": ("--model-path", "--port 8006", "OMNI_TTS_PORT"),
        "voxturn": ("voxturn_server.py", "--port 8007", "OMNI_VOXTURN_PORT"),
    }
    for service, (command_part, port_part, port_variable) in expected.items():
        script, env = make_checkout(tmp_path / service, service)
        env[port_variable] = port_part.split()[-1]
        result = run_script(script, env, "0")
        assert result.returncode == 0, result.stderr
        assert command_part in result.stdout and port_part in result.stdout
        if service == "tts":
            snapshot = (
                Path(env["HF_HOME"])
                / "hub"
                / "models--Qwen--Qwen3-TTS-12Hz-1.7B-CustomVoice"
                / "snapshots"
                / MODEL_REVISIONS["Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"]
            )
            assert str(snapshot) in result.stdout
            assert "-m sglang_omni.cli serve" in result.stdout
            assert "qwen3_tts_customvoice.yaml" in result.stdout
        repository, revision = {
            "asr": ("Qwen/Qwen3-ASR-1.7B", MODEL_REVISIONS["Qwen/Qwen3-ASR-1.7B"]),
            "tts": (
                "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                MODEL_REVISIONS["Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"],
            ),
            "voxturn": (
                "Qwen/Qwen3-ASR-0.6B-hf",
                MODEL_REVISIONS["Qwen/Qwen3-ASR-0.6B-hf"],
            ),
        }[service]
        repo_key = repository.replace("/", "--")
        main_ref = Path(env["HF_HOME"]) / "hub" / f"models--{repo_key}" / "refs" / "main"
        assert main_ref.read_text() == f"{revision}\n"
        if service == "voxturn":
            voxturn_ref = (
                Path(env["HF_HOME"]) / "hub" / "models--AustinXiao--voxturn" / "refs" / "main"
            )
            assert voxturn_ref.read_text() == f"{MODEL_REVISIONS['AustinXiao/voxturn']}\n"
        if service == "voxturn":
            assert "HF_HUB_OFFLINE=1" in result.stdout


def test_partial_snapshot_is_downloaded_before_startup(tmp_path: Path) -> None:
    script, env = make_checkout(tmp_path, "asr")
    (Path(env["HF_HOME"]) / ".interax-asr-ready").unlink()
    installer = script.parents[1] / "install-gpu.sh"
    installer.write_text('#!/bin/sh\necho "download $1"\ntouch "$HF_HOME/.interax-$1-ready"\n')
    installer.chmod(0o755)

    first = run_script(script, env, "0")
    assert first.returncode == 0, first.stderr
    assert "download asr" in first.stdout
    second = run_script(script, env, "0")
    assert second.returncode == 0, second.stderr
    assert "download asr" not in second.stdout


def test_gpu_environment_uses_repository_root(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    environment = checkout / "scripts" / "model-services" / "omni-serving"
    environment.mkdir(parents=True)
    script = environment / "env.sh"
    shutil.copy(
        Path(__file__).parents[2] / "scripts" / "model-services" / "omni-serving" / "env.sh",
        script,
    )

    prefix = checkout / ".venv-omni"
    site_packages = prefix / "lib" / "python3.12" / "site-packages"
    cuda_runtime = site_packages / "nvidia" / "cu13"
    (cuda_runtime / "lib").mkdir(parents=True)
    (cuda_runtime / "lib" / "libcudart.so.13").touch()
    python = prefix / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(f"#!/bin/sh\nprintf '%s\\n%s\\n' '{prefix}' '{site_packages}'\n")
    python.chmod(0o755)

    result = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1" 0; printf "%s\\n%s\\n" "$omni_root" "$CUDA_HOME"',
            "--",
            str(script),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 0, result.stderr
    assert f"{checkout}\n{prefix}/cuda-home\n" == result.stdout


def test_voxturn_server_and_installer_use_the_same_revision() -> None:
    root = Path(__file__).parents[2]
    server = (root / "src" / "omni_serving" / "voxturn_server.py").read_text()
    installer = (root / "scripts" / "install-gpu.sh").read_text()
    revision = next(
        line.split('"')[1] for line in server.splitlines() if line.startswith("MODEL_REVISION = ")
    )

    assert f'revision="{revision}"' in installer


def test_tts_config_uses_installed_huggingface_snapshot() -> None:
    root = Path(__file__).parents[2]
    config = (root / "src" / "omni_serving" / "configs" / "qwen3_tts_customvoice.yaml").read_text()
    installer = (root / "scripts" / "install-gpu.sh").read_text()
    repo = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    revision = "0c0e3051f131929182e2c023b9537f8b1c68adfe"

    assert f"model_path: {repo}" in config
    assert f"download_model {repo} " in installer
    assert revision in installer


def test_tts_launcher_downloads_missing_customvoice_snapshot(tmp_path: Path) -> None:
    script, env = make_checkout(tmp_path, "tts")
    hub = Path(env["HF_HOME"]) / "hub"
    customvoice = hub / "models--Qwen--Qwen3-TTS-12Hz-1.7B-CustomVoice"
    (customvoice / "snapshots" / MODEL_REVISIONS["Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"]).rmdir()
    (customvoice / "snapshots" / "other-revision").mkdir()
    installer = script.parents[1] / "install-gpu.sh"
    installer.write_text('#!/bin/sh\necho "download $1 CustomVoice"\n')
    installer.chmod(0o755)

    launcher = script.parents[1] / script.name
    shutil.copy(Path(__file__).parents[2] / "scripts" / script.name, launcher)
    env["OMNI_TTS_PORT"] = "18006"
    result = run_script(launcher, env, "2")

    assert result.returncode == 0, result.stderr
    assert "download tts CustomVoice" in result.stdout
    assert "Starting TTS CustomVoice on GPU 2" in result.stdout
    assert "--port 18006" in result.stdout
    assert "qwen3_tts_customvoice.yaml" in result.stdout
