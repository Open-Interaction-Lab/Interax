"""Generate a shared Interax deployment file with Python 3.10+ and no dependencies."""

from __future__ import annotations

import argparse
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory


def environment_name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise argparse.ArgumentTypeError("expected an environment variable name, never a key")
    return value


def render(args: argparse.Namespace) -> str:
    sections = [
        f'''default_provider = "deepseek"

[providers.deepseek]
api_key_env = "{args.deepseek_key_env}"
base_url = "https://api.deepseek.com"
api = "chat_completions"
thinking = "deepseek"
model = "deepseek-flash"

[server]
host = "{args.host}"

[a2a.agents.interax]
url = "http://127.0.0.1:8766"'''
    ]
    if args.preset == "openai-live":
        sections.append(f'''[llm]
provider = "openai_live"
api_key_env = "{args.openai_key_env}"
backend_agent = "interax"
use_external_asr = false''')
        # Lecture narration sends scripted speech directly to TTS, outside the Live session.
        if args.live_lecture:
            sections.append(f'''[tts]
provider = "openai"
base_url = "https://api.openai.com/v1"
api_key_env = "{args.openai_key_env}"
model = "gpt-4o-mini-tts"
voice = "alloy"''')
    else:
        sections.append(f'''[llm]
provider = "deepseek"
api_key_env = "{args.deepseek_key_env}"''')
        if args.preset == "cloud-bailian":
            sections.append(f'''[asr]
provider = "bailian"
protocol = "inference"
api_key_env = "{args.bailian_key_env}"
model = "paraformer-realtime-v2"
timeout = 120

[tts]
provider = "bailian"
protocol = "inference"
api_key_env = "{args.bailian_key_env}"
model = "cosyvoice-v3-flash"
voice = "longanyang"
timeout = 60

[turn]
eot = "smartturn"
barge_in = "lexicon"''')
        else:
            sections.append('''[asr]
provider = "qwen_realtime"
url = "http://127.0.0.1:8000/v1/realtime/sessions"

[tts]
provider = "qwen3_tts"
base_url = "http://127.0.0.1:8006"
model = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
voice = "Vivian"

[turn]
eot = "voxturn"
barge_in = "voxturn"
voxturn_url = "http://127.0.0.1:8007"''')

    if args.no_memory:
        sections.append("[memory]\nenabled = false")
    else:
        sections.append(f'''[memory]
enabled = true
api_key_env = "{args.deepseek_key_env}"''')
    if args.no_recording:
        sections.append("[recording]\nenabled = false\nallow_client_override = false")
    if args.live_lecture:
        sections.append('''[lecture]
narration = true
courses = [{ id = "cs1501", title = "C++ Programming" }]
clips = "examples/live-lecture/skills/live-lecture/clips"''')
    return "\n\n".join(sections) + "\n"


def validate(path: Path, required: bool) -> None:
    try:
        from interax_work.config import load_config as load_work
    except ModuleNotFoundError as exc:
        if required:
            raise ValueError(f"Work validation needs {exc.name}. Use the installed .venv.") from exc
    else:
        load_work(path)

    try:
        from interax_voice.config import load_config as load_voice
    except ModuleNotFoundError as exc:
        if required:
            raise ValueError(
                f"Voice validation needs {exc.name}. Use the installed .venv."
            ) from exc
    else:
        load_voice(path, environ={})


def write_config(args: argparse.Namespace) -> None:
    output: Path = args.output
    if output.is_symlink():
        raise ValueError(f"refusing to replace a symbolic link: {output}")
    if output.exists() and not args.force:
        raise ValueError(f"{output} already exists. Use --force to back it up and replace it.")
    with TemporaryDirectory(dir=output.parent) as directory:
        candidate = Path(directory) / "candidate.toml"
        candidate.write_text(render(args), encoding="utf-8")
        candidate.chmod(0o600)
        validate(candidate, args.validate)
        if args.force and output.exists():
            if not output.is_file():
                raise ValueError(f"expected a regular file: {output}")
            backup = output.with_name(f"{output.name}.bak.{datetime.now():%Y%m%d-%H%M%S}")
            previous = Path(directory) / "previous.toml"
            shutil.copyfile(output, previous)
            previous.chmod(0o600)
            # Exclusive creation protects an earlier backup made in the same second.
            os.link(previous, backup)
            print(f"Backed up {output} to {backup}")
            candidate.replace(output)
        else:
            os.link(candidate, output)
    print(f"Wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--preset", choices=("cloud-bailian", "openai-live", "local-gpu"), required=True
    )
    parser.add_argument(
        "--live-lecture", action="store_true", help="include the bundled CS1501 course"
    )
    parser.add_argument("--host", choices=("127.0.0.1", "0.0.0.0"), default="127.0.0.1")
    parser.add_argument(
        "--no-recording",
        action="store_true",
        help="disable session recording even for clients that opt in",
    )
    parser.add_argument("--no-memory", action="store_true", help="disable VoiceMem")
    parser.add_argument("--deepseek-key-env", type=environment_name, default="DEEPSEEK_API_KEY")
    parser.add_argument("--bailian-key-env", type=environment_name, default="DASHSCOPE_API_KEY")
    parser.add_argument("--openai-key-env", type=environment_name, default="OPENAI_API_KEY")
    parser.add_argument("--output", type=Path, default=Path("interax.toml"))
    parser.add_argument("--force", action="store_true", help="back up and replace an existing file")
    parser.add_argument(
        "--validate",
        action="store_true",
        help="require both Work and Voice parsers (otherwise validate when installed)",
    )
    args = parser.parse_args()
    try:
        write_config(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
