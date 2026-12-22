"""Run the Live Lecture voice frontend."""

from interax_live_lecture.config import VoiceConfig
from interax_live_lecture.server import create_app
from interax_voice.__main__ import main

if __name__ == "__main__":
    main(config_type=VoiceConfig, app_factory=create_app)
