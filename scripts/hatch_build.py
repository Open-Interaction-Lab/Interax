from typing import Any

from hatchling.builders.config import BuilderConfig
from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class VendorBuildHook(BuildHookInterface[BuilderConfig]):
    """Ship the vendored VoiceMem as the top-level package ``voicemem`` in regular wheels.

    Editable installs import it in place through ``dev-mode-dirs`` instead; a forced copy
    in site-packages would shadow the source tree.
    """

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if version == "standard":
            build_data["force_include"]["src/voice_mem/vendor/voicemem"] = "voicemem"
            build_data["force_include"]["licenses/voicemem.LICENSE"] = "voicemem/LICENSE"
