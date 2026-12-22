"""Authentication shared by the hosted ASR, TTS and VoxTurn services."""

import os

INF_API_KEY_ENV = "INF_API_KEY"


def inf_auth_headers() -> dict[str, str]:
    """Return the hosted inference service's bearer authorization header when configured."""
    key = os.environ.get(INF_API_KEY_ENV)
    return {"Authorization": f"Bearer {key}"} if key else {}
