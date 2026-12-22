from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from interax_work.tools_extra import fetch_weather, render_remotion_video


class _WeatherResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self.payload


def test_weather_uses_geocoding_and_live_conditions(monkeypatch: pytest.MonkeyPatch) -> None:
    requests_seen: list[tuple[str, dict[str, Any], Any]] = []
    responses = [
        _WeatherResponse(
            {
                "results": [
                    {
                        "name": "Seattle",
                        "admin1": "Washington",
                        "country": "USA",
                        "latitude": 47.6,
                        "longitude": -122.3,
                    }
                ]
            }
        ),
        _WeatherResponse(
            {
                "current": {
                    "time": "2026-10-18T12:00",
                    "temperature_2m": 58.0,
                    "relative_humidity_2m": 72,
                    "apparent_temperature": 57.0,
                    "is_day": 1,
                    "precipitation": 0.1,
                    "weather_code": 61,
                    "wind_speed_10m": 4.2,
                }
            }
        ),
    ]

    def fake_get(url: str, *, params: dict[str, Any], timeout: Any) -> _WeatherResponse:
        requests_seen.append((url, params, timeout))
        return responses.pop(0)

    monkeypatch.setattr("interax_work.tools_extra.requests.get", fake_get)
    result = json.loads(fetch_weather("Seattle", "imperial"))

    assert result["city"] == "Seattle"
    assert result["temperature"] == 58.0
    assert result["temperature_unit"] == "°F"
    assert result["conditions"] == "light rain"
    assert result["wind_speed_unit"] == "mph"
    assert requests_seen[0][0].endswith("/v1/search")
    assert requests_seen[1][1]["temperature_unit"] == "fahrenheit"
    assert requests_seen[1][1]["wind_speed_unit"] == "mph"


def test_weather_reports_unmatched_city(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_get(*_args: Any, **_kwargs: Any) -> _WeatherResponse:
        return _WeatherResponse({"results": []})

    monkeypatch.setattr("interax_work.tools_extra.requests.get", fake_get)

    with pytest.raises(ValueError, match="No matching city"):
        fetch_weather("Atlantis", "metric")


@pytest.mark.parametrize("custom_settings", [False, True])
def test_remotion_video_is_rendered_to_instance_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, custom_settings: bool
) -> None:
    observed: dict[str, Any] = {}
    project_root = None
    settings = {"width": 1920, "height": 1080, "fps": 30}
    if custom_settings:
        project_root = tmp_path / "video-project"
        shutil.copytree(
            Path(__file__).resolve().parents[1] / "skills/animation/remotion", project_root
        )
        settings = {"width": 960, "height": 1200, "fps": 24}
        (project_root / "render.json").write_text(
            json.dumps({**settings, "duration_seconds": 2, "max_duration_seconds": 20})
        )

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        observed["command"] = command
        props_path = Path(command[9].split("=", 1)[1])
        observed["props"] = json.loads(props_path.read_text(encoding="utf-8"))
        Path(command[8]).write_bytes(b"video-bytes")
        return subprocess.CompletedProcess(command, 0, "rendered", "")

    monkeypatch.setattr("interax_work.tools_extra.subprocess.run", fake_run)
    result = json.loads(
        render_remotion_video(tmp_path, "Explain a parabola", 2, project_root=project_root)
    )

    assert observed["props"] == {"scene": "Explain a parabola"}
    assert f"--frames=0-{settings['fps'] * 2 - 1}" in observed["command"]
    assert all(result[key] == value for key, value in settings.items())
    assert result["duration_seconds"] == 2
    assert result["asset_url"].startswith("../assets/teaching-")
    asset = tmp_path / "renderboard" / "assets" / result["asset_url"].rsplit("/", 1)[1]
    assert asset.read_bytes() == b"video-bytes"
    assert not list(asset.parent.glob(".rendering-*.mp4"))


def test_remotion_render_checks_scene_and_duration(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Scene description"):
        render_remotion_video(tmp_path, "   ")
    with pytest.raises(ValueError, match="between 0 and 120"):
        render_remotion_video(tmp_path, "Explain motion", 121)
