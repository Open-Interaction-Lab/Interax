from __future__ import annotations

import json
from typing import Any

import pytest

from interax_work.tools_extra import fetch_weather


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
