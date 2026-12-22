"""Tool factories selected by Skill contracts."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import requests
from pydantic import BaseModel, ConfigDict, Field

from .logger import logger
from .run_context import RunContextWrapper
from .tool import function_tool
from .web_tools import (
    WebToolRuntime,
    deepseek_web_fetch_tool,
    deepseek_web_search_tool,
    fetch_web_page,
    search_web,
)
from .workspace import TaskContext

_WEATHER_CODES = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    61: "light rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "light snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "light rain showers",
    81: "moderate rain showers",
    82: "heavy rain showers",
    95: "thunderstorm",
    96: "thunderstorm with light hail",
    99: "thunderstorm with heavy hail",
}


_RESEARCH_LANGUAGES = {"auto", "zh", "en"}


def _research_language(query: str, language: str) -> Literal["zh", "en"]:
    if language == "auto":
        return "zh" if re.search(r"[\u3400-\u9fff]", query) else "en"
    if language not in _RESEARCH_LANGUAGES:
        raise ValueError("Research language uses auto, zh, or en")
    return language  # type: ignore[return-value]


def _tavily_research(query: str, language: Literal["zh", "en"]) -> dict[str, Any]:
    key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not key:
        raise ValueError("Tavily research requires TAVILY_API_KEY")
    response = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": key,
            "query": query,
            "search_depth": "basic",
            "include_answer": True,
            "max_results": 3,
        },
        timeout=(3.05, 10),
    )
    response.raise_for_status()
    payload = response.json()
    results = payload.get("results", [])
    notes = []
    sources = []
    for entry in results[:3]:
        if not isinstance(entry, dict) or not isinstance(entry.get("url"), str):
            continue
        title = str(entry.get("title") or entry["url"]).strip()[:160]
        content = " ".join(str(entry.get("content") or "").split())[:1200]
        if not content:
            continue
        notes.append({"title": title, "extract": content})
        sources.append({"title": title, "url": entry["url"]})
    answer = " ".join(str(payload.get("answer") or "").split())[:1600]
    return {
        "query": query,
        "language": language,
        "provider": "Tavily",
        "summary": answer or (notes[0]["extract"] if notes else ""),
        "notes": notes,
        "sources": sources,
    }


def _wikipedia_research(query: str, language: Literal["zh", "en"]) -> dict[str, Any]:
    response = requests.get(
        f"https://{language}.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": 3,
            "prop": "extracts|pageimages",
            "exintro": 1,
            "explaintext": 1,
            "piprop": "thumbnail",
            "pithumbsize": 960,
            "format": "json",
            "utf8": 1,
        },
        headers={"User-Agent": "InteraxVideoResearch/1.0"},
        timeout=(3.05, 10),
    )
    response.raise_for_status()
    payload = response.json()
    pages = payload.get("query", {}).get("pages", {})
    if not isinstance(pages, dict):
        raise RuntimeError("Wikipedia research returned an invalid page set")
    entries = sorted(
        (entry for entry in pages.values() if isinstance(entry, dict)),
        key=lambda entry: int(entry.get("index", 0)),
    )
    notes = []
    sources = []
    for entry in entries[:3]:
        title = str(entry.get("title") or "").strip()
        extract = " ".join(str(entry.get("extract") or "").split())
        if not title or not extract:
            continue
        url = (
            f"https://{language}.wikipedia.org/wiki/{requests.utils.quote(title.replace(' ', '_'))}"
        )
        note: dict[str, Any] = {"title": title, "extract": extract[:1600], "url": url}
        thumbnail = entry.get("thumbnail")
        if isinstance(thumbnail, dict) and isinstance(thumbnail.get("source"), str):
            note["image"] = thumbnail["source"]
        notes.append(note)
        sources.append({"title": title, "url": url})
    if not notes:
        raise RuntimeError(f"No research notes found for: {query}")
    return {
        "query": query,
        "language": language,
        "provider": "Wikipedia",
        "summary": notes[0]["extract"][:1600],
        "notes": notes,
        "sources": sources,
    }


def _deepseek_research(
    runtime: WebToolRuntime,
    query: str,
    language: Literal["zh", "en"],
) -> dict[str, Any]:
    source_suffix = (
        "官方 文档 权威来源" if language == "zh" else "official documentation primary source"
    )
    normalized = query.casefold()
    has_source_intent = any(marker in normalized for marker in ("官方", "文档", "公告", "手册"))
    has_source_intent = has_source_intent or bool(
        re.search(
            r"\b(?:api|docs?|documentation|official|reference|changelog|release notes)\b",
            normalized,
            re.IGNORECASE,
        )
    )
    queries = [f"{query} {source_suffix}", query] if has_source_intent else [query]

    def run_search(search_query: str) -> dict[str, Any]:
        try:
            return search_web(
                runtime,
                search_query,
                count=6,
                need_content=True,
                ori_question=query,
            )
        except (requests.RequestException, RuntimeError, TypeError, ValueError):
            return {"results": []}

    with ThreadPoolExecutor(max_workers=len(queries)) as executor:
        batches = list(executor.map(run_search, queries))
    ranked_entries: list[tuple[int, dict[str, Any]]] = []
    seen_urls: set[str] = set()
    for query_index, batch in enumerate(batches):
        results = batch.get("results")
        if not isinstance(results, list):
            continue
        for entry in results:
            if not isinstance(entry, dict) or not entry.get("url"):
                continue
            url = str(entry["url"])
            if url in seen_urls:
                continue
            seen_urls.add(url)
            ranked_entries.append((query_index, entry))
    entries = [
        entry
        for _, entry in sorted(
            ranked_entries,
            key=lambda ranked: (
                float(ranked[1].get("rerank_score") or 0),
                float(ranked[1].get("authority") or -1),
                -ranked[0],
            ),
            reverse=True,
        )
    ]
    if not entries:
        raise RuntimeError(f"No usable search results found for: {query}")

    fetched: dict[str, dict[str, Any]] = {}

    def fetch_entry(url: str) -> tuple[str, dict[str, Any] | None]:
        try:
            return url, fetch_web_page(runtime, url, max_chars=12000)
        except (RuntimeError, ValueError, TypeError):
            return url, None

    fetch_urls = [
        str(entry["url"]) for entry in entries[:2] if not str(entry.get("content") or "").strip()
    ]
    if fetch_urls:
        with ThreadPoolExecutor(max_workers=min(2, len(fetch_urls))) as executor:
            for url, page in executor.map(fetch_entry, fetch_urls):
                if page is not None:
                    fetched[url] = page

    notes: list[dict[str, Any]] = []
    sources: list[dict[str, str]] = []
    for entry in entries[:3]:
        title = str(entry.get("title") or entry["url"]).strip()[:160]
        url = str(entry["url"])
        page = fetched.get(url)
        extract = " ".join(
            str(
                (page or {}).get("content")
                or entry.get("content")
                or entry.get("summary")
                or entry.get("snippet")
                or ""
            ).split()
        )[:4000]
        if not extract:
            continue
        note: dict[str, Any] = {"title": title, "extract": extract, "url": url}
        if entry.get("date"):
            note["date"] = str(entry["date"])
        if entry.get("authority") is not None:
            note["authority"] = entry["authority"]
        if entry.get("rerank_score") is not None:
            note["rerank_score"] = entry["rerank_score"]
        if page is not None and page.get("title"):
            note["fetched_title"] = str(page["title"])
        notes.append(note)
        sources.append({"title": title, "url": url})
    if not notes:
        raise RuntimeError(f"No research notes found for: {query}")

    provider = "DeepSeek Search + Fetch" if fetched else "DeepSeek Search"
    summary = str(entries[0].get("summary") or entries[0].get("snippet") or notes[0]["extract"])
    return {
        "query": query,
        "language": language,
        "provider": provider,
        "summary": " ".join(summary.split())[:1600],
        "notes": notes,
        "sources": sources,
    }


def fetch_research_topic(
    query: str,
    language: Literal["auto", "zh", "en"] = "auto",
    *,
    web_runtime: WebToolRuntime | None = None,
) -> str:
    """Return compact source-grounded research notes for a broad factual topic."""
    normalized = " ".join(query.split())
    if not normalized:
        raise ValueError("Research query requires text")
    if len(normalized) > 300:
        raise ValueError("Research query must stay within 300 characters")
    selected_language = _research_language(normalized, language)
    errors: list[str] = []

    runtime = web_runtime
    deepseek_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if runtime is None and deepseek_key:
        runtime = WebToolRuntime(
            api_key=deepseek_key,
            base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        )
    if runtime is not None:
        try:
            return json.dumps(
                _deepseek_research(runtime, normalized, selected_language),
                ensure_ascii=False,
            )
        except (requests.RequestException, RuntimeError, TypeError, ValueError) as error:
            errors.append(f"DeepSeek: {error}")

    if os.environ.get("TAVILY_API_KEY", "").strip():
        try:
            return json.dumps(_tavily_research(normalized, selected_language), ensure_ascii=False)
        except (requests.RequestException, RuntimeError, TypeError, ValueError) as error:
            errors.append(f"Tavily: {error}")
    try:
        result = _wikipedia_research(normalized, selected_language)
    except (requests.RequestException, RuntimeError, TypeError, ValueError) as error:
        errors.append(f"Wikipedia: {error}")
        raise RuntimeError("Research provider unavailable: " + "; ".join(errors)) from error
    return json.dumps(result, ensure_ascii=False)


@function_tool(name_override="research_topic", failure_error_function=None)
def research_topic_tool(query: str, language: Literal["auto", "zh", "en"] = "auto") -> str:
    """Research a broad factual topic and return a summary, source titles, and URLs."""
    return fetch_research_topic(query, language)


def fetch_weather(city: str, units: Literal["metric", "imperial"]) -> str:
    """Return current weather for a city using Open-Meteo's public weather APIs."""
    location_name = city.strip()
    if not location_name:
        raise ValueError("City requires a name")

    try:
        geocoding_response = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": location_name, "count": 1, "language": "en", "format": "json"},
            timeout=(3.05, 10),
        )
        geocoding_response.raise_for_status()
        geocoding = geocoding_response.json()
    except requests.RequestException as error:
        raise RuntimeError("Weather location lookup failed") from error
    except (AttributeError, TypeError, ValueError) as error:
        raise RuntimeError("Weather location provider returned an invalid response") from error

    locations = geocoding.get("results", [])
    if not locations:
        raise ValueError(f"No matching city found: {location_name}")

    location = locations[0]
    try:
        temperature_unit = "fahrenheit" if units == "imperial" else "celsius"
        wind_speed_unit = "mph" if units == "imperial" else "kmh"
        forecast_response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": location["latitude"],
                "longitude": location["longitude"],
                "current": (
                    "temperature_2m,relative_humidity_2m,apparent_temperature,"
                    "is_day,precipitation,weather_code,wind_speed_10m"
                ),
                "temperature_unit": temperature_unit,
                "wind_speed_unit": wind_speed_unit,
                "timezone": "auto",
            },
            timeout=(3.05, 10),
        )
        forecast_response.raise_for_status()
        current = forecast_response.json()["current"]
        result = {
            "city": location["name"],
            "region": location.get("admin1"),
            "country": location.get("country"),
            "observed_at": current["time"],
            "temperature": current["temperature_2m"],
            "apparent_temperature": current["apparent_temperature"],
            "temperature_unit": "°F" if units == "imperial" else "°C",
            "conditions": _WEATHER_CODES.get(current["weather_code"], "unknown conditions"),
            "relative_humidity": current["relative_humidity_2m"],
            "precipitation": current["precipitation"],
            "wind_speed": current["wind_speed_10m"],
            "wind_speed_unit": "mph" if units == "imperial" else "km/h",
            "is_day": bool(current["is_day"]),
            "source": "Open-Meteo",
        }
    except requests.RequestException as error:
        raise RuntimeError("Weather forecast request failed") from error
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise RuntimeError("Weather forecast provider returned an invalid response") from error
    return json.dumps(result, ensure_ascii=False)


@function_tool
def weather(city: str, units: Literal["metric", "imperial"] = "metric") -> str:
    """Return current weather for a city using Open-Meteo's public weather APIs."""
    return fetch_weather(city, units)


class _VideoSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: int = Field(gt=0)
    duration_seconds: float = Field(gt=0)
    max_duration_seconds: float = Field(gt=0)


def render_remotion_video(
    workspace_root: Path,
    scene: str,
    duration_seconds: float | None = None,
    *,
    project_root: Path | None = None,
) -> str:
    """Render a Remotion composition and return its Renderboard asset URL."""
    if not scene.strip():
        raise ValueError("Scene description requires text")
    root = workspace_root.resolve()
    interax_root = root / ".interax"
    assets_root = root / "renderboard" / "assets"
    interax_root.mkdir(parents=True, exist_ok=True)
    assets_root.mkdir(parents=True, exist_ok=True)
    configured_root = os.environ.get("INTERAX_REMOTION_PROJECT")
    if configured_root:
        project_root = Path(configured_root).resolve()
    elif project_root is None:
        packaged = Path(__file__).parent / "skills_builtin" / "animation" / "remotion"
        project_root = (
            packaged
            if packaged.is_dir()
            else Path(__file__).parents[2] / "skills/animation/remotion"
        )
    if (
        not (project_root / "package.json").is_file()
        or not (project_root / "src" / "index.tsx").is_file()
    ):
        raise FileNotFoundError(f"Remotion project files are missing from {project_root}")
    settings = _VideoSettings.model_validate_json(
        (project_root / "render.json").read_text(encoding="utf-8")
    )
    duration_seconds = settings.duration_seconds if duration_seconds is None else duration_seconds
    if not 0 < duration_seconds <= settings.max_duration_seconds:
        raise ValueError(
            f"Remotion duration must be between 0 and {settings.max_duration_seconds:g} seconds"
        )
    frame_count = round(duration_seconds * settings.fps)
    if frame_count < 1:
        raise ValueError("Remotion duration requires at least one frame")
    identity = uuid.uuid4().hex
    output_temp = assets_root / f".rendering-{identity}.mp4"
    output_path = assets_root / f"teaching-{identity}.mp4"

    try:
        with tempfile.TemporaryDirectory(prefix="remotion-", dir=interax_root) as temporary:
            props_path = Path(temporary) / "props.json"
            props_path.write_text(
                json.dumps({"scene": scene}, ensure_ascii=False), encoding="utf-8"
            )
            result = subprocess.run(
                [
                    "npm",
                    "exec",
                    "--offline",
                    "--",
                    "remotion",
                    "render",
                    "src/index.tsx",
                    "InteraxScene",
                    str(output_temp),
                    f"--props={props_path}",
                    f"--frames=0-{frame_count - 1}",
                ],
                cwd=project_root,
                capture_output=True,
                check=False,
                text=True,
                timeout=300,
            )
        if result.returncode != 0:
            message = (result.stderr or result.stdout).strip()[-4000:]
            raise RuntimeError(f"Remotion rendering failed: {message}")
        if not output_temp.is_file() or output_temp.stat().st_size == 0:
            raise RuntimeError("Remotion completed without producing a video file")
        os.replace(output_temp, output_path)
    finally:
        output_temp.unlink(missing_ok=True)

    return json.dumps(
        {
            "asset_url": f"../assets/{output_path.name}",
            "duration_seconds": duration_seconds,
            "fps": settings.fps,
            "width": settings.width,
            "height": settings.height,
        },
        ensure_ascii=False,
    )


def _remotion_render_tool(project_root: Path | None = None) -> Any:
    @function_tool(failure_error_function=None)
    async def remotion_render(
        context: RunContextWrapper[TaskContext],
        scene: str,
        duration_seconds: float | None = None,
    ) -> str:
        """Render a teaching animation and return its URL for a Renderboard video element."""
        result = await context.context.run_file_operation(
            lambda: render_remotion_video(
                context.context.session.root,
                scene,
                duration_seconds,
                project_root=project_root,
            )
        )
        if getattr(context.context, "ephemeral", False):
            import base64

            metadata = json.loads(result)
            name = metadata["asset_url"].rsplit("/", 1)[-1]
            path = context.context.session.root / "renderboard" / "assets" / name
            encoded = await context.context.run_file_operation(
                lambda: base64.b64encode(path.read_bytes()).decode("ascii")
            )
            metadata["asset_url"] = f"data:video/mp4;base64,{encoded}"
            return json.dumps(metadata)
        return result

    return remotion_render


def external_tools(
    names: set[str],
    *,
    skill_root: Path | None = None,
    web_runtime: WebToolRuntime | None = None,
    chat_completions: bool = False,
) -> list[Any]:
    tools: list[Any] = []
    if web_runtime is not None and "web_search" in names:
        tools.append(deepseek_web_search_tool(web_runtime))
    elif "web_search" in names and not chat_completions:
        from .tool import WebSearchTool

        tools.append(WebSearchTool())
    elif "web_search" in names:
        logger.warning(
            "web_search requires a DeepSeek web runtime under Chat Completions; "
            "the declared tool is unavailable for this provider"
        )
    if web_runtime is not None and "web_fetch" in names:
        tools.append(deepseek_web_fetch_tool(web_runtime))
    elif "web_fetch" in names:
        logger.warning(
            "web_fetch requires a DeepSeek web runtime; the declared tool is unavailable "
            "for this provider"
        )
    if "research_topic" in names:
        if web_runtime is None:
            tools.append(research_topic_tool)
        else:

            @function_tool(name_override="research_topic", failure_error_function=None)
            def configured_research_topic(
                query: str, language: Literal["auto", "zh", "en"] = "auto"
            ) -> str:
                """Research a broad factual topic using current sources and return notes."""
                return fetch_research_topic(query, language, web_runtime=web_runtime)

            tools.append(configured_research_topic)
    if "weather" in names:
        tools.append(weather)
    if "remotion_render" in names:
        tools.append(_remotion_render_tool(skill_root / "remotion" if skill_root else None))
    return tools
