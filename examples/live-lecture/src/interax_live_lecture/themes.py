from __future__ import annotations

import colorsys
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ThemeName = Literal["editorial", "storybook", "blueprint", "studio", "chalkboard"]
ThemePolarity = Literal["light", "dark"]
TypographyStyle = Literal["serif", "sans", "rounded", "mono"]
BriefKind = Literal["figure", "demo", "animate", "canvas"]

THEME_NAMES: tuple[ThemeName, ...] = (
    "editorial",
    "storybook",
    "blueprint",
    "studio",
    "chalkboard",
)
DEFAULT_THEME: ThemeName = "editorial"
STYLE_DEFAULT_THEME: dict[str, ThemeName] = {
    "popular": "storybook",
    "framework": "editorial",
    "theory": "blueprint",
}

FONT_SANS = (
    '"PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", '
    '"Source Han Sans SC", system-ui, sans-serif'
)
FONT_SERIF = (
    '"Songti SC", "STSong", "Noto Serif CJK SC", "Source Han Serif SC", '
    'Georgia, "Times New Roman", serif'
)
FONT_ROUNDED = (
    '"Hiragino Maru Gothic ProN", "PingFang SC", "YouYuan", "Noto Sans CJK SC", '
    "system-ui, sans-serif"
)
FONT_STUDIO = '"Inter", "PingFang SC", "Noto Sans CJK SC", system-ui, sans-serif'
FONT_MONO = (
    '"JetBrains Mono", "Fira Code", "SFMono-Regular", Menlo, Consolas, '
    '"Liberation Mono", ui-monospace, monospace'
)

ANIM_SCALE_VARS: dict[str, str] = {
    "--text-xs": "0.75rem",
    "--text-sm": "0.875rem",
    "--text-base": "clamp(0.95rem, 0.9rem + 0.25vw, 1.0625rem)",
    "--text-lg": "clamp(1.1rem, 1rem + 0.5vw, 1.35rem)",
    "--text-xl": "clamp(1.4rem, 1.15rem + 1vw, 2rem)",
    "--text-2xl": "clamp(1.8rem, 1.3rem + 2vw, 2.75rem)",
    "--text-mono": "clamp(0.9rem, 0.82rem + 0.4vw, 1.05rem)",
    "--space-1": "0.25rem",
    "--space-2": "0.5rem",
    "--space-3": "0.75rem",
    "--space-4": "1rem",
    "--space-5": "1.5rem",
    "--space-6": "2rem",
    "--space-8": "3rem",
    "--duration-fast": "180ms",
    "--duration-normal": "380ms",
    "--duration-slow": "620ms",
    "--ease-out-expo": "cubic-bezier(0.16, 1, 0.3, 1)",
    "--ease-in-out": "cubic-bezier(0.65, 0, 0.35, 1)",
    "--ease-spring": "cubic-bezier(0.34, 1.56, 0.64, 1)",
}

# Ordered so explicit compound phrases such as "深色黑板" resolve before generic "深色".
THEME_ALIASES: tuple[tuple[ThemeName, tuple[str, ...]], ...] = (
    ("chalkboard", ("chalkboard", "blackboard", "chalk", "黑板", "粉笔", "板书", "绿板")),
    (
        "storybook",
        (
            "storybook",
            "picturebook",
            "picture-book",
            "绘本",
            "童话",
            "卡通",
            "科普",
            "趣味",
            "明快",
        ),
    ),
    ("blueprint", ("blueprint", "drafting", "蓝图", "工程", "实验", "网格", "图纸", "坐标")),
    (
        "editorial",
        (
            "editorial",
            "magazine",
            "journal",
            "academic",
            "warm-paper",
            "杂志",
            "暖纸",
            "学术",
            "人文",
            "书卷",
            "通识",
        ),
    ),
    (
        "studio",
        (
            "studio",
            "geek",
            "cyber",
            "terminal",
            "tech",
            "dark",
            "极客",
            "科技",
            "深空",
            "深色",
            "暗黑",
            "暗色",
        ),
    ),
)


_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")

_MODE_ALIASES: tuple[tuple[ThemePolarity, tuple[str, ...]], ...] = (
    ("dark", ("dark", "night", "noir", "obsidian", "暗", "深", "夜", "黑")),
    ("light", ("light", "bright", "day", "paper", "ivory", "浅", "亮", "明", "白", "纸")),
)
_TYPOGRAPHY_ALIASES: tuple[tuple[TypographyStyle, tuple[str, ...]], ...] = (
    ("serif", ("serif", "editorial", "book", "song", "衬线", "宋体", "书卷", "古籍")),
    ("rounded", ("rounded", "round", "playful", "comic", "圆体", "圆润", "童趣", "绘本")),
    ("mono", ("mono", "monospace", "code", "terminal", "等宽", "代码", "终端")),
    ("sans", ("sans", "sans-serif", "grotesk", "modern", "无衬线", "黑体", "现代")),
)

_DEFAULT_LIGHT_HEX = {
    "bg": "#f7f5f0",
    "surface": "#ffffff",
    "ink": "#1c222d",
    "muted": "#525c6c",
    "accent": "#2557b8",
}
_DEFAULT_DARK_HEX = {
    "bg": "#0e1420",
    "surface": "#162033",
    "ink": "#eef3fb",
    "muted": "#9aa8bf",
    "accent": "#38bdf8",
}

_MOTIF_GRID_WORDS = (
    "grid",
    "blueprint",
    "draft",
    "mesh",
    "网格",
    "图纸",
    "蓝图",
    "等高线",
)
_MOTIF_DOTS_WORDS = (
    "dot",
    "star",
    "cosmos",
    "constellation",
    "bubble",
    "ocean",
    "aqua",
    "marine",
    "coral",
    "water",
    "biolum",
    "spark",
    "星",
    "泡",
    "点阵",
    "海洋",
    "深海",
    "水彩",
    "波纹",
    "荧光",
    "微粒",
    "宇宙",
)
_MOTIF_PAPER_WORDS = (
    "paper",
    "scroll",
    "parchment",
    "linen",
    "ink",
    "print",
    "news",
    "vintage",
    "dunhuang",
    "silk",
    "宣纸",
    "卷轴",
    "羊皮",
    "书页",
    "古卷",
    "报刊",
    "敦煌",
    "朱砂",
    "木版",
    "手稿",
)


def _clean_text(value: object, max_length: int) -> str:
    if value is None:
        return ""
    cleaned = _CONTROL_CHARS_RE.sub(" ", str(value))
    return " ".join(cleaned.split())[:max_length]


def normalize_hex(value: object) -> str | None:
    """Validate and normalize a #rgb or #rrggbb hex color to lowercase #rrggbb, else None."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not _HEX_COLOR_RE.fullmatch(cleaned):
        return None
    if len(cleaned) == 4:
        r, g, b = cleaned[1], cleaned[2], cleaned[3]
        return f"#{r}{r}{g}{g}{b}{b}".lower()
    return cleaned.lower()


def _normalize_mode(value: object) -> ThemePolarity | None:
    if value is None:
        return None
    written = str(value).strip().casefold()
    if not written:
        return None
    if written in ("light", "dark"):
        return cast("ThemePolarity", written)
    for polarity, aliases in _MODE_ALIASES:
        if any(alias in written for alias in aliases):
            return polarity
    return None


def _normalize_typography(value: object) -> TypographyStyle:
    if value is None:
        return "sans"
    written = str(value).strip().casefold()
    if written in ("serif", "sans", "rounded", "mono"):
        return cast("TypographyStyle", written)
    for style, aliases in _TYPOGRAPHY_ALIASES:
        if any(alias in written for alias in aliases):
            return style
    return "sans"


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    raw = hex_color.lstrip("#")
    return int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    clamped = (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)))
    return f"#{clamped[0]:02x}{clamped[1]:02x}{clamped[2]:02x}"


def _rgba(hex_color: str, alpha: float) -> str:
    r, g, b = _hex_to_rgb(hex_color)
    return f"rgba({r}, {g}, {b}, {alpha:.2f})"


def relative_luminance(hex_color: str) -> float:
    """Compute WCAG 2.1 relative luminance for a validated #rrggbb hex color."""
    r, g, b = _hex_to_rgb(hex_color)
    channels = []
    for channel in (r, g, b):
        v = channel / 255.0
        channels.append(v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def contrast_ratio(fg: str, bg: str) -> float:
    """Compute WCAG 2.1 contrast ratio between two validated #rrggbb hex colors."""
    l1, l2 = relative_luminance(fg), relative_luminance(bg)
    return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)


def _mix_hex(first: str, second: str, weight: float) -> str:
    w = max(0.0, min(1.0, weight))
    r1, g1, b1 = _hex_to_rgb(first)
    r2, g2, b2 = _hex_to_rgb(second)
    return _rgb_to_hex(
        round(r1 * (1.0 - w) + r2 * w),
        round(g1 * (1.0 - w) + g2 * w),
        round(b1 * (1.0 - w) + b2 * w),
    )


def _hex_from_hls(hue: float, lightness: float, saturation: float) -> str:
    r, g, b = colorsys.hls_to_rgb(
        hue % 1.0,
        max(0.0, min(1.0, lightness)),
        max(0.0, min(1.0, saturation)),
    )
    return _rgb_to_hex(round(r * 255), round(g * 255), round(b * 255))


def _rotate_hue(hex_color: str, degrees: float) -> str:
    r, g, b = _hex_to_rgb(hex_color)
    h, lum, s = colorsys.rgb_to_hls(r / 255.0, g / 255.0, b / 255.0)
    return _hex_from_hls((h + degrees / 360.0) % 1.0, lum, max(s, 0.45))


def _fit_surface_luminance(
    hex_color: str,
    *,
    mode: ThemePolarity,
    min_lum: float,
    max_lum: float,
    target_lum: float,
    max_saturation: float,
) -> str:
    current_lum = relative_luminance(hex_color)
    if min_lum <= current_lum <= max_lum:
        return hex_color
    r, g, b = _hex_to_rgb(hex_color)
    h, _, s = colorsys.rgb_to_hls(r / 255.0, g / 255.0, b / 255.0)
    capped_s = min(s, max_saturation)
    low, high = 0.0, 1.0
    for _ in range(18):
        mid = (low + high) / 2.0
        cand = _hex_from_hls(h, mid, capped_s)
        if relative_luminance(cand) < target_lum:
            low = mid
        else:
            high = mid
    chosen = _hex_from_hls(h, high if mode == "light" else low, capped_s)
    return chosen


def _ensure_contrast(
    fg: str,
    surfaces: Sequence[str],
    min_ratio: float,
    *,
    target: Literal["darker", "lighter"],
) -> str:
    if all(contrast_ratio(fg, surface) >= min_ratio for surface in surfaces):
        return fg
    goal = min_ratio + 0.15
    surface_lums = [relative_luminance(surface) for surface in surfaces]
    r, g, b = _hex_to_rgb(fg)
    h, l0, s = colorsys.rgb_to_hls(r / 255.0, g / 255.0, b / 255.0)
    if target == "darker":
        min_surface_lum = min(surface_lums)
        low, high = 0.0, l0
        for _ in range(18):
            mid = (low + high) / 2.0
            cand = _hex_from_hls(h, mid, s)
            if relative_luminance(cand) < min_surface_lum and all(
                contrast_ratio(cand, surface) >= goal for surface in surfaces
            ):
                low = mid
            else:
                high = mid
        result = _hex_from_hls(h, low, s)
        if all(contrast_ratio(result, surface) >= min_ratio for surface in surfaces):
            return result
        return "#000000"
    max_surface_lum = max(surface_lums)
    low, high = l0, 1.0
    for _ in range(18):
        mid = (low + high) / 2.0
        cand = _hex_from_hls(h, mid, s)
        if relative_luminance(cand) > max_surface_lum and all(
            contrast_ratio(cand, surface) >= goal for surface in surfaces
        ):
            high = mid
        else:
            low = mid
    result = _hex_from_hls(h, high, s)
    if all(contrast_ratio(result, surface) >= min_ratio for surface in surfaces):
        return result
    return "#ffffff"


def _best_on_color(background: str) -> str:
    white_cr = contrast_ratio("#ffffff", background)
    dark_ink = "#0b1117"
    dark_cr = contrast_ratio(dark_ink, background)
    if white_cr >= dark_cr and white_cr >= 4.5:
        return "#ffffff"
    if dark_cr >= 4.5:
        return dark_ink
    black_cr = contrast_ratio("#000000", background)
    return "#ffffff" if white_cr >= black_cr else "#000000"


def _extract_css_var_name(expr: str) -> str:
    stripped = expr.strip()
    if stripped.startswith("var(") and stripped.endswith(")"):
        return stripped[4:-1].split(",", 1)[0].strip()
    return stripped


_RGBA_LITERAL_RE = re.compile(
    r"^rgba?\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})(?:\s*,\s*([0-9]*\.?[0-9]+))?\s*\)$",
    re.IGNORECASE,
)


def _resolve_token_hex(
    expr: str | None,
    *,
    backdrop_hex: str | None = None,
) -> str | None:
    if not expr:
        return None
    direct = normalize_hex(expr)
    if direct is not None:
        return direct
    match = _RGBA_LITERAL_RE.match(expr.strip())
    if match is None:
        return None
    r, g, b = (max(0, min(255, int(match.group(i)))) for i in (1, 2, 3))
    solid = _rgb_to_hex(r, g, b)
    alpha_raw = match.group(4)
    if alpha_raw is None or backdrop_hex is None:
        return solid
    alpha = max(0.0, min(1.0, float(alpha_raw)))
    return _mix_hex(backdrop_hex, solid, alpha)


def text_color_on_tinted_surface(
    visual: ThemeSpec,
    *,
    tint_var: str,
    tint_alpha: float,
    preferred_var: str = "--muted",
    base_var: str = "--card",
    extra_tints: Sequence[tuple[str, float]] = (),
    min_ratio: float = 4.5,
) -> str:
    """Return a CSS color or token guaranteeing >= min_ratio contrast on an alpha-tinted fill."""
    bg_hex = _resolve_token_hex(visual.slide_vars.get("--bg"))
    base_name = _extract_css_var_name(base_var)
    base_hex = _resolve_token_hex(visual.slide_vars.get(base_name) or base_var, backdrop_hex=bg_hex)
    pref_name = _extract_css_var_name(preferred_var)
    pref_hex = _resolve_token_hex(
        visual.slide_vars.get(pref_name) or preferred_var, backdrop_hex=base_hex
    )
    ink_hex = _resolve_token_hex(visual.slide_vars.get("--ink"), backdrop_hex=base_hex)
    fallback_preferred = (
        preferred_var if preferred_var.startswith(("var(", "#")) else f"var({pref_name})"
    )
    if base_hex is None:
        return fallback_preferred
    composited = base_hex
    for layer_var, layer_alpha in ((tint_var, tint_alpha), *extra_tints):
        if layer_alpha <= 0.0:
            continue
        layer_name = _extract_css_var_name(layer_var)
        layer_hex = _resolve_token_hex(
            visual.slide_vars.get(layer_name) or layer_var, backdrop_hex=composited
        )
        if layer_hex is not None:
            composited = _mix_hex(composited, layer_hex, layer_alpha)
    if pref_hex is not None and contrast_ratio(pref_hex, composited) >= min_ratio:
        return fallback_preferred
    if pref_name not in {"--muted", "--ink"} and pref_hex is not None:
        fg_target: Literal["darker", "lighter"] = (
            "darker" if visual.polarity == "light" else "lighter"
        )
        adjusted = _ensure_contrast(pref_hex, (composited,), min_ratio, target=fg_target)
        if contrast_ratio(adjusted, composited) >= min_ratio:
            return adjusted
    if ink_hex is not None and contrast_ratio(ink_hex, composited) >= min_ratio:
        return "var(--ink)"
    return _best_on_color(composited)


def _derive_surface(bg: str, *, mode: ThemePolarity) -> str:
    """Derive a clean elevated card surface hex from a validated background hex and polarity."""
    return _mix_hex(bg, "#ffffff", 0.65 if mode == "light" else 0.08)


class ArtDirection(BaseModel):
    """Topic-specific bespoke visual identity compiled safely into WCAG AA CSS tokens."""

    model_config = ConfigDict(extra="ignore", frozen=True, str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=60)
    mood: str = Field(default="", max_length=320)
    mode: ThemePolarity = "light"
    bg: str
    surface: str = ""
    ink: str = ""
    muted: str = ""
    accent: str
    palette: tuple[str, ...] = ()
    typography: TypographyStyle = "sans"
    motif: str = Field(default="", max_length=160)

    @model_validator(mode="before")
    @classmethod
    def derive_optional_color_slots(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        data = dict(cast("Mapping[str, object]", value))
        norm_bg = normalize_hex(data.get("bg"))
        explicit_mode = _normalize_mode(data.get("mode"))
        if explicit_mode is not None:
            mode = explicit_mode
        elif norm_bg is not None:
            mode = "dark" if relative_luminance(norm_bg) < 0.25 else "light"
        else:
            mode = "light"
        if data.get("mode") is None:
            data["mode"] = mode

        defaults = _DEFAULT_DARK_HEX if mode == "dark" else _DEFAULT_LIGHT_HEX
        if data.get("surface") in (None, ""):
            data["surface"] = (
                _derive_surface(norm_bg, mode=mode) if norm_bg is not None else defaults["surface"]
            )
        if data.get("ink") in (None, ""):
            data["ink"] = defaults["ink"]
        if data.get("muted") in (None, ""):
            resolved_ink = normalize_hex(data.get("ink")) or defaults["ink"]
            resolved_surface = normalize_hex(data.get("surface")) or defaults["surface"]
            data["muted"] = _mix_hex(resolved_ink, resolved_surface, 0.32)
        return data

    @field_validator("name", mode="before")
    @classmethod
    def clean_name(cls, value: object) -> str:
        cleaned = _clean_text(value, 60)
        if not cleaned:
            raise ValueError("art_direction name cannot be empty")
        return cleaned

    @field_validator("mood", mode="before")
    @classmethod
    def clean_mood(cls, value: object) -> str:
        return _clean_text(value, 320)

    @field_validator("motif", mode="before")
    @classmethod
    def clean_motif(cls, value: object) -> str:
        return _clean_text(value, 160)

    @field_validator("mode", mode="before")
    @classmethod
    def clean_mode(cls, value: object) -> ThemePolarity:
        return _normalize_mode(value) or "light"

    @field_validator("typography", mode="before")
    @classmethod
    def clean_typography(cls, value: object) -> TypographyStyle:
        return _normalize_typography(value)

    @field_validator("bg", "surface", "ink", "muted", "accent", mode="before")
    @classmethod
    def strict_hex(cls, value: object) -> str:
        normalized = normalize_hex(value)
        if normalized is None:
            raise ValueError(f"invalid hex color: {value!r}")
        return normalized

    @field_validator("palette", mode="before")
    @classmethod
    def strict_palette(cls, value: object) -> tuple[str, ...]:
        if value is None:
            return ()
        if not isinstance(value, (list, tuple)):
            raise ValueError("palette must be a sequence of hex colors")
        cleaned: list[str] = []
        seen: set[str] = set()
        for entry in value:
            normalized = normalize_hex(entry)
            if normalized is None:
                raise ValueError(f"invalid palette hex color: {entry!r}")
            if normalized not in seen:
                seen.add(normalized)
                cleaned.append(normalized)
            if len(cleaned) >= 4:
                break
        return tuple(cleaned)


_SERIES_FALLBACK_LIGHT: tuple[str, ...] = (
    "#1d4ed8",
    "#0f766e",
    "#b45309",
    "#9333ea",
    "#be123c",
    "#15803d",
)
_SERIES_FALLBACK_DARK: tuple[str, ...] = (
    "#60a5fa",
    "#2dd4bf",
    "#fbbf24",
    "#c084fc",
    "#fb7185",
    "#4ade80",
)


def _fallback_series_pool(mode: Literal["light", "dark"]) -> tuple[str, ...]:
    return _SERIES_FALLBACK_LIGHT if mode == "light" else _SERIES_FALLBACK_DARK


def parse_art_direction(value: object) -> ArtDirection | None:
    """Safely parse and sanitize a planner-written art_direction dict, or return None.

    Individual missing or invalid hex colors (including CSS injection attempts) fall back
    cleanly to safe mode-appropriate hex defaults without dropping the entire art direction.
    """
    if isinstance(value, ArtDirection):
        return value
    if not isinstance(value, Mapping):
        return None
    raw = cast("Mapping[str, object]", value)
    name = _clean_text(raw.get("name"), 60)
    raw_bg = normalize_hex(raw.get("bg"))
    raw_surface = normalize_hex(raw.get("surface"))
    raw_ink = normalize_hex(raw.get("ink"))
    raw_muted = normalize_hex(raw.get("muted"))
    raw_accent = normalize_hex(raw.get("accent"))

    raw_palette_in = raw.get("palette")
    raw_palette: list[str] = []
    if isinstance(raw_palette_in, (list, tuple)):
        seen_raw: set[str] = set()
        for entry in raw_palette_in:
            color = normalize_hex(entry)
            if color is not None and color not in seen_raw:
                seen_raw.add(color)
                raw_palette.append(color)
            if len(raw_palette) >= 4:
                break

    valid_color_count = sum(
        color is not None for color in (raw_bg, raw_surface, raw_ink, raw_muted, raw_accent)
    ) + len(raw_palette)
    if not name and valid_color_count < 2:
        return None

    explicit_mode = _normalize_mode(raw.get("mode") if "mode" in raw else raw.get("polarity"))
    if explicit_mode is not None:
        mode = explicit_mode
    elif raw_bg is not None:
        mode = "dark" if relative_luminance(raw_bg) < 0.25 else "light"
    else:
        mode = "light"

    defaults = _DEFAULT_DARK_HEX if mode == "dark" else _DEFAULT_LIGHT_HEX
    bg = raw_bg or defaults["bg"]
    if raw_surface is not None:
        surface = raw_surface
    elif raw_bg is not None:
        surface = _derive_surface(bg, mode=mode)
    else:
        surface = defaults["surface"]
    ink = raw_ink or defaults["ink"]
    muted = raw_muted or _mix_hex(ink, surface, 0.32)
    accent = raw_accent or (raw_palette[0] if raw_palette else defaults["accent"])

    palette: list[str] = list(raw_palette)
    if len(palette) < 2 and accent not in palette:
        palette.insert(0, accent)
    rotations = (115.0, 215.0, 295.0)
    rot_idx = 0
    while len(palette) < 2 and rot_idx < len(rotations):
        candidate = _rotate_hue(accent, rotations[rot_idx])
        rot_idx += 1
        if candidate not in palette:
            palette.append(candidate)
    for fallback in _fallback_series_pool(mode):
        if len(palette) >= 2:
            break
        if fallback not in palette:
            palette.append(fallback)

    resolved_name = name or ("深色定制画风" if mode == "dark" else "定制视觉主题")
    mood = _clean_text(raw.get("mood"), 320)
    motif = _clean_text(raw.get("motif"), 160)
    typography = _normalize_typography(raw.get("typography"))
    return ArtDirection(
        name=resolved_name,
        mood=mood,
        mode=mode,
        bg=bg,
        surface=surface,
        ink=ink,
        muted=muted,
        accent=accent,
        palette=tuple(palette[:4]),
        typography=typography,
        motif=motif,
    )


@dataclass(frozen=True, kw_only=True)
class ThemeSpec:
    """Design system tokens and aesthetic directives for a preset or custom art direction."""

    name: str
    label: str
    polarity: ThemePolarity
    summary: str
    aesthetic: str
    slide_vars: dict[str, str]
    anim_vars: dict[str, str]
    art_direction: ArtDirection | None = None


THEMES: dict[ThemeName, ThemeSpec] = {
    "editorial": ThemeSpec(
        name="editorial",
        label="暖纸杂志",
        polarity="light",
        summary="Warm ivory editorial paper with deep charcoal ink and terracotta accents.",
        aesthetic=(
            "Editorial magazine look: warm ivory ground, crisp hairline borders, serif display "
            "hierarchy, understated low-opacity colour washes, generous whitespace, and calm "
            "high-contrast typography."
        ),
        slide_vars={
            "--bg": "#f7f3eb",
            "--bg-pattern": (
                "radial-gradient(110% 80% at 88% 12%, rgba(184, 67, 43, 0.08) 0%, "
                "transparent 56%), linear-gradient(180deg, #faf6ef 0%, #f3ede1 100%)"
            ),
            "--bg-size": "auto",
            "--ink": "#1e1c1a",
            "--muted": "#5c564d",
            "--accent": "#b03d25",
            "--accent-soft": "rgba(176, 61, 37, 0.11)",
            "--accent-ink": "#fffaf5",
            "--line": "rgba(30, 28, 26, 0.16)",
            "--card": "#fffdf9",
            "--card-shadow": "0 2px 10px rgba(30, 24, 16, 0.06)",
            "--surface-alt": "#efe9dd",
            "--series-1": "#b03d25",
            "--series-2": "#1d5d7a",
            "--series-3": "#2f6f4e",
            "--series-4": "#7a3e8c",
            "--ok": "#226b47",
            "--ok-soft": "rgba(34, 107, 71, 0.12)",
            "--err": "#b52d26",
            "--err-soft": "rgba(181, 45, 38, 0.12)",
            "--warn": "#9e5a08",
            "--warn-soft": "rgba(158, 90, 8, 0.13)",
            "--code-bg": "#f0eae0",
            "--code-ink": "#1f1d1b",
            "--code-kw": "#a3321e",
            "--code-str": "#246645",
            "--code-num": "#1b5982",
            "--code-com": "#6d655b",
            "--body-fill": "rgba(29, 93, 122, 0.14)",
            "--medium-fill": "rgba(29, 93, 122, 0.12)",
            "--ref-bg": "rgba(29, 93, 122, 0.13)",
            "--ref-ink": "#1d5d7a",
            "--font-head": FONT_SERIF,
            "--font-body": FONT_SANS,
            "--font-mono": FONT_MONO,
            "--radius-card": "6px",
            "--radius-slot": "10px",
        },
        anim_vars={
            "--color-bg": "#f7f3eb",
            "--color-surface": "#fffdf9",
            "--color-surface-2": "#f1ebe0",
            "--color-surface-sunken": "#e7dfd1",
            "--color-border": "rgba(30, 28, 26, 0.16)",
            "--color-border-strong": "rgba(30, 28, 26, 0.34)",
            "--color-text": "#1e1c1a",
            "--color-text-soft": "#544e46",
            "--color-text-faint": "#766e63",
            "--color-accent": "#1d5d7a",
            "--color-accent-ink": "#fffaf5",
            "--color-accent-soft": "rgba(29, 93, 122, 0.13)",
            "--color-ok": "#226b47",
            "--color-ok-soft": "rgba(34, 107, 71, 0.13)",
            "--color-warn": "#9e5a08",
            "--color-warn-soft": "rgba(158, 90, 8, 0.15)",
            "--color-err": "#b52d26",
            "--color-err-soft": "rgba(181, 45, 38, 0.13)",
            "--color-mem": "#7a3e8c",
            "--color-mem-soft": "rgba(122, 62, 140, 0.13)",
            "--code-bg": "#f0eae0",
            "--code-text": "#1f1d1b",
            "--code-line-active": "rgba(184, 67, 43, 0.13)",
            "--code-comment": "#6d655b",
            "--code-kw": "#a3321e",
            "--code-num": "#1b5982",
            "--code-str": "#246645",
            "--font-sans": FONT_SANS,
            "--font-mono": FONT_MONO,
            "--radius-sm": "4px",
            "--radius": "6px",
            "--radius-lg": "10px",
            "--shadow-sm": "0 1px 2px rgba(30, 24, 16, 0.05)",
            "--shadow": "0 4px 14px rgba(30, 24, 16, 0.08)",
            "--shadow-lg": "0 12px 32px rgba(30, 24, 16, 0.12)",
            **ANIM_SCALE_VARS,
        },
    ),
    "storybook": ThemeSpec(
        name="storybook",
        label="明快绘本",
        polarity="light",
        summary="Sunlit buttercream picture-book palette with vibrant coral, sky blue, and mint.",
        aesthetic=(
            "Playful picture-book look: sunlit cream backdrop, plump rounded cards with tactile "
            "offset shadows, joyful contrasting badges, expressive illustrated shapes, and lively "
            "approachable legibility."
        ),
        slide_vars={
            "--bg": "#fffaf0",
            "--bg-pattern": (
                "radial-gradient(circle at 12% 16%, rgba(245, 166, 35, 0.20) 0%, transparent 34%), "
                "radial-gradient(circle at 90% 85%, rgba(31, 138, 101, 0.16) 0%, transparent 38%), "
                "radial-gradient(rgba(224, 90, 43, 0.10) 1.5px, transparent 1.5px)"
            ),
            "--bg-size": "auto, auto, 28px 28px",
            "--ink": "#24293d",
            "--muted": "#55607a",
            "--accent": "#c04318",
            "--accent-soft": "rgba(192, 67, 24, 0.13)",
            "--accent-ink": "#ffffff",
            "--line": "rgba(36, 41, 61, 0.15)",
            "--card": "#ffffff",
            "--card-shadow": "0 5px 0 rgba(36, 41, 61, 0.10), 0 8px 20px rgba(224, 90, 43, 0.08)",
            "--surface-alt": "#fff2d9",
            "--series-1": "#c04318",
            "--series-2": "#126da6",
            "--series-3": "#157553",
            "--series-4": "#803ca8",
            "--ok": "#177a50",
            "--ok-soft": "rgba(23, 122, 80, 0.14)",
            "--err": "#c83232",
            "--err-soft": "rgba(200, 50, 50, 0.14)",
            "--warn": "#8f5200",
            "--warn-soft": "rgba(143, 82, 0, 0.15)",
            "--code-bg": "#f4f7fc",
            "--code-ink": "#24293d",
            "--code-kw": "#ba3d15",
            "--code-str": "#177a52",
            "--code-num": "#146aa8",
            "--code-com": "#5e6a84",
            "--body-fill": "rgba(23, 120, 181, 0.16)",
            "--medium-fill": "rgba(23, 120, 181, 0.13)",
            "--ref-bg": "rgba(23, 120, 181, 0.14)",
            "--ref-ink": "#1778b5",
            "--font-head": FONT_ROUNDED,
            "--font-body": FONT_SANS,
            "--font-mono": FONT_MONO,
            "--radius-card": "24px",
            "--radius-slot": "26px",
        },
        anim_vars={
            "--color-bg": "#fffaf0",
            "--color-surface": "#ffffff",
            "--color-surface-2": "#fff3dc",
            "--color-surface-sunken": "#f4e7cb",
            "--color-border": "rgba(36, 41, 61, 0.16)",
            "--color-border-strong": "rgba(36, 41, 61, 0.34)",
            "--color-text": "#24293d",
            "--color-text-soft": "#4d5770",
            "--color-text-faint": "#5b6680",
            "--color-accent": "#126da6",
            "--color-accent-ink": "#ffffff",
            "--color-accent-soft": "rgba(18, 109, 166, 0.14)",
            "--color-ok": "#177a50",
            "--color-ok-soft": "rgba(23, 122, 80, 0.15)",
            "--color-warn": "#8f5200",
            "--color-warn-soft": "rgba(143, 82, 0, 0.16)",
            "--color-err": "#c83232",
            "--color-err-soft": "rgba(200, 50, 50, 0.14)",
            "--color-mem": "#803ca8",
            "--color-mem-soft": "rgba(128, 60, 168, 0.14)",
            "--code-bg": "#f4f7fc",
            "--code-text": "#24293d",
            "--code-line-active": "rgba(192, 67, 24, 0.14)",
            "--code-comment": "#5e6a84",
            "--code-kw": "#ba3d15",
            "--code-num": "#146aa8",
            "--code-str": "#177a52",
            "--font-sans": FONT_ROUNDED,
            "--font-mono": FONT_MONO,
            "--radius-sm": "10px",
            "--radius": "16px",
            "--radius-lg": "24px",
            "--shadow-sm": "0 2px 0 rgba(36, 41, 61, 0.08)",
            "--shadow": "0 5px 0 rgba(36, 41, 61, 0.10), 0 8px 20px rgba(224, 90, 43, 0.08)",
            "--shadow-lg": "0 12px 32px rgba(36, 41, 61, 0.14)",
            **ANIM_SCALE_VARS,
        },
    ),
    "blueprint": ThemeSpec(
        name="blueprint",
        label="实验蓝图",
        polarity="light",
        summary="Crisp technical drafting sheet with fine coordinate grid and cobalt strokes.",
        aesthetic=(
            "Precision lab blueprint look: cool drafting-sheet grid, sharp 4px architectural "
            "corners, technical cobalt ink, clean callout ticks, and disciplined engineering "
            "clarity."
        ),
        slide_vars={
            "--bg": "#eef4fb",
            "--bg-pattern": (
                "linear-gradient(rgba(20, 86, 184, 0.08) 1px, transparent 1px), "
                "linear-gradient(90deg, rgba(20, 86, 184, 0.08) 1px, transparent 1px), "
                "linear-gradient(rgba(20, 86, 184, 0.14) 1px, transparent 1px), "
                "linear-gradient(90deg, rgba(20, 86, 184, 0.14) 1px, transparent 1px)"
            ),
            "--bg-size": "20px 20px, 20px 20px, 100px 100px, 100px 100px",
            "--ink": "#0e2240",
            "--muted": "#445d7e",
            "--accent": "#1456b8",
            "--accent-soft": "rgba(20, 86, 184, 0.11)",
            "--accent-ink": "#ffffff",
            "--line": "rgba(20, 86, 184, 0.26)",
            "--card": "rgba(255, 255, 255, 0.92)",
            "--card-shadow": "none",
            "--surface-alt": "#e3edf8",
            "--series-1": "#1456b8",
            "--series-2": "#b03a0e",
            "--series-3": "#0a6b5a",
            "--series-4": "#6b3fa0",
            "--ok": "#0e7a56",
            "--ok-soft": "rgba(14, 122, 86, 0.12)",
            "--err": "#c22d2d",
            "--err-soft": "rgba(194, 45, 45, 0.12)",
            "--warn": "#934f00",
            "--warn-soft": "rgba(147, 79, 0, 0.13)",
            "--code-bg": "#e6eff9",
            "--code-ink": "#0e2240",
            "--code-kw": "#1456b8",
            "--code-str": "#0c6e4d",
            "--code-num": "#b03a0e",
            "--code-com": "#476080",
            "--body-fill": "rgba(20, 86, 184, 0.14)",
            "--medium-fill": "rgba(20, 86, 184, 0.12)",
            "--ref-bg": "rgba(20, 86, 184, 0.13)",
            "--ref-ink": "#1456b8",
            "--font-head": FONT_SANS,
            "--font-body": FONT_SANS,
            "--font-mono": FONT_MONO,
            "--radius-card": "4px",
            "--radius-slot": "4px",
        },
        anim_vars={
            "--color-bg": "#eef4fb",
            "--color-surface": "#ffffff",
            "--color-surface-2": "#e3edf8",
            "--color-surface-sunken": "#d5e3f3",
            "--color-border": "rgba(20, 86, 184, 0.24)",
            "--color-border-strong": "rgba(20, 86, 184, 0.48)",
            "--color-text": "#0e2240",
            "--color-text-soft": "#385275",
            "--color-text-faint": "#5b7598",
            "--color-accent": "#1456b8",
            "--color-accent-ink": "#ffffff",
            "--color-accent-soft": "rgba(20, 86, 184, 0.12)",
            "--color-ok": "#0e7a56",
            "--color-ok-soft": "rgba(14, 122, 86, 0.13)",
            "--color-warn": "#934f00",
            "--color-warn-soft": "rgba(147, 79, 0, 0.14)",
            "--color-err": "#c22d2d",
            "--color-err-soft": "rgba(194, 45, 45, 0.13)",
            "--color-mem": "#6b3fa0",
            "--color-mem-soft": "rgba(107, 63, 160, 0.13)",
            "--code-bg": "#e6eff9",
            "--code-text": "#0e2240",
            "--code-line-active": "rgba(20, 86, 184, 0.14)",
            "--code-comment": "#476080",
            "--code-kw": "#1456b8",
            "--code-num": "#b03a0e",
            "--code-str": "#0c6e4d",
            "--font-sans": FONT_SANS,
            "--font-mono": FONT_MONO,
            "--radius-sm": "2px",
            "--radius": "4px",
            "--radius-lg": "6px",
            "--shadow-sm": "none",
            "--shadow": "0 2px 8px rgba(14, 34, 64, 0.08)",
            "--shadow-lg": "0 8px 24px rgba(14, 34, 64, 0.12)",
            **ANIM_SCALE_VARS,
        },
    ),
    "studio": ThemeSpec(
        name="studio",
        label="深空极客",
        polarity="dark",
        summary="Obsidian dark studio canvas with luminous cyan and electric violet accents.",
        aesthetic=(
            "Modern dark developer studio look: deep obsidian backdrop with subtle ambient glow, "
            "elevated dark slate panels, crisp luminous cyan and violet highlights, and clean "
            "geometric typography."
        ),
        slide_vars={
            "--bg": "#0d111a",
            "--bg-pattern": (
                "radial-gradient(75% 65% at 82% 14%, rgba(56, 189, 248, 0.16) 0%, "
                "transparent 60%), radial-gradient(65% 60% at 15% 88%, "
                "rgba(167, 139, 250, 0.14) 0%, transparent 58%), "
                "linear-gradient(160deg, #0f1522 0%, #0a0e16 100%)"
            ),
            "--bg-size": "auto",
            "--ink": "#edf2fa",
            "--muted": "#94a3bd",
            "--accent": "#38bdf8",
            "--accent-soft": "rgba(56, 189, 248, 0.16)",
            "--accent-ink": "#08121f",
            "--line": "rgba(148, 163, 189, 0.22)",
            "--card": "#151c2c",
            "--card-shadow": (
                "0 8px 28px rgba(0, 0, 0, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.06)"
            ),
            "--surface-alt": "#1b2438",
            "--series-1": "#38bdf8",
            "--series-2": "#a78bfa",
            "--series-3": "#34d399",
            "--series-4": "#fbbf24",
            "--ok": "#34d399",
            "--ok-soft": "rgba(52, 211, 153, 0.16)",
            "--err": "#fb7185",
            "--err-soft": "rgba(251, 113, 133, 0.18)",
            "--warn": "#fbbf24",
            "--warn-soft": "rgba(251, 191, 36, 0.18)",
            "--code-bg": "#090d14",
            "--code-ink": "#e2e8f4",
            "--code-kw": "#c084fc",
            "--code-str": "#34d399",
            "--code-num": "#38bdf8",
            "--code-com": "#7d8ea6",
            "--body-fill": "rgba(56, 189, 248, 0.20)",
            "--medium-fill": "rgba(56, 189, 248, 0.18)",
            "--ref-bg": "rgba(56, 189, 248, 0.18)",
            "--ref-ink": "#38bdf8",
            "--font-head": FONT_STUDIO,
            "--font-body": FONT_STUDIO,
            "--font-mono": FONT_MONO,
            "--radius-card": "14px",
            "--radius-slot": "16px",
        },
        anim_vars={
            "--color-bg": "#0d111a",
            "--color-surface": "#151c2c",
            "--color-surface-2": "#1b2438",
            "--color-surface-sunken": "#090d14",
            "--color-border": "rgba(148, 163, 189, 0.20)",
            "--color-border-strong": "rgba(148, 163, 189, 0.42)",
            "--color-text": "#edf2fa",
            "--color-text-soft": "#b7c4da",
            "--color-text-faint": "#7c8ba6",
            "--color-accent": "#38bdf8",
            "--color-accent-ink": "#08121f",
            "--color-accent-soft": "rgba(56, 189, 248, 0.18)",
            "--color-ok": "#34d399",
            "--color-ok-soft": "rgba(52, 211, 153, 0.18)",
            "--color-warn": "#fbbf24",
            "--color-warn-soft": "rgba(251, 191, 36, 0.20)",
            "--color-err": "#fb7185",
            "--color-err-soft": "rgba(251, 113, 133, 0.20)",
            "--color-mem": "#c084fc",
            "--color-mem-soft": "rgba(192, 132, 252, 0.18)",
            "--code-bg": "#090d14",
            "--code-text": "#e2e8f4",
            "--code-line-active": "rgba(56, 189, 248, 0.16)",
            "--code-comment": "#7d8ea6",
            "--code-kw": "#c084fc",
            "--code-num": "#38bdf8",
            "--code-str": "#34d399",
            "--font-sans": FONT_STUDIO,
            "--font-mono": FONT_MONO,
            "--radius-sm": "6px",
            "--radius": "10px",
            "--radius-lg": "16px",
            "--shadow-sm": "0 1px 2px rgba(0, 0, 0, 0.35)",
            "--shadow": "0 6px 20px rgba(0, 0, 0, 0.42)",
            "--shadow-lg": "0 14px 40px rgba(0, 0, 0, 0.55)",
            **ANIM_SCALE_VARS,
        },
    ),
    "chalkboard": ThemeSpec(
        name="chalkboard",
        label="经典黑板",
        polarity="dark",
        summary=(
            "Classic deep green classroom chalkboard with chalk-white ink and pastel chalk accents."
        ),
        aesthetic=(
            "Classic green chalkboard look: matte deep green slate surface, crisp chalk-white "
            "writing, warm pastel yellow emphasis, and soft tinted chalk strokes."
        ),
        slide_vars={
            "--bg": "#1d3a30",
            "--bg-pattern": (
                "radial-gradient(120% 90% at 28% 18%, #26493d 0%, #1d3a30 55%, #17302a 100%)"
            ),
            "--bg-size": "auto",
            "--ink": "#f2eee0",
            "--muted": "#a8b9ad",
            "--accent": "#f6d66b",
            "--accent-soft": "rgba(246, 214, 107, 0.16)",
            "--accent-ink": "#1d3a30",
            "--line": "rgba(242, 238, 224, 0.26)",
            "--card": "#254a3d",
            "--card-shadow": "0 1px 2px rgba(0, 0, 0, 0.18)",
            "--surface-alt": "#21433a",
            "--series-1": "#f6d66b",
            "--series-2": "#9bd0ff",
            "--series-3": "#a5e39a",
            "--series-4": "#e3b5ff",
            "--ok": "#a5e39a",
            "--ok-soft": "rgba(165, 227, 154, 0.18)",
            "--err": "#ff9f8e",
            "--err-soft": "rgba(255, 159, 142, 0.18)",
            "--warn": "#f6d66b",
            "--warn-soft": "rgba(246, 214, 107, 0.24)",
            "--code-bg": "#12261f",
            "--code-ink": "#f2eee0",
            "--code-kw": "#f6d66b",
            "--code-str": "#a5e39a",
            "--code-num": "#9bd0ff",
            "--code-com": "#8fa397",
            "--body-fill": "rgba(155, 208, 255, 0.25)",
            "--medium-fill": "rgba(155, 208, 255, 0.22)",
            "--ref-bg": "rgba(155, 208, 255, 0.20)",
            "--ref-ink": "#9bd0ff",
            "--font-head": FONT_SANS,
            "--font-body": FONT_SANS,
            "--font-mono": FONT_MONO,
            "--radius-card": "18px",
            "--radius-slot": "22px",
        },
        anim_vars={
            "--color-bg": "#1d3a30",
            "--color-surface": "#254a3d",
            "--color-surface-2": "#21433a",
            "--color-surface-sunken": "#183128",
            "--color-border": "rgba(242, 238, 224, 0.22)",
            "--color-border-strong": "rgba(242, 238, 224, 0.45)",
            "--color-text": "#f2eee0",
            "--color-text-soft": "#c6d2c8",
            "--color-text-faint": "#a8bcae",
            "--color-accent": "#9bd0ff",
            "--color-accent-ink": "#1d3a30",
            "--color-accent-soft": "rgba(155, 208, 255, 0.20)",
            "--color-ok": "#a5e39a",
            "--color-ok-soft": "rgba(165, 227, 154, 0.20)",
            "--color-warn": "#f6d66b",
            "--color-warn-soft": "rgba(246, 214, 107, 0.24)",
            "--color-err": "#ff9f8e",
            "--color-err-soft": "rgba(255, 159, 142, 0.22)",
            "--color-mem": "#e3b5ff",
            "--color-mem-soft": "rgba(227, 181, 255, 0.20)",
            "--code-bg": "#12261f",
            "--code-text": "#f2eee0",
            "--code-line-active": "rgba(246, 214, 107, 0.16)",
            "--code-comment": "#8fa397",
            "--code-kw": "#e3b5ff",
            "--code-num": "#f6d66b",
            "--code-str": "#a5e39a",
            "--font-sans": FONT_SANS,
            "--font-mono": FONT_MONO,
            "--radius-sm": "6px",
            "--radius": "10px",
            "--radius-lg": "16px",
            "--shadow-sm": "0 1px 2px rgba(0, 0, 0, 0.20)",
            "--shadow": "0 4px 16px rgba(0, 0, 0, 0.28)",
            "--shadow-lg": "0 12px 40px rgba(0, 0, 0, 0.38)",
            **ANIM_SCALE_VARS,
        },
    ),
}


def normalize_theme(value: object) -> ThemeName | None:
    """Normalize a canonical theme name or Chinese/English alias, or return None."""
    if value is None:
        return None
    written = str(value).strip().casefold()
    if not written:
        return None
    for name in THEME_NAMES:
        if written == name:
            return name
    for name, aliases in THEME_ALIASES:
        if any(alias in written for alias in aliases):
            return name
    return None


def default_theme_for_style(style: str | None) -> ThemeName:
    """Return the default course theme for a learner style."""
    if style is None:
        return DEFAULT_THEME
    return STYLE_DEFAULT_THEME.get(style, DEFAULT_THEME)


def resolve_theme(
    *candidates: object,
    style: str | None = None,
    default: ThemeName = DEFAULT_THEME,
) -> ThemeName:
    """Resolve the first valid theme from candidates, else map from learner style or default."""
    for candidate in candidates:
        matched = normalize_theme(candidate)
        if matched is not None:
            return matched
    if style is not None and style in STYLE_DEFAULT_THEME:
        return STYLE_DEFAULT_THEME[style]
    return default


def get_theme(name: str) -> ThemeSpec:
    """Look up a ThemeSpec by canonical name or alias; raise ValueError if unknown."""
    matched = normalize_theme(name)
    if matched is None:
        raise ValueError(f"Unknown lecture theme: {name!r}")
    return THEMES[matched]


def _typography_tokens(typography: TypographyStyle) -> tuple[str, str, str, str, str, str]:
    """Return (font_head, font_body, radius_card, radius_slot, anim_radius_sm, anim_radius)."""
    if typography == "serif":
        return (FONT_SERIF, FONT_SANS, "8px", "12px", "4px", "8px")
    if typography == "rounded":
        return (FONT_ROUNDED, FONT_SANS, "22px", "24px", "10px", "16px")
    if typography == "mono":
        return (FONT_MONO, FONT_SANS, "6px", "8px", "3px", "6px")
    return (FONT_STUDIO, FONT_STUDIO, "14px", "16px", "6px", "10px")


def _pattern_from_motif(
    motif: str,
    *,
    mode: ThemePolarity,
    bg: str,
    surface_alt: str,
    accent: str,
    secondary: str,
) -> tuple[str, str]:
    """Build a safe host-generated CSS background pattern from motif cues and validated hexes."""
    lowered = motif.casefold()
    is_dark = mode == "dark"
    if any(word in lowered for word in _MOTIF_GRID_WORDS):
        minor = _rgba(accent, 0.07 if is_dark else 0.045)
        major = _rgba(accent, 0.13 if is_dark else 0.085)
        glow = _rgba(secondary, 0.14 if is_dark else 0.07)
        return (
            f"radial-gradient(85% 70% at 86% 14%, {glow} 0%, transparent 58%), "
            f"linear-gradient({minor} 1px, transparent 1px), "
            f"linear-gradient(90deg, {minor} 1px, transparent 1px), "
            f"linear-gradient({major} 1px, transparent 1px), "
            f"linear-gradient(90deg, {major} 1px, transparent 1px)",
            "auto, 24px 24px, 24px 24px, 120px 120px, 120px 120px",
        )
    if any(word in lowered for word in _MOTIF_DOTS_WORDS):
        dot = _rgba(accent, 0.22 if is_dark else 0.13)
        glow_a = _rgba(accent, 0.18 if is_dark else 0.12)
        glow_b = _rgba(secondary, 0.16 if is_dark else 0.11)
        return (
            f"radial-gradient(circle at 14% 18%, {glow_a} 0%, transparent 38%), "
            f"radial-gradient(circle at 86% 82%, {glow_b} 0%, transparent 42%), "
            f"radial-gradient({dot} 1.5px, transparent 1.5px)",
            "auto, auto, 28px 28px",
        )
    if any(word in lowered for word in _MOTIF_PAPER_WORDS):
        wash = _rgba(accent, 0.12 if is_dark else 0.08)
        rule = _rgba(secondary, 0.08 if is_dark else 0.05)
        return (
            f"radial-gradient(110% 80% at 88% 12%, {wash} 0%, transparent 56%), "
            f"repeating-linear-gradient(180deg, transparent 0 34px, {rule} 34px 35px), "
            f"linear-gradient(180deg, {bg} 0%, {surface_alt} 100%)",
            "auto, auto, auto",
        )
    glow_a = _rgba(accent, 0.16 if is_dark else 0.10)
    glow_b = _rgba(secondary, 0.13 if is_dark else 0.08)
    return (
        f"radial-gradient(80% 65% at 84% 14%, {glow_a} 0%, transparent 58%), "
        f"radial-gradient(70% 60% at 14% 88%, {glow_b} 0%, transparent 56%), "
        f"linear-gradient(160deg, {bg} 0%, {surface_alt} 100%)",
        "auto",
    )


def compile_art_direction(art: ArtDirection) -> ThemeSpec:
    """Compile an ArtDirection into a safe, WCAG AA-compliant ThemeSpec."""
    mode: ThemePolarity = _normalize_mode(art.mode) or "light"
    defaults = _DEFAULT_DARK_HEX if mode == "dark" else _DEFAULT_LIGHT_HEX
    raw_bg = normalize_hex(art.bg) or defaults["bg"]
    raw_surface = normalize_hex(art.surface) or _derive_surface(raw_bg, mode=mode)
    raw_ink = normalize_hex(art.ink) or defaults["ink"]
    raw_muted = normalize_hex(art.muted) or _mix_hex(raw_ink, raw_surface, 0.32)
    raw_accent = normalize_hex(art.accent) or defaults["accent"]

    if mode == "light":
        bg = _fit_surface_luminance(
            raw_bg, mode="light", min_lum=0.58, max_lum=1.0, target_lum=0.86, max_saturation=0.35
        )
        surface = _fit_surface_luminance(
            raw_surface,
            mode="light",
            min_lum=0.68,
            max_lum=1.0,
            target_lum=0.94,
            max_saturation=0.25,
        )
        surface_alt = _mix_hex(bg, "#000000", 0.045)
        if relative_luminance(surface_alt) < 0.55:
            surface_alt = _mix_hex(bg, "#ffffff", 0.25)
        surface_sunken = _mix_hex(bg, "#000000", 0.09)
        code_bg = _mix_hex(bg, "#1a202c", 0.055)
        if relative_luminance(code_bg) < 0.52:
            code_bg = _mix_hex(surface, "#1a202c", 0.06)
    else:
        bg = _fit_surface_luminance(
            raw_bg, mode="dark", min_lum=0.0, max_lum=0.12, target_lum=0.03, max_saturation=0.55
        )
        surface = _fit_surface_luminance(
            raw_surface,
            mode="dark",
            min_lum=0.0,
            max_lum=0.14,
            target_lum=0.06,
            max_saturation=0.50,
        )
        if surface == bg:
            surface = _mix_hex(bg, "#ffffff", 0.06)
        surface_alt = _mix_hex(surface, "#ffffff", 0.045)
        if relative_luminance(surface_alt) > 0.15:
            surface_alt = _mix_hex(surface, bg, 0.35)
        surface_sunken = _mix_hex(bg, "#000000", 0.25)
        code_bg = _mix_hex(bg, "#000000", 0.30)

    fg_target: Literal["darker", "lighter"] = "darker" if mode == "light" else "lighter"
    surfaces = (bg, surface, surface_alt)

    ink = _ensure_contrast(raw_ink, surfaces, 4.5, target=fg_target)
    muted = _ensure_contrast(raw_muted, surfaces, 4.5, target=fg_target)
    accent = _ensure_contrast(raw_accent, surfaces, 4.5, target=fg_target)
    accent_ink = _best_on_color(accent)

    series_candidates: list[str] = [accent]
    for entry in art.palette:
        valid = normalize_hex(entry)
        if valid is not None and valid not in series_candidates:
            series_candidates.append(valid)
    for deg in (110.0, 210.0, 290.0):
        derived = _rotate_hue(accent, deg)
        if derived not in series_candidates:
            series_candidates.append(derived)
    for fallback in _fallback_series_pool(mode):
        if fallback not in series_candidates:
            series_candidates.append(fallback)
    series_list: list[str] = []
    for candidate in series_candidates:
        adjusted = _ensure_contrast(candidate, surfaces, 4.5, target=fg_target)
        if adjusted not in series_list:
            series_list.append(adjusted)
        if len(series_list) >= 4:
            break
    while len(series_list) < 4:
        series_list.append(accent)
    series = tuple(series_list[:4])

    sem_base = (
        ("#1a754c", "#c02b2b", "#965305", "#7a3e94")
        if mode == "light"
        else ("#34d399", "#fb7185", "#fbbf24", "#c084fc")
    )
    ok = _ensure_contrast(sem_base[0], (surface, surface_alt), 4.5, target=fg_target)
    err = _ensure_contrast(sem_base[1], (surface, surface_alt), 4.5, target=fg_target)
    warn = _ensure_contrast(sem_base[2], (surface, surface_alt), 4.5, target=fg_target)
    mem = _ensure_contrast(sem_base[3], (surface, surface_alt), 4.5, target=fg_target)

    code_ink = _ensure_contrast(ink, (code_bg,), 4.5, target=fg_target)
    code_kw = _ensure_contrast(series[0], (code_bg,), 4.5, target=fg_target)
    code_str = _ensure_contrast(ok, (code_bg,), 4.5, target=fg_target)
    code_num = _ensure_contrast(series[1], (code_bg,), 4.5, target=fg_target)
    code_com = _ensure_contrast(muted, (code_bg,), 4.5, target=fg_target)

    text_soft = _ensure_contrast(
        _mix_hex(ink, muted, 0.55), (surface, surface_alt), 4.5, target=fg_target
    )
    text_faint = _ensure_contrast(muted, (surface, surface_alt), 4.5, target=fg_target)

    typography = _normalize_typography(art.typography)
    font_head, font_body, radius_card, radius_slot, anim_r_sm, anim_r = _typography_tokens(
        typography
    )
    bg_pattern, bg_size = _pattern_from_motif(
        art.motif,
        mode=mode,
        bg=bg,
        surface_alt=surface_alt,
        accent=accent,
        secondary=series[1],
    )
    line_alpha = 0.17 if mode == "light" else 0.24
    line_strong_alpha = 0.34 if mode == "light" else 0.44
    line = _rgba(ink, line_alpha)
    line_strong = _rgba(ink, line_strong_alpha)
    soft_alpha = 0.12 if mode == "light" else 0.18
    card_shadow = (
        f"0 4px 18px {_rgba(ink, 0.07)}"
        if mode == "light"
        else "0 8px 28px rgba(0, 0, 0, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.06)"
    )

    clean_name = _clean_text(art.name, 60) or ("深色定制画风" if mode == "dark" else "定制视觉主题")
    clean_mood = _clean_text(art.mood, 320)
    clean_motif = _clean_text(art.motif, 160)
    sanitized_art = ArtDirection(
        name=clean_name,
        mood=clean_mood,
        mode=mode,
        bg=bg,
        surface=surface,
        ink=ink,
        muted=muted,
        accent=accent,
        palette=series,
        typography=typography,
        motif=clean_motif,
    )

    aesthetic_parts = [f"{clean_name} ({mode} mode, {typography} typography)"]
    if clean_mood:
        aesthetic_parts.append(clean_mood)
    if clean_motif:
        aesthetic_parts.append(f"Surface motif: {clean_motif}")
    aesthetic = ". ".join(aesthetic_parts) + "."

    slide_vars = {
        "--bg": bg,
        "--bg-pattern": bg_pattern,
        "--bg-size": bg_size,
        "--ink": ink,
        "--muted": muted,
        "--accent": accent,
        "--accent-soft": _rgba(accent, soft_alpha),
        "--accent-ink": accent_ink,
        "--line": line,
        "--card": surface,
        "--card-shadow": card_shadow,
        "--surface-alt": surface_alt,
        "--series-1": series[0],
        "--series-2": series[1],
        "--series-3": series[2],
        "--series-4": series[3],
        "--ok": ok,
        "--ok-soft": _rgba(ok, soft_alpha),
        "--err": err,
        "--err-soft": _rgba(err, soft_alpha),
        "--warn": warn,
        "--warn-soft": _rgba(warn, soft_alpha + 0.02),
        "--code-bg": code_bg,
        "--code-ink": code_ink,
        "--code-kw": code_kw,
        "--code-str": code_str,
        "--code-num": code_num,
        "--code-com": code_com,
        "--body-fill": _rgba(series[1], 0.16 if mode == "light" else 0.22),
        "--medium-fill": _rgba(series[1], 0.13 if mode == "light" else 0.19),
        "--ref-bg": _rgba(series[1], 0.14 if mode == "light" else 0.20),
        "--ref-ink": series[1],
        "--font-head": font_head,
        "--font-body": font_body,
        "--font-mono": FONT_MONO,
        "--radius-card": radius_card,
        "--radius-slot": radius_slot,
    }
    anim_vars = {
        "--color-bg": bg,
        "--color-surface": surface,
        "--color-surface-2": surface_alt,
        "--color-surface-sunken": surface_sunken,
        "--color-border": line,
        "--color-border-strong": line_strong,
        "--color-text": ink,
        "--color-text-soft": text_soft,
        "--color-text-faint": text_faint,
        "--color-accent": accent,
        "--color-accent-ink": accent_ink,
        "--color-accent-soft": _rgba(accent, soft_alpha + 0.02),
        "--color-ok": ok,
        "--color-ok-soft": _rgba(ok, soft_alpha + 0.02),
        "--color-warn": warn,
        "--color-warn-soft": _rgba(warn, soft_alpha + 0.03),
        "--color-err": err,
        "--color-err-soft": _rgba(err, soft_alpha + 0.02),
        "--color-mem": mem,
        "--color-mem-soft": _rgba(mem, soft_alpha + 0.02),
        "--code-bg": code_bg,
        "--code-text": code_ink,
        "--code-line-active": _rgba(accent, soft_alpha + 0.02),
        "--code-comment": code_com,
        "--code-kw": code_kw,
        "--code-num": code_num,
        "--code-str": code_str,
        "--font-sans": font_body,
        "--font-mono": FONT_MONO,
        "--radius-sm": anim_r_sm,
        "--radius": anim_r,
        "--radius-lg": radius_slot,
        "--shadow-sm": (
            f"0 1px 2px {_rgba(ink, 0.06)}" if mode == "light" else "0 1px 2px rgba(0, 0, 0, 0.35)"
        ),
        "--shadow": (
            f"0 4px 14px {_rgba(ink, 0.08)}"
            if mode == "light"
            else "0 6px 20px rgba(0, 0, 0, 0.42)"
        ),
        "--shadow-lg": (
            f"0 12px 32px {_rgba(ink, 0.12)}"
            if mode == "light"
            else "0 14px 40px rgba(0, 0, 0, 0.55)"
        ),
        **ANIM_SCALE_VARS,
    }
    return ThemeSpec(
        name="custom",
        label=clean_name,
        polarity=mode,
        summary=clean_mood or clean_name,
        aesthetic=aesthetic,
        slide_vars=slide_vars,
        anim_vars=anim_vars,
        art_direction=sanitized_art,
    )


def _as_theme_spec(
    theme: ThemeName | ThemeSpec,
    *,
    art_direction: ArtDirection | None = None,
) -> ThemeSpec:
    if art_direction is not None:
        return compile_art_direction(art_direction)
    if isinstance(theme, ThemeSpec):
        return theme
    return THEMES[theme]


def render_css_vars(tokens: Mapping[str, str], selector: str = ":root") -> str:
    """Serialize a mapping of CSS custom properties into a CSS rule block."""
    declarations = ";".join(f"{key}:{value}" for key, value in tokens.items())
    return f"{selector}{{{declarations}}}"


def slide_tokens_css(
    theme: ThemeName | ThemeSpec,
    *,
    art_direction: ArtDirection | None = None,
) -> str:
    """Return the :root CSS custom properties for a slide in the given theme or art direction."""
    return render_css_vars(_as_theme_spec(theme, art_direction=art_direction).slide_vars)


def anim_tokens_css(
    theme: ThemeName | ThemeSpec,
    *,
    art_direction: ArtDirection | None = None,
) -> str:
    """Return the :root CSS custom properties for anim and scene items."""
    return render_css_vars(_as_theme_spec(theme, art_direction=art_direction).anim_vars)


def theme_tokens_css(
    theme: ThemeName | ThemeSpec,
    *,
    art_direction: ArtDirection | None = None,
) -> str:
    """Return combined slide and anim/scene CSS custom properties for full-canvas items."""
    spec = _as_theme_spec(theme, art_direction=art_direction)
    merged = {**spec.anim_vars, **spec.slide_vars}
    return render_css_vars(merged)


def worker_brief(
    theme: ThemeName | ThemeSpec,
    *,
    kind: BriefKind = "figure",
    art_direction: ArtDirection | None = None,
) -> str:
    """Build theme- or art-direction-specific visual styling instructions for a Worker item."""
    spec = _as_theme_spec(theme, art_direction=art_direction)
    v = spec.slide_vars
    controls = (
        "light-surface controls with crisp borders and dark text"
        if spec.polarity == "light"
        else "dark elevated controls with clear borders and light text"
    )
    if spec.art_direction is not None:
        art = spec.art_direction
        mood_clause = f" Mood & artistic voice: {art.mood}." if art.mood else ""
        motif_clause = f" Surface motif & decorative cue: {art.motif}." if art.motif else ""
        header = (
            f"Bespoke art direction: {art.name} ({spec.polarity} mode, typography: "
            f"{art.typography}).{mood_clause}{motif_clause}"
        )
        if kind == "animate":
            return (
                f"{header} Use the injected --color-* and --code-* CSS variables "
                f"(bg {spec.anim_vars['--color-bg']}, "
                f"surface {spec.anim_vars['--color-surface']}, "
                f"text {spec.anim_vars['--color-text']}, "
                f"accent {spec.anim_vars['--color-accent']}) "
                f"and preserve crisp contrast in {spec.polarity} mode."
            )
        if kind == "figure":
            return (
                f"{header} Fill the background rounded rectangle with {v['--card']} "
                f"(border {v['--line']}). Use {v['--ink']} for primary lines and labels, "
                f"{v['--muted']} for secondary notes, {v['--accent']} for focal emphasis, and "
                f"{v['--series-1']}, {v['--series-2']}, {v['--series-3']}, {v['--series-4']} "
                f"to distinguish parts with low-opacity fills so {v['--ink']} text stays legible."
            )
        if kind == "demo":
            return (
                f"{header} Style the panel with background {v['--card']} (var(--card)), primary "
                f"ink {v['--ink']} (var(--ink)), muted ink {v['--muted']} (var(--muted)), "
                f"emphasis {v['--accent']} (var(--accent)), series colours {v['--series-1']}, "
                f"{v['--series-2']}, {v['--series-3']}, {v['--series-4']}, and {controls}."
            )
        return (
            f"{header} Build on the injected CSS variables (--bg: {v['--bg']}, "
            f"--card: {v['--card']}, --surface-alt: {v['--surface-alt']}, --ink: {v['--ink']}, "
            f"--muted: {v['--muted']}, --accent: {v['--accent']}, "
            f"--accent-ink: {v['--accent-ink']}, --line: {v['--line']}, "
            f"--font-head / --font-body: {art.typography}, "
            f"--series-1..4: {v['--series-1']} / {v['--series-2']} / {v['--series-3']} / "
            f"{v['--series-4']}) with {controls} and unmistakable visual identity tailored to "
            f"this topic."
        )
    if kind == "animate":
        return (
            f"Active theme: {spec.name} ({spec.polarity} mode). {spec.aesthetic} "
            "Use the injected --color-* and --code-* CSS variables (surface "
            f"{spec.anim_vars['--color-surface']}, text {spec.anim_vars['--color-text']}, "
            f"accent {spec.anim_vars['--color-accent']}) and keep high contrast "
            f"for {spec.polarity} mode."
        )
    if kind == "figure":
        return (
            f"Active theme: {spec.name} ({spec.polarity} mode). {spec.aesthetic} "
            f"Fill the background rounded rectangle with {v['--card']} (border {v['--line']}). "
            f"Use {v['--ink']} for primary lines and labels, {v['--muted']} for secondary notes, "
            f"{v['--accent']} for focal emphasis, and {v['--series-1']}, {v['--series-2']}, "
            f"{v['--series-3']}, {v['--series-4']} to distinguish parts (use low-opacity tints "
            f"for shape fills so text in {v['--ink']} stays crisp and legible)."
        )
    if kind == "demo":
        return (
            f"Active theme: {spec.name} ({spec.polarity} mode). {spec.aesthetic} "
            f"Style the panel with background {v['--card']} (or var(--card)), primary ink "
            f"{v['--ink']} (var(--ink)), muted ink {v['--muted']} (var(--muted)), emphasis "
            f"{v['--accent']} (var(--accent)), series colours {v['--series-1']}, "
            f"{v['--series-2']}, {v['--series-3']}, {v['--series-4']}, and {controls}."
        )
    return (
        f"Active theme: {spec.name} ({spec.polarity} mode). {spec.aesthetic} "
        f"Build on the injected CSS variables (--bg: {v['--bg']}, --card: {v['--card']}, "
        f"--ink: {v['--ink']}, --muted: {v['--muted']}, --accent: {v['--accent']}, "
        f"--accent-ink: {v['--accent-ink']}, --line: {v['--line']}, "
        f"--series-1..4: {v['--series-1']} / {v['--series-2']} / {v['--series-3']} / "
        f"{v['--series-4']}) with {controls} and crisp contrast in {spec.polarity} mode."
    )
