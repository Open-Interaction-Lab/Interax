OPENING_EXAMPLES = ("[Opening example]", "【开课例子】")
SHORT_SUPPLEMENTS = ("[Short supplement]", "【简短补充】")
START_LESSON = "[Start lesson]"


def starts_with_marker(text: str, markers: tuple[str, ...]) -> bool:
    normalized = text.lstrip().casefold()
    return any(normalized.startswith(marker.casefold()) for marker in markers)
