import re

# A dollar that introduces a price cannot close the preceding formula.
INLINE_TITLE_MATH = re.compile(r"(?<!\\)\$(?=\S)([^$\r\n，。；！？]+?)(?<=\S)\$(?!\d)")
_COMMAND = re.compile(r"\\([A-Za-z]+)")
_SYMBOLS = {
    "div": "÷",
    "times": "×",
    "pm": "±",
    "approx": "≈",
    "le": "≤",
    "leq": "≤",
    "ge": "≥",
    "geq": "≥",
    "ne": "≠",
    "neq": "≠",
    "cdot": "·",
    "cap": "∩",
    "cup": "∪",
    "to": "→",
    "rightarrow": "→",
    "neg": "¬",
    "lnot": "¬",
    "mid": "|",
    "left": "",
    "right": "",
}


def plain_page_title(title: str) -> str:
    """Use readable math in page labels that are displayed as plain text."""
    return INLINE_TITLE_MATH.sub(
        lambda formula: _COMMAND.sub(
            lambda command: _SYMBOLS.get(command[1], command[1]),
            formula[1],
        ),
        title,
    )
