"""Structured page commands carried in a Live Lecture delegation."""

import re

DELETE_PAGES = "删除课件页 ID："
DELETE_PAGES_EN = "Delete slide IDs: "

CHINESE_DIGITS = {char: index for index, char in enumerate("一二三四五六七八九", 1)} | {"两": 2}
PAGE_NUMERAL = r"(?:\d+|[一二两三四五六七八九]?十[一二三四五六七八九]?|[一二两三四五六七八九])"


_CARDINALS = (
    "one two three four five six seven eight nine ten "
    "eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty"
).split()
_ORDINALS = (
    "first second third fourth fifth sixth seventh eighth ninth tenth "
    "eleventh twelfth thirteenth fourteenth fifteenth "
    "sixteenth seventeenth eighteenth nineteenth twentieth"
).split()
_ENGLISH_NUMBERS = {word: i for words in (_CARDINALS, _ORDINALS) for i, word in enumerate(words, 1)}
ENGLISH_NUMERAL = r"(?:\d+(?:st|nd|rd|th)?|" + "|".join(_ENGLISH_NUMBERS) + ")"


def page_number(numeral: str) -> int | None:
    """Read a decimal, English or Chinese page number."""
    numeral = numeral.casefold()
    if numeral in _ENGLISH_NUMBERS:
        return _ENGLISH_NUMBERS[numeral]
    numeral = re.sub(r"(?<=\d)(?:st|nd|rd|th)$", "", numeral)
    if numeral.isdecimal():
        try:
            return int(numeral)
        except ValueError:
            return None
    if numeral in CHINESE_DIGITS:
        return CHINESE_DIGITS[numeral]
    tens, separator, ones = numeral.partition("十")
    if separator and (not tens or tens in CHINESE_DIGITS) and (not ones or ones in CHINESE_DIGITS):
        return CHINESE_DIGITS.get(tens, 1) * 10 + CHINESE_DIGITS.get(ones, 0)
    return None
