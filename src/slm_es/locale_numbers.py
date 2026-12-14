"""Locale-aware parsing of numbers written in model replies.

The locale is the task language and is never guessed from the string. In
Spanish ``.`` and spaces (including U+00A0 and U+202F) group thousands and
``,`` is the decimal mark; in English ``,`` groups thousands and ``.`` is the
decimal mark. A digit string that does not fit its locale, such as Spanish
``1.5`` or English ``1,5``, is rejected instead of reinterpreted.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal

from slm_es.config import Language

NUMERIC_SPAN = re.compile(r"(?:(?<!\w)[-\u2212])?\d(?:[.,\u00a0\u202f ]?\d)*")

_STRICT_FORMS: Mapping[Language, re.Pattern[str]] = {
    "es": re.compile(r"-?(?:\d{1,3}(?:([.\u00a0\u202f ])\d{3})(?:\1\d{3})*|\d+)(?:,\d+)?"),
    "en": re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"),
}
_DECIMAL_MARK: Mapping[Language, str] = {"es": ",", "en": "."}
_SCALE_WORDS: Mapping[Language, Mapping[str, int]] = {
    "es": {"mil": 1_000, "millón": 1_000_000, "millon": 1_000_000, "millones": 1_000_000},
    "en": {"thousand": 1_000, "million": 1_000_000},
}
_SCALE_WORD = re.compile(r"\s+([^\W\d_]+)")


class NumberFormatError(ValueError):
    """Raised when a digit string does not follow the task locale."""


@dataclass(frozen=True)
class NumberMention:
    """A number found in text: its value and the raw span it came from."""

    value: Decimal
    raw: str


def parse_number(text: str, language: Language) -> Decimal:
    """Parse one digit string under the conventions of ``language``.

    Raises
    ------
    NumberFormatError
        If ``text`` is not a well-formed number in that locale.
    """
    normalised = text.replace("\u2212", "-")
    if not _STRICT_FORMS[language].fullmatch(normalised):
        raise NumberFormatError(f"{text!r} is not a valid {language} number")
    integer_part, _, fraction = normalised.partition(_DECIMAL_MARK[language])
    digits = re.sub(r"[^\d-]", "", integer_part)
    return Decimal(f"{digits}.{fraction}" if fraction else digits)


def find_numbers(text: str, language: Language) -> list[NumberMention]:
    """Return every number in ``text`` in order, applying scale words such as "3 mil".

    Raises
    ------
    NumberFormatError
        If a digit span in ``text`` is malformed for ``language``.
    """
    mentions = []
    for match in NUMERIC_SPAN.finditer(text):
        raw = match.group()
        value = parse_number(raw, language) * _scale_after(text[match.end() :], language)
        mentions.append(NumberMention(value=value, raw=raw))
    return mentions


def _scale_after(rest: str, language: Language) -> int:
    word = _SCALE_WORD.match(rest)
    if word is None:
        return 1
    return _SCALE_WORDS[language].get(word.group(1).lower(), 1)
