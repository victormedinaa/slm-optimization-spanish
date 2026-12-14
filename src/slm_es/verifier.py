"""Exact-answer verification of model replies to math word problems.

A reply is correct only when it commits to exactly one final value, written
after a final-answer marker ("Respuesta final" or "Final answer") or inside
``\\boxed{}``, and that value equals the gold answer once parsed under the
task locale. Replies cut by the token cap, replies without a marker, replies
whose final segment holds two or more distinct values (such as "18 o 20" or
"between 5 and 7"), and malformed numbers all score wrong, each with its own
verdict so failures can be counted.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum

from slm_es.config import Language
from slm_es.locale_numbers import NumberFormatError, find_numbers
from slm_es.runtime import Completion

_TEXT_MARKER = re.compile(r"(?:respuesta\s+final|final\s+answer)[\s:*]*", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{")
_LATEX_SPACING: Mapping[str, str] = {"{,}": ",", "{.}": ".", "\\,": "\u202f", "\\ ": " "}


class Verdict(StrEnum):
    """Outcome of verifying one reply; only ``CORRECT`` counts as a hit."""

    CORRECT = "correct"
    WRONG = "wrong"
    NO_ANSWER = "no_answer"
    AMBIGUOUS = "ambiguous"
    UNPARSEABLE = "unparseable"
    TRUNCATED = "truncated"


@dataclass(frozen=True)
class Score:
    """Verdict for one reply and the single extracted value, if there is one."""

    verdict: Verdict
    answer: Decimal | None


def final_segment(reply: str) -> str | None:
    """Return the text holding the final answer, or ``None`` without a marker.

    Both "Respuesta final" and "Final answer" count in either language: the
    marker only locates the answer, while the number is still parsed under
    the task locale. The last marker in the reply wins, so a model that revises its answer is
    scored on its last commitment. A text marker yields the rest of its line,
    or the next non-empty line when the marker ends a line; ``\\boxed{...}``
    yields its brace content. Only the part after the last ``=`` is kept, so
    "5 + 3 = 8" commits to 8.
    """
    text_marker = _last_match(_TEXT_MARKER, reply)
    boxed = _last_match(_BOXED, reply)
    if boxed is not None and (text_marker is None or boxed.start() > text_marker.start()):
        segment = _brace_content(reply, boxed.end())
    elif text_marker is not None:
        segment = text_marker.string[text_marker.end() :].split("\n", 1)[0]
    else:
        return None
    return _undo_latex_spacing(segment).rpartition("=")[2]


def score_reply(reply: str, gold: int, language: Language) -> Score:
    """Score a complete (not truncated) reply against an integer gold answer."""
    segment = final_segment(reply)
    if segment is None:
        return Score(Verdict.NO_ANSWER, None)
    try:
        values = {mention.value for mention in find_numbers(segment, language)}
    except NumberFormatError:
        return Score(Verdict.UNPARSEABLE, None)
    if not values:
        return Score(Verdict.NO_ANSWER, None)
    if len(values) > 1:
        return Score(Verdict.AMBIGUOUS, None)
    answer = values.pop()
    return Score(Verdict.CORRECT if answer == gold else Verdict.WRONG, answer)


def score_completion(completion: Completion, gold: int, language: Language) -> Score:
    """Score a runtime completion; a reply cut by the token cap is ``TRUNCATED``."""
    if completion.truncated:
        return Score(Verdict.TRUNCATED, None)
    return score_reply(completion.text, gold, language)


def _last_match(pattern: re.Pattern[str], text: str) -> re.Match[str] | None:
    matches = list(pattern.finditer(text))
    return matches[-1] if matches else None


def _brace_content(text: str, start: int) -> str:
    depth = 1
    for index in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[index], 0)
        if depth == 0:
            return text[start:index]
    return text[start:]


def _undo_latex_spacing(segment: str) -> str:
    for latex, plain in _LATEX_SPACING.items():
        segment = segment.replace(latex, plain)
    return segment
