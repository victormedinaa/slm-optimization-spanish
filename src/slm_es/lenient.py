"""Lenient last-number reading of replies, a sensitivity check on the marker rule.

The verifier scores a reply without a final-answer marker as ``no_answer``.
Some models end a correct chain of thought with a sentence such as
"Therefore, Sophia can drive 300 miles" and no marker. The lenient reading
takes the last number of such a reply as its answer. It only changes the
marker rule: the number is parsed under the task locale with the same
rules as the verifier, so a malformed last number is still no answer. It is
a diagnostic and never replaces the strict verdict.
"""

from decimal import Decimal

from slm_es.config import Language
from slm_es.generation import ItemRecord
from slm_es.locale_numbers import NUMERIC_SPAN, NumberFormatError, find_numbers
from slm_es.verifier import Verdict, final_segment


def last_number(text: str, language: Language) -> Decimal | None:
    """Value of the last number in ``text`` under ``language``, scale words applied.

    Returns ``None`` when ``text`` holds no number or its last digit span is
    malformed for the locale; earlier malformed spans do not matter.
    """
    spans = list(NUMERIC_SPAN.finditer(text))
    if not spans:
        return None
    try:
        (mention,) = find_numbers(text[spans[-1].start() :], language)
    except NumberFormatError:
        return None
    return mention.value


def lenient_correct(record: ItemRecord) -> bool:
    """Strictly correct, or a complete reply without a marker whose last number is gold."""
    if record.verdict == Verdict.CORRECT:
        return True
    if record.truncated or final_segment(record.reply) is not None:
        return False
    return last_number(record.reply, record.language) == record.gold
