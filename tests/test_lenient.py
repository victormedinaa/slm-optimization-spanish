from decimal import Decimal

import pytest

from slm_es.config import Language
from slm_es.generation import ItemRecord
from slm_es.lenient import last_number, lenient_correct
from slm_es.verifier import score_reply


def scored(
    reply: str, gold: int, language: Language = "en", *, truncated: bool = False
) -> ItemRecord:
    verdict = "truncated" if truncated else score_reply(reply, gold, language).verdict
    return ItemRecord(
        model="m",
        level="Q8_0",
        language=language,
        item_id="i",
        prompt="p",
        reply=reply,
        answer=None,
        gold=gold,
        verdict=verdict,
        tokens=10,
        truncated=truncated,
        seconds=0.1,
    )


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        ("Therefore, Sophia can drive 300 miles on a single tank of gas.", "en", Decimal(300)),
        ("She pays $1,800 in total.", "en", Decimal(1800)),
        ("Paga 1.800 euros en total.", "es", Decimal(1800)),
        ("Le quedan 3 mil euros.", "es", Decimal(3000)),
        ("It costs 1.5 dollars.", "en", Decimal("1.5")),
        ("Cuesta 1.5 euros.", "es", None),
        ("Gasta 1.5 euros y le quedan 7.", "es", Decimal(7)),
        ("No number here.", "en", None),
    ],
)
def test_last_number_uses_the_task_locale(
    text: str, language: Language, expected: Decimal | None
) -> None:
    assert last_number(text, language) == expected


@pytest.mark.parametrize(
    ("reply", "gold", "language", "expected"),
    [
        ("16 - 7 = 9 eggs, so she makes 9 * 2 = 18 dollars.", 18, "en", True),
        ("She makes 18 dollars from 9 eggs.", 18, "en", False),
        ("Gana 1.800 euros.", 1800, "es", True),
        ("Gana 1,800 euros.", 1800, "es", False),
        ("Final answer: 18", 18, "en", True),
        ("She makes 18 dollars.\nFinal answer: 20", 18, "en", False),
        ("She makes 18 dollars.\nFinal answer: eighteen", 18, "en", False),
    ],
)
def test_lenient_reading_only_relaxes_the_marker_rule(
    reply: str, gold: int, language: Language, expected: bool
) -> None:
    assert lenient_correct(scored(reply, gold, language)) is expected


def test_truncated_reply_is_never_rescued() -> None:
    assert not lenient_correct(scored("so far she makes 18", 18, truncated=True))
