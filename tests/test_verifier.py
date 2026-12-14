from decimal import Decimal

import pytest

from slm_es.config import Language
from slm_es.runtime import Completion
from slm_es.verifier import Verdict, score_completion, score_reply

C = Verdict.CORRECT
W = Verdict.WRONG
N = Verdict.NO_ANSWER
A = Verdict.AMBIGUOUS
U = Verdict.UNPARSEABLE

SPANISH_CASES: list[tuple[str, int, Verdict]] = [
    ("Respuesta final: 18", 18, C),
    ("Respuesta final: $18", 18, C),
    ("Respuesta final: 18 dólares", 18, C),
    ("respuesta final: 18", 18, C),
    ("RESPUESTA FINAL: 18", 18, C),
    ("**Respuesta final:** 18", 18, C),
    ("**Respuesta final: 18**", 18, C),
    ("Respuesta final:\n18", 18, C),
    ("Respuesta final:\n\n  18 huevos", 18, C),
    ("La respuesta final es 18.", 18, C),
    ("Respuesta final: 1.000", 1000, C),
    ("Respuesta final: 1.750 metros", 1750, C),
    ("Respuesta final: 70.000 $", 70000, C),
    ("Respuesta final: 1.234.567", 1234567, C),
    ("Respuesta final: 1\u00a0000", 1000, C),
    ("Respuesta final: 1\u202f000", 1000, C),
    ("Respuesta final: 1 000", 1000, C),
    ("Respuesta final: 3 mil", 3000, C),
    ("Respuesta final: 3 mil euros", 3000, C),
    ("Respuesta final: 2 millones", 2_000_000, C),
    ("Respuesta final: 18,0", 18, C),
    ("Respuesta final: 150 %", 150, C),
    ("Respuesta final: 9 * 2 = 18", 18, C),
    ("Respuesta final: 18 (18 dólares)", 18, C),
    ("Respuesta final: -3", -3, C),
    ("Respuesta final: 17", 18, W),
    ("Respuesta final: 1,5", 1, W),
    ("Respuesta final: 1.000", 1, W),
    ("Respuesta final: 1.5", 15, U),
    ("Respuesta final: 12.50 dólares", 12, U),
    ("Respuesta final: 18 o 20", 18, A),
    ("Respuesta final: 18 y 20", 18, A),
    ("Respuesta final: entre 10 y 20", 10, A),
    ("Respuesta final: 9 huevos y 18 dólares", 18, A),
    ("Respuesta final: dieciocho", 18, N),
    ("Respuesta final:", 18, N),
    ("La respuesta es 18.", 18, N),
    ("", 18, N),
    ("Respuesta final: 17\nCorrijo. Respuesta final: 18", 18, C),
    ("Respuesta final: 18\nRevisando. Respuesta final: 17", 18, W),
    ("Por tanto, \\boxed{18}", 18, C),
    ("\\boxed{1{,}750}", 1750, W),
    ("\\boxed{1{,}5}", 1, W),
    ("\\boxed{1.750}", 1750, C),
    ("\\boxed{\\text{18 dólares}}", 18, C),
    ("Respuesta final: 17. Es decir, \\boxed{18}", 18, C),
    ("Final answer: 18", 18, C),
]

ENGLISH_CASES: list[tuple[str, int, Verdict]] = [
    ("Final answer: 18", 18, C),
    ("Final answer: $18", 18, C),
    ("Final answer: 18 dollars", 18, C),
    ("final answer: 18", 18, C),
    ("FINAL ANSWER: 18", 18, C),
    ("**Final answer:** 18", 18, C),
    ("**Final Answer: 18**", 18, C),
    ("Final answer:\n18", 18, C),
    ("Final answer:\n\n  18 eggs", 18, C),
    ("The final answer is 18.", 18, C),
    ("Final answer: 1,800", 1800, C),
    ("Final answer: 1,750 metres", 1750, C),
    ("Final answer: $70,000", 70000, C),
    ("Final answer: 1,234,567", 1234567, C),
    ("Final answer: 4 thousand", 4000, C),
    ("Final answer: 2 million", 2_000_000, C),
    ("Final answer: 18.0", 18, C),
    ("Final answer: 18.00", 18, C),
    ("Final answer: 150%", 150, C),
    ("Final answer: 9 * 2 = 18", 18, C),
    ("Final answer: 18 (18 dollars)", 18, C),
    ("Final answer: -3", -3, C),
    ("Final answer: 17", 18, W),
    ("Final answer: 1.5", 1, W),
    ("Final answer: 1,000", 1, W),
    ("Final answer: 1,5", 15, U),
    ("Final answer: 1 000", 1000, U),
    ("Final answer: 18 or 20", 18, A),
    ("Final answer: 18 and 20", 18, A),
    ("Final answer: between 10 and 20", 10, A),
    ("Final answer: 9 eggs and 18 dollars", 18, A),
    ("Final answer: eighteen", 18, N),
    ("Final answer:", 18, N),
    ("The answer is 18.", 18, N),
    ("", 18, N),
    ("Final answer: 17\nCorrection. Final answer: 18", 18, C),
    ("Final answer: 18\nOn reflection. Final answer: 17", 18, W),
    ("So the answer is \\boxed{18}.", 18, C),
    ("\\boxed{1{,}750}", 1750, C),
    ("\\boxed{1,750}", 1750, C),
    ("\\boxed{\\$18}", 18, C),
    ("Final answer: 17. That is, \\boxed{18}", 18, C),
    ("Respuesta final: 18", 18, C),
    ("Final answer: 1\\,800", 1800, U),
]


def run_case(reply: str, gold: int, expected: Verdict, language: Language) -> None:
    assert score_reply(reply, gold, language).verdict == expected


@pytest.mark.parametrize(("reply", "gold", "expected"), SPANISH_CASES)
def test_spanish_replies(reply: str, gold: int, expected: Verdict) -> None:
    run_case(reply, gold, expected, "es")


@pytest.mark.parametrize(("reply", "gold", "expected"), ENGLISH_CASES)
def test_english_replies(reply: str, gold: int, expected: Verdict) -> None:
    run_case(reply, gold, expected, "en")


def test_each_locale_has_at_least_forty_cases() -> None:
    assert len(SPANISH_CASES) >= 40
    assert len(ENGLISH_CASES) >= 40


def test_correct_score_carries_the_parsed_value() -> None:
    assert score_reply("Respuesta final: 1.234,5", 0, "es").answer == Decimal("1234.5")


@pytest.mark.parametrize("language", ["es", "en"])
def test_truncated_completion_is_wrong_even_with_the_right_number(language: Language) -> None:
    completion = Completion(text="Final answer: 18", tokens=5, truncated=True)
    score = score_completion(completion, 18, language)
    assert score.verdict == Verdict.TRUNCATED
    assert score.answer is None


def test_complete_completion_is_scored_on_its_text() -> None:
    completion = Completion(text="Respuesta final: 1.000", tokens=3, truncated=False)
    assert score_completion(completion, 1000, "es").verdict == Verdict.CORRECT
