from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from slm_es.config import Language
from slm_es.locale_numbers import NumberFormatError, find_numbers, parse_number

NBSP = "\u00a0"
NNBSP = "\u202f"


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        ("1.000", "es", "1000"),
        ("1,5", "es", "1.5"),
        ("1.234,56", "es", "1234.56"),
        (f"1{NBSP}000", "es", "1000"),
        (f"1{NNBSP}000{NNBSP}000", "es", "1000000"),
        ("1 000", "es", "1000"),
        ("1234", "es", "1234"),
        ("-7", "es", "-7"),
        ("\u22127", "es", "-7"),
        ("1,800", "en", "1800"),
        ("1.5", "en", "1.5"),
        ("1,234.56", "en", "1234.56"),
        ("1234.0", "en", "1234.0"),
        ("-12", "en", "-12"),
    ],
)
def test_parse_valid_numbers(text: str, language: Language, expected: str) -> None:
    assert parse_number(text, language) == Decimal(expected)


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("1.5", "es"),
        ("12.50", "es"),
        ("1.00", "es"),
        ("1.000 000", "es"),
        ("1,5", "en"),
        ("1,00", "en"),
        ("1 000", "en"),
        ("1.000,5.3", "es"),
    ],
)
def test_parse_rejects_numbers_foreign_to_the_locale(text: str, language: Language) -> None:
    with pytest.raises(NumberFormatError):
        parse_number(text, language)


def test_scale_words_multiply_the_preceding_number() -> None:
    assert [m.value for m in find_numbers("3 mil y 2 millones", "es")] == [3000, 2_000_000]
    assert [m.value for m in find_numbers("1,5 mil", "es")] == [1500]
    assert [m.value for m in find_numbers("4 thousand", "en")] == [4000]
    assert [m.value for m in find_numbers("3 milla", "es")] == [3]


def test_hyphen_between_digits_is_not_a_minus_sign() -> None:
    assert [m.value for m in find_numbers("16-3-4=9", "en")] == [16, 3, 4, 9]
    assert [m.value for m in find_numbers("x = -5", "en")] == [-5]


def group(value: int, separator: str) -> str:
    return f"{value:,}".replace(",", separator)


@given(
    value=st.integers(min_value=0, max_value=10**12),
    separator=st.sampled_from([".", NBSP, NNBSP, " "]),
)
def test_spanish_grouped_integers_round_trip(value: int, separator: str) -> None:
    assert parse_number(group(value, separator), "es") == value


@given(value=st.integers(min_value=0, max_value=10**12))
def test_english_grouped_integers_round_trip(value: int) -> None:
    assert parse_number(group(value, ","), "en") == value


@given(
    integer=st.integers(min_value=0, max_value=10**6),
    cents=st.integers(min_value=0, max_value=99),
)
def test_decimal_marks_follow_the_locale(integer: int, cents: int) -> None:
    expected = Decimal(f"{integer}.{cents:02d}")
    assert parse_number(f"{group(integer, '.')},{cents:02d}", "es") == expected
    assert parse_number(f"{group(integer, ',')}.{cents:02d}", "en") == expected
