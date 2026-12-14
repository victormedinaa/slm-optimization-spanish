import hashlib
from pathlib import Path

import pytest

from slm_es.config import Language
from slm_es.items import Item
from slm_es.mgsm import (
    PINNED_MGSM,
    ChecksumError,
    MgsmFormatError,
    MgsmSource,
    ParallelItemsError,
    interleave_parallel,
    load_mgsm,
    parse_gold,
    parse_tsv,
)

FIXTURES = Path(__file__).parent / "fixtures"


def fixture_bytes(language: Language) -> bytes:
    return (FIXTURES / f"mgsm_{language}.tsv").read_bytes()


FIXTURE_SOURCE = MgsmSource(
    url_template="fixture://mgsm_{language}.tsv",
    sha256={lang: hashlib.sha256(fixture_bytes(lang)).hexdigest() for lang in ("es", "en")},
)


class FixtureFetch:
    def __init__(self) -> None:
        self.urls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        language = url.removeprefix("fixture://mgsm_").removesuffix(".tsv")
        assert language in ("es", "en")
        return fixture_bytes(language)


def test_both_languages_share_ids_and_gold_answers(tmp_path: Path) -> None:
    items = load_mgsm(FIXTURE_SOURCE, ("es", "en"), tmp_path, FixtureFetch())
    spanish = [(i.item_id, i.answer) for i in items if i.language == "es"]
    english = [(i.item_id, i.answer) for i in items if i.language == "en"]
    assert spanish == english == [("mgsm-001", 36), ("mgsm-002", 2125), ("mgsm-003", 20)]
    assert [i.language for i in items[:2]] == ["es", "en"]


def test_question_with_quotes_survives_parsing(tmp_path: Path) -> None:
    items = load_mgsm(FIXTURE_SOURCE, ("es",), tmp_path, FixtureFetch())
    assert items[2].question.startswith('Sam dice "hola"')


def test_verified_copy_is_not_downloaded_again(tmp_path: Path) -> None:
    fetch = FixtureFetch()
    load_mgsm(FIXTURE_SOURCE, ("es", "en"), tmp_path, fetch)
    load_mgsm(FIXTURE_SOURCE, ("es", "en"), tmp_path, fetch)
    assert len(fetch.urls) == 2


def test_checksum_mismatch_is_rejected_and_nothing_is_written(tmp_path: Path) -> None:
    with pytest.raises(ChecksumError, match=r"mgsm_es\.tsv"):
        load_mgsm(PINNED_MGSM, ("es",), tmp_path, lambda _url: fixture_bytes("es"))
    assert not (tmp_path / "mgsm_es.tsv").exists()


def test_pinned_source_points_at_a_commit() -> None:
    assert "/3622039cf51f7eeffa58b957332a8e8c337981d7/mgsm/mgsm_es.tsv" in PINNED_MGSM.url("es")


@pytest.mark.parametrize(("text", "value"), [("18", 18), ("2,125", 2125), ("114,200", 114200)])
def test_gold_answers_parse_as_integers(text: str, value: int) -> None:
    assert parse_gold(text) == value


@pytest.mark.parametrize("text", ["1.5", "2,12", "", "x"])
def test_malformed_gold_is_rejected(text: str) -> None:
    with pytest.raises(MgsmFormatError):
        parse_gold(text)


def test_row_without_a_tab_is_rejected() -> None:
    with pytest.raises(MgsmFormatError, match="row 2"):
        parse_tsv("q\t1\nno tab here\n", "en")


def item(item_id: str, language: Language, answer: int) -> Item:
    return Item(item_id=item_id, language=language, question="q", answer=answer)


def test_differing_gold_answers_are_not_parallel() -> None:
    with pytest.raises(ParallelItemsError):
        interleave_parallel({"es": [item("a", "es", 1)], "en": [item("a", "en", 2)]})


def test_differing_lengths_are_not_parallel() -> None:
    with pytest.raises(ParallelItemsError):
        interleave_parallel({"es": [item("a", "es", 1)], "en": []})
