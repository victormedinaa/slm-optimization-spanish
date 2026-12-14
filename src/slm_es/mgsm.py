"""MGSM test problems in Spanish and English, pinned by commit and SHA-256.

Source: the official release in ``google-research/url-nlp`` (directory
``mgsm/``, CC BY 4.0), from Shi et al. (2022), arXiv:2210.03057. Each TSV
row is ``question<TAB>answer``; row ``k`` is the same problem in every
language. Gold answers are integers, sometimes written with ``,`` thousands
separators in both files (for example ``2,125``). Rows are split on the tab
only, because questions may contain unbalanced double quotes.

Both files are committed under ``data/mgsm/`` unchanged; every load checks
them against the pinned SHA-256, and ``refresh_tsv`` re-downloads them.
"""

import hashlib
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from slm_es.config import Language
from slm_es.items import Item

Fetch = Callable[[str], bytes]

TSV_FIELDS = 2
_GOLD = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)")


@dataclass(frozen=True)
class MgsmSource:
    """Where the TSV files live and the SHA-256 each download must match."""

    url_template: str
    sha256: Mapping[Language, str]

    def url(self, language: Language) -> str:
        """Return the download URL for ``language``."""
        return self.url_template.format(language=language)


MGSM_COMMIT = "3622039cf51f7eeffa58b957332a8e8c337981d7"
PINNED_MGSM = MgsmSource(
    url_template="https://raw.githubusercontent.com/google-research/url-nlp/"
    + MGSM_COMMIT
    + "/mgsm/mgsm_{language}.tsv",
    sha256={
        "en": "50021d0f28cc957edcb44e7806425b1c7fbd648ddcb9e0a8ec689d10e57d40fa",
        "es": "5bd27ebdf00140cec845c5298dc17715f5cd57d8edda6df1976db40bf3f0750a",
    },
)


class ChecksumError(ValueError):
    """Raised when MGSM bytes, local or downloaded, do not match the pinned SHA-256."""


class MgsmFormatError(ValueError):
    """Raised when a TSV row or a gold answer is malformed."""


class ParallelItemsError(ValueError):
    """Raised when languages disagree on item ids or gold answers."""


def refresh_tsv(source: MgsmSource, language: Language, directory: Path, fetch: Fetch) -> Path:
    """Download one TSV into ``directory``, replacing the local copy only if it verifies.

    Raises
    ------
    ChecksumError
        If the fetched bytes do not hash to the pinned SHA-256; nothing is written.
    """
    payload = fetch(source.url(language))
    _check_sha256(source, language, payload)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / tsv_name(language)
    path.write_bytes(payload)
    return path


def read_verified_tsv(source: MgsmSource, language: Language, directory: Path) -> str:
    """Return the text of the local TSV for ``language`` after checking its SHA-256.

    Raises
    ------
    FileNotFoundError
        If the file is missing.
    ChecksumError
        If the file does not hash to the pinned SHA-256.
    """
    path = directory / tsv_name(language)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `slm-es fetch-mgsm` to download it")
    payload = path.read_bytes()
    _check_sha256(source, language, payload)
    return payload.decode("utf-8")


def tsv_name(language: Language) -> str:
    """Return the MGSM file name for ``language``, for example ``mgsm_es.tsv``."""
    return f"mgsm_{language}.tsv"


def parse_gold(text: str) -> int:
    """Parse an MGSM gold answer such as ``18`` or ``2,125``.

    Raises
    ------
    MgsmFormatError
        If ``text`` is not an integer, optionally grouped with commas.
    """
    if not _GOLD.fullmatch(text):
        raise MgsmFormatError(f"gold answer {text!r} is not an integer")
    return int(text.replace(",", ""))


def parse_tsv(text: str, language: Language) -> list[Item]:
    """Turn TSV text into items with ids ``mgsm-001``, ``mgsm-002``, ... by row.

    Raises
    ------
    MgsmFormatError
        If a row does not have exactly two tab-separated fields.
    """
    items = []
    for number, row in enumerate(text.splitlines(), start=1):
        fields = row.split("\t")
        if len(fields) != TSV_FIELDS:
            raise MgsmFormatError(f"{tsv_name(language)} row {number}: expected 2 fields")
        question, gold = fields
        items.append(
            Item(
                item_id=f"mgsm-{number:03d}",
                language=language,
                question=question.strip(),
                answer=parse_gold(gold.strip()),
            )
        )
    return items


def interleave_parallel(by_language: Mapping[Language, list[Item]]) -> list[Item]:
    """Check that every language has the same ids and golds, then interleave by item.

    Raises
    ------
    ParallelItemsError
        If the id sequences or any gold answer differ between languages.
    """
    columns = list(by_language.values())
    reference = [(item.item_id, item.answer) for item in columns[0]]
    for language, items in by_language.items():
        if [(item.item_id, item.answer) for item in items] != reference:
            raise ParallelItemsError(f"{language} items are not parallel to the first language")
    return [item for row in zip(*columns, strict=True) for item in row]


def load_mgsm(source: MgsmSource, languages: tuple[Language, ...], directory: Path) -> list[Item]:
    """Verify and parse the local MGSM files in ``languages`` as parallel items."""
    by_language = {
        language: parse_tsv(read_verified_tsv(source, language, directory), language)
        for language in languages
    }
    return interleave_parallel(by_language)


def _check_sha256(source: MgsmSource, language: Language, payload: bytes) -> None:
    expected = source.sha256[language]
    actual = _sha256(payload)
    if actual != expected:
        raise ChecksumError(f"{tsv_name(language)} has SHA-256 {actual}, expected {expected}")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()
