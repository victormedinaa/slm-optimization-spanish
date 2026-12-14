"""Evaluation items read from JSON Lines."""

from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from slm_es.config import Language


class Item(BaseModel):
    """One question in one language with its integer gold answer.

    Parallel items share ``item_id`` and ``answer`` across languages.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    item_id: str = Field(min_length=1)
    language: Language
    question: str = Field(min_length=1)
    answer: int


class ItemFileError(ValueError):
    """Raised when an items file is missing, malformed, or has duplicate keys."""


def read_items(path: Path, languages: tuple[Language, ...]) -> list[Item]:
    """Read items in ``languages`` from a JSON Lines file, in file order.

    Raises
    ------
    ItemFileError
        If the file is missing, a line is invalid, or an (item_id, language)
        pair appears twice.
    """
    if not path.is_file():
        raise ItemFileError(f"items file not found: {path}")
    items = [_parse_line(path, number, line) for number, line in _numbered_lines(path)]
    _reject_duplicates(path, items)
    return [item for item in items if item.language in languages]


def write_items(path: Path, items: Iterable[Item]) -> int:
    """Write items as JSON Lines to ``path`` and return how many were written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [item.model_dump_json() for item in items]
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return len(lines)


def _numbered_lines(path: Path) -> list[tuple[int, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [(number, line) for number, line in enumerate(lines, start=1) if line.strip()]


def _parse_line(path: Path, number: int, line: str) -> Item:
    try:
        return Item.model_validate_json(line)
    except ValidationError as error:
        raise ItemFileError(f"{path}:{number}: invalid item: {error}") from error


def _reject_duplicates(path: Path, items: list[Item]) -> None:
    seen: set[tuple[str, str]] = set()
    for item in items:
        key = (item.item_id, item.language)
        if key in seen:
            raise ItemFileError(f"{path}: duplicate item {item.item_id!r} in {item.language!r}")
        seen.add(key)
