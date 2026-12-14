import json
from pathlib import Path

import pytest

from slm_es.items import ItemFileError, read_items, write_items


def write_lines(tmp_path: Path, rows: list[dict[str, object]]) -> Path:
    path = tmp_path / "items.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


ROWS: list[dict[str, object]] = [
    {"item_id": "a", "language": "es", "question": "¿Cuánto es 2 más 2?", "answer": 4},
    {"item_id": "a", "language": "en", "question": "What is 2 plus 2?", "answer": 4},
]


def test_filters_by_language_in_file_order(tmp_path: Path) -> None:
    path = write_lines(tmp_path, ROWS)
    assert [item.language for item in read_items(path, ("es", "en"))] == ["es", "en"]
    assert [item.question for item in read_items(path, ("en",))] == ["What is 2 plus 2?"]


def test_duplicate_pair_is_rejected(tmp_path: Path) -> None:
    path = write_lines(tmp_path, [ROWS[0], ROWS[0]])
    with pytest.raises(ItemFileError, match="duplicate"):
        read_items(path, ("es",))


def test_invalid_line_reports_its_number(tmp_path: Path) -> None:
    path = write_lines(
        tmp_path, [ROWS[0], {"item_id": "b", "language": "fr", "question": "q", "answer": 1}]
    )
    with pytest.raises(ItemFileError, match=r"items\.jsonl:2"):
        read_items(path, ("es",))


def test_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ItemFileError, match="not found"):
        read_items(tmp_path / "absent.jsonl", ("es",))


def test_written_items_read_back_unchanged(tmp_path: Path) -> None:
    items = read_items(write_lines(tmp_path, ROWS), ("es", "en"))
    path = tmp_path / "copy.jsonl"
    assert write_items(path, items) == 2
    assert read_items(path, ("es", "en")) == items
