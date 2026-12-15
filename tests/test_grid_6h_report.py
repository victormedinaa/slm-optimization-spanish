import csv
import shutil
from pathlib import Path

import pytest
from conftest import REPO_ROOT

from slm_es.report import ReportSettings, write_report

GRID_6H = REPO_ROOT / "results" / "grid-6h"
SETTINGS = ReportSettings(n_resamples=10_000, confidence=0.95, alpha=0.05, power=0.8, seed=0)
STRICT_FILES = (
    "gaps.csv",
    "gap_changes.csv",
    "quant_effects.csv",
    "quant_effects_untruncated.csv",
    "headline.md",
)
STRICT_CELL_COLUMNS = (
    "model",
    "level",
    "language",
    "n_items",
    "accuracy",
    "ci_low",
    "ci_high",
    "truncated",
    "no_answer",
    "ambiguous",
    "unparseable",
    "correct_under_other_locale",
    "mean_seconds",
    "tokens_per_second",
)


def strict_cell_rows(path: Path) -> list[tuple[str, ...]]:
    with path.open(encoding="utf-8") as handle:
        return [tuple(row[c] for c in STRICT_CELL_COLUMNS) for row in csv.DictReader(handle)]


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    run_dir = tmp_path_factory.mktemp("grid-6h")
    for records in GRID_6H.glob("*/*/*.jsonl"):
        target = run_dir / records.relative_to(GRID_6H)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(records, target)
    write_report(run_dir, run_dir / "figure.png", SETTINGS)
    return run_dir


@pytest.mark.parametrize("name", STRICT_FILES)
def test_committed_strict_summaries_are_reproduced(regenerated: Path, name: str) -> None:
    assert (regenerated / name).read_bytes() == (GRID_6H / name).read_bytes()


def test_committed_strict_cell_columns_are_reproduced(regenerated: Path) -> None:
    assert strict_cell_rows(regenerated / "cells.csv") == strict_cell_rows(GRID_6H / "cells.csv")
