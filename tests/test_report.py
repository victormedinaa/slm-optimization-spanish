import csv
from dataclasses import replace
from pathlib import Path

import pytest

from slm_es.config import Language, QuantLevel
from slm_es.generation import ItemRecord, append_records
from slm_es.report import (
    CellKey,
    ReportSettings,
    build_report,
    headline_markdown,
    load_run,
    write_report,
)

SETTINGS = ReportSettings(n_resamples=2000, confidence=0.95, alpha=0.05, power=0.8, seed=0)


def record(level: QuantLevel, language: Language, item: int, verdict: str) -> ItemRecord:
    return ItemRecord(
        model="m",
        level=level,
        language=language,
        item_id=f"i{item:02d}",
        prompt="p",
        reply="r",
        answer=None,
        gold=1,
        verdict=verdict,
        tokens=10,
        truncated=verdict == "truncated",
        seconds=0.5,
    )


def cell(level: QuantLevel, language: Language, correct: list[int]) -> list[ItemRecord]:
    return [record(level, language, i, "correct" if i in correct else "wrong") for i in range(10)]


CELLS: dict[CellKey, list[ItemRecord]] = {
    ("m", "F16", "en"): cell("F16", "en", list(range(8))),
    ("m", "F16", "es"): cell("F16", "es", list(range(6))),
    ("m", "Q4_K_M", "en"): cell("Q4_K_M", "en", list(range(8))),
    ("m", "Q4_K_M", "es"): cell("Q4_K_M", "es", [0, 1, 2]),
}


def test_gap_counts_and_mcnemar_are_hand_checked() -> None:
    report = build_report(CELLS, SETTINGS).strict
    f16, q4 = report.gaps
    assert (f16.level, f16.accuracy_en, f16.accuracy_es) == ("F16", 0.8, 0.6)
    assert f16.gap == pytest.approx(-0.2)
    assert (f16.es_only, f16.en_only) == (0, 2)
    assert f16.p_exact == pytest.approx(0.5)
    assert f16.p_mid == pytest.approx(0.25)
    assert q4.gap == pytest.approx(-0.5)


def test_gap_change_is_relative_to_the_most_precise_level() -> None:
    (change,) = build_report(CELLS, SETTINGS).strict.changes
    assert (change.level, change.reference_level) == ("Q4_K_M", "F16")
    assert change.change == pytest.approx(-0.3)
    assert change.ci_low <= change.change <= change.ci_high


def test_quant_effect_is_paired_per_language_and_hand_checked() -> None:
    spanish, english = build_report(CELLS, SETTINGS).strict.quant_effects
    assert (spanish.language, spanish.level, spanish.reference_level) == ("es", "Q4_K_M", "F16")
    assert spanish.change == pytest.approx(-0.3)
    assert (spanish.level_only, spanish.reference_only) == (0, 3)
    assert spanish.p_exact == pytest.approx(0.25)
    assert spanish.p_mid == pytest.approx(0.125)
    assert spanish.mde is not None
    assert (english.change, english.p_mid, english.mde) == (0.0, 1.0, None)


def test_cell_summary_reports_speed() -> None:
    first = build_report(CELLS, SETTINGS).cells[0]
    assert first.mean_seconds == pytest.approx(0.5)
    assert first.tokens_per_second == pytest.approx(20.0)


def test_locale_rescues_are_counted_but_not_scored() -> None:
    rescued = record("F16", "es", 0, "wrong")
    rescued = ItemRecord(**{**rescued.__dict__, "reply": "Respuesta final: 70,000", "gold": 70000})
    plain = ItemRecord(**{**rescued.__dict__, "item_id": "i01", "reply": "Respuesta final: 5"})
    summary = build_report({("m", "F16", "es"): [rescued, plain]}, SETTINGS).cells[0]
    assert summary.accuracy == 0.0
    assert summary.correct_under_other_locale == 1


def test_report_is_deterministic_under_a_seed() -> None:
    assert build_report(CELLS, SETTINGS) == build_report(CELLS, SETTINGS)


def test_headline_table_has_one_row_per_gap() -> None:
    table = headline_markdown(build_report(CELLS, SETTINGS), 0.95)
    assert table.count("\n| m |") == 2
    assert "| -20.0 |" in table


def test_written_report_round_trips_through_the_run_directory(tmp_path: Path) -> None:
    for (model, level, language), records in CELLS.items():
        append_records(tmp_path / model / level / f"{language}.jsonl", records)
    assert load_run(tmp_path) == CELLS
    write_report(tmp_path, tmp_path / "figure.png", SETTINGS)
    with (tmp_path / "gaps.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["level"] for row in rows] == ["F16", "Q4_K_M"]
    assert (tmp_path / "figure.png").stat().st_size > 0
    assert (tmp_path / "headline.md").is_file()
    with (tmp_path / "quant_effects.csv").open(encoding="utf-8") as handle:
        assert [row["language"] for row in csv.DictReader(handle)] == ["es", "en"]


def test_empty_run_directory_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no cell records"):
        write_report(tmp_path, tmp_path / "f.png", SETTINGS)


def test_reply_length_is_summarised_per_cell() -> None:
    lengths = [5, 39, 40, 200, 384]
    records = [
        ItemRecord(**{**record("F16", "es", i, "wrong").__dict__, "tokens": n})
        for i, n in enumerate(lengths)
    ]
    summary = build_report({("m", "F16", "es"): records}, SETTINGS).cells[0]
    assert summary.median_tokens == 40.0
    assert summary.short_replies == 2


def unmarked(level: QuantLevel, language: Language, item: int, reply: str) -> ItemRecord:
    base = record(level, language, item, "no_answer")
    return ItemRecord(**{**base.__dict__, "reply": reply})


def test_lenient_rule_rescues_unmarked_last_numbers_without_touching_strict() -> None:
    cells = {key: list(records) for key, records in CELLS.items()}
    cells[("m", "Q4_K_M", "en")][8] = unmarked("Q4_K_M", "en", 8, "so 2 - 1 = 1 apple")
    cells[("m", "Q4_K_M", "en")][9] = unmarked("Q4_K_M", "en", 9, "1 apple, 2 pears")
    report = build_report(cells, SETTINGS)
    q4_english = next(c for c in report.cells if c.level == "Q4_K_M" and c.language == "en")
    assert (q4_english.accuracy, q4_english.lenient_accuracy) == (0.8, 0.9)
    assert report.strict == build_report(CELLS, SETTINGS).strict
    assert report.lenient.gaps[1].accuracy_en == pytest.approx(0.9)
    assert report.lenient.gaps[1].en_only == report.strict.gaps[1].en_only + 1
    assert report.lenient.changes[0].change == pytest.approx(-0.4)


def test_lenient_comparisons_are_written_next_to_the_strict_ones(tmp_path: Path) -> None:
    for (model, level, language), records in CELLS.items():
        append_records(tmp_path / model / level / f"{language}.jsonl", records)
    write_report(tmp_path, tmp_path / "figure.png", SETTINGS)
    for name in ("gaps.csv", "gap_changes.csv", "quant_effects.csv"):
        strict = (tmp_path / name).read_text(encoding="utf-8").splitlines()[0]
        assert (tmp_path / f"lenient_{name}").read_text(encoding="utf-8").splitlines()[0] == strict


def truncating_cell(
    level: QuantLevel, correct: list[int], truncated: list[int]
) -> list[ItemRecord]:
    def verdict(item: int) -> str:
        if item in truncated:
            return "truncated"
        return "correct" if item in correct else "wrong"

    return [record(level, "es", i, verdict(i)) for i in range(10)]


def test_untruncated_effect_keeps_items_complete_at_both_levels() -> None:
    cells = {
        ("m", "F16", "es"): truncating_cell("F16", [0, 1, 2, 3, 4, 5], [9]),
        ("m", "F16", "en"): cell("F16", "en", list(range(8))),
        ("m", "Q4_K_M", "es"): truncating_cell("Q4_K_M", [0, 1, 2], [3, 4]),
        ("m", "Q4_K_M", "en"): cell("Q4_K_M", "en", list(range(8))),
    }
    report = build_report(cells, SETTINGS)
    full = report.strict.quant_effects[0]
    spanish, english = report.untruncated_quant_effects
    assert (full.n_items, full.change, full.reference_only) == (10, pytest.approx(-0.3), 3)
    assert (spanish.language, spanish.n_items) == ("es", 7)
    assert (spanish.accuracy, spanish.reference_accuracy) == (pytest.approx(3 / 7), 4 / 7)
    assert spanish.change == pytest.approx(-1 / 7)
    assert (spanish.level_only, spanish.reference_only) == (0, 1)
    assert (spanish.p_exact, spanish.p_mid) == (1.0, pytest.approx(0.5))
    assert (english.n_items, english.change) == (10, 0.0)


def test_without_truncation_the_untruncated_effects_match_the_strict_ones() -> None:
    report = build_report(CELLS, SETTINGS)
    assert report.untruncated_quant_effects == [
        replace(effect, ci_low=new.ci_low, ci_high=new.ci_high)
        for effect, new in zip(
            report.strict.quant_effects, report.untruncated_quant_effects, strict=True
        )
    ]


def test_untruncated_effects_are_written_with_items_kept(tmp_path: Path) -> None:
    for (model, level, language), records in CELLS.items():
        append_records(tmp_path / model / level / f"{language}.jsonl", records)
    write_report(tmp_path, tmp_path / "figure.png", SETTINGS)
    with (tmp_path / "quant_effects_untruncated.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [(row["language"], row["n_items"]) for row in rows] == [("es", "10"), ("en", "10")]
