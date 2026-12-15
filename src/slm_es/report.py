"""Headline tables and figure computed from the per-item records of a run.

Reads ``<run_dir>/<model>/<level>/<language>.jsonl`` and writes four CSV
files (per cell, per Spanish-minus-English gap, per change of the gap
against the most precise level of each model, per change of accuracy
against that level in each language), a Markdown headline table, and a
gap-versus-quantisation figure. Items are aligned by ``item_id``; a
gap uses only items answered in both languages.

The gap, gap-change and quantisation-effect files are written twice: under
the strict verdicts, and with a ``lenient_`` prefix under the lenient
last-number reading of :mod:`slm_es.lenient`, as a sensitivity check on the
final-answer marker rule. ``quant_effects_untruncated.csv`` repeats the
strict quantisation effects on the items whose replies are complete at both
levels, which separates the effect of quantisation from that of the token cap.
"""

import csv
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import get_args

import numpy as np
from matplotlib.figure import Figure

from slm_es.config import Language, QuantLevel
from slm_es.generation import ItemRecord, read_records
from slm_es.lenient import lenient_correct
from slm_es.stats import (
    BoolArray,
    McNemarResult,
    difference_of_differences,
    difference_of_means,
    mcnemar,
    mean_over_items,
    paired_bootstrap_ci,
    paired_minimum_detectable_effect,
)
from slm_es.verifier import Verdict, score_reply

PRECISION_ORDER: tuple[QuantLevel, ...] = get_args(QuantLevel)
LANGUAGES: tuple[Language, ...] = ("es", "en")
SERIES_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
SERIES_MARKERS = ("o", "s", "D", "^", "v", "P")
SHORT_REPLY_TOKENS = 40
CellKey = tuple[str, QuantLevel, Language]
ScoringRule = Callable[[ItemRecord], bool]


@dataclass(frozen=True)
class ReportSettings:
    """Bootstrap and power settings; ``seed`` drives every resample."""

    n_resamples: int
    confidence: float
    alpha: float
    power: float
    seed: int


@dataclass(frozen=True)
class CellSummary:
    """Accuracy of one cell with its bootstrap CI, failure counts, speed and reply length.

    ``lenient_accuracy`` scores replies without a marker by their last number;
    ``short_replies`` counts replies under ``SHORT_REPLY_TOKENS`` generated
    tokens, which is too short for the step-by-step reasoning the prompt asks for.
    """

    model: str
    level: QuantLevel
    language: Language
    n_items: int
    accuracy: float
    ci_low: float
    ci_high: float
    truncated: int
    no_answer: int
    ambiguous: int
    unparseable: int
    correct_under_other_locale: int
    mean_seconds: float
    tokens_per_second: float
    lenient_accuracy: float
    median_tokens: float
    short_replies: int


@dataclass(frozen=True)
class GapSummary:
    """Spanish-minus-English accuracy gap of one model file on paired items."""

    model: str
    level: QuantLevel
    n_items: int
    accuracy_es: float
    accuracy_en: float
    gap: float
    ci_low: float
    ci_high: float
    es_only: int
    en_only: int
    p_exact: float
    p_mid: float
    mde: float | None


@dataclass(frozen=True)
class GapChange:
    """Change of the gap at ``level`` relative to ``reference_level``, paired on items."""

    model: str
    level: QuantLevel
    reference_level: QuantLevel
    n_items: int
    change: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class QuantEffect:
    """Accuracy at ``level`` minus accuracy at ``reference_level`` in one language.

    Paired on items, with a bootstrap CI, McNemar's test on the discordant
    items (``level_only`` correct only at ``level``) and the minimum
    detectable effect at the observed discordant rate.
    """

    model: str
    level: QuantLevel
    reference_level: QuantLevel
    language: Language
    n_items: int
    accuracy: float
    reference_accuracy: float
    change: float
    ci_low: float
    ci_high: float
    level_only: int
    reference_only: int
    p_exact: float
    p_mid: float
    mde: float | None


def load_run(run_dir: Path) -> dict[CellKey, list[ItemRecord]]:
    """Read every cell file under ``run_dir``, keyed by (model, level, language)."""
    cells: dict[CellKey, list[ItemRecord]] = {}
    for path in sorted(run_dir.glob("*/*/*.jsonl")):
        records = read_records(path)
        if records:
            first = records[0]
            cells[(first.model, first.level, first.language)] = records
    return cells


def strict_correct(record: ItemRecord) -> bool:
    """Whether the verifier's verdict was correct."""
    return record.verdict == Verdict.CORRECT


@dataclass(frozen=True)
class ScoredRun:
    """The cells of a run together with the rule that decides a hit."""

    cells: Mapping[CellKey, Sequence[ItemRecord]]
    rule: ScoringRule

    def correct(self, key: CellKey) -> dict[str, bool]:
        """Map item id to whether the reply of cell ``key`` is a hit under ``rule``."""
        return {record.item_id: self.rule(record) for record in self.cells[key]}


def untruncated(
    cells: Mapping[CellKey, Sequence[ItemRecord]],
) -> dict[CellKey, list[ItemRecord]]:
    """The cells without their truncated replies.

    Aligning two cells of the result keeps only the items complete in both.
    """
    return {key: [r for r in records if not r.truncated] for key, records in cells.items()}


def aligned(*columns: Mapping[str, bool]) -> tuple[BoolArray, ...]:
    """Return boolean arrays over the item ids present in every column, sorted."""
    shared = sorted(set.intersection(*(set(column) for column in columns)))
    return tuple(np.array([column[i] for i in shared], dtype=bool) for column in columns)


OTHER_LOCALE: Mapping[Language, Language] = {"es": "en", "en": "es"}


def count_locale_rescues(records: Sequence[ItemRecord]) -> int:
    """Count failed, untruncated replies that would score correct under the other locale.

    A diagnostic only: scoring never switches locale. A high count in Spanish
    means the model wrote English-style numbers ("70,000") in Spanish replies.
    """
    return sum(
        record.verdict not in (Verdict.CORRECT, Verdict.TRUNCATED)
        and score_reply(record.reply, record.gold, OTHER_LOCALE[record.language]).verdict
        == Verdict.CORRECT
        for record in records
    )


def summarise_cell(
    key: CellKey, records: Sequence[ItemRecord], rng: np.random.Generator, settings: ReportSettings
) -> CellSummary:
    """Accuracy, CI, failure counts and timing for one cell."""
    (correct,) = aligned({record.item_id: strict_correct(record) for record in records})
    interval = paired_bootstrap_ci(
        (correct,), mean_over_items, rng, settings.n_resamples, settings.confidence
    )
    verdicts = [record.verdict for record in records]
    seconds = sum(record.seconds for record in records)
    tokens = [record.tokens for record in records]
    return CellSummary(
        *key,
        n_items=len(records),
        accuracy=float(correct.mean()),
        ci_low=interval.low,
        ci_high=interval.high,
        truncated=verdicts.count(Verdict.TRUNCATED),
        no_answer=verdicts.count(Verdict.NO_ANSWER),
        ambiguous=verdicts.count(Verdict.AMBIGUOUS),
        unparseable=verdicts.count(Verdict.UNPARSEABLE),
        correct_under_other_locale=count_locale_rescues(records),
        mean_seconds=seconds / len(records),
        tokens_per_second=sum(tokens) / seconds if seconds else 0.0,
        lenient_accuracy=float(np.mean([lenient_correct(record) for record in records])),
        median_tokens=float(np.median(tokens)),
        short_replies=sum(count < SHORT_REPLY_TOKENS for count in tokens),
    )


def detectable_effect(test: McNemarResult, n_items: int, settings: ReportSettings) -> float | None:
    """MDE at the discordant rate observed in ``test``; ``None`` with no discordant items."""
    discordant = (test.first_only + test.second_only) / n_items
    if not discordant:
        return None
    return paired_minimum_detectable_effect(n_items, discordant, settings.alpha, settings.power)


def summarise_gap(
    model: str,
    level: QuantLevel,
    run: ScoredRun,
    rng: np.random.Generator,
    settings: ReportSettings,
) -> GapSummary:
    """Paired Spanish-minus-English gap with bootstrap CI, McNemar and MDE."""
    spanish, english = aligned(run.correct((model, level, "es")), run.correct((model, level, "en")))
    interval = paired_bootstrap_ci(
        (spanish, english), difference_of_means, rng, settings.n_resamples, settings.confidence
    )
    test = mcnemar(spanish, english)
    return GapSummary(
        model=model,
        level=level,
        n_items=len(spanish),
        accuracy_es=float(spanish.mean()),
        accuracy_en=float(english.mean()),
        gap=float(spanish.mean() - english.mean()),
        ci_low=interval.low,
        ci_high=interval.high,
        es_only=test.first_only,
        en_only=test.second_only,
        p_exact=test.p_exact,
        p_mid=test.p_mid,
        mde=detectable_effect(test, len(spanish), settings),
    )


def summarise_quant_effect(
    key: CellKey,
    reference_level: QuantLevel,
    run: ScoredRun,
    rng: np.random.Generator,
    settings: ReportSettings,
) -> QuantEffect:
    """Paired accuracy change from ``reference_level`` to the level of ``key``."""
    model, level, language = key
    quantised, reference = aligned(
        run.correct(key), run.correct((model, reference_level, language))
    )
    interval = paired_bootstrap_ci(
        (quantised, reference), difference_of_means, rng, settings.n_resamples, settings.confidence
    )
    test = mcnemar(quantised, reference)
    return QuantEffect(
        model=model,
        level=level,
        reference_level=reference_level,
        language=language,
        n_items=len(quantised),
        accuracy=float(quantised.mean()),
        reference_accuracy=float(reference.mean()),
        change=float(quantised.mean() - reference.mean()),
        ci_low=interval.low,
        ci_high=interval.high,
        level_only=test.first_only,
        reference_only=test.second_only,
        p_exact=test.p_exact,
        p_mid=test.p_mid,
        mde=detectable_effect(test, len(quantised), settings),
    )


def summarise_change(
    model: str,
    levels: tuple[QuantLevel, QuantLevel],
    run: ScoredRun,
    rng: np.random.Generator,
    settings: ReportSettings,
) -> GapChange:
    """Gap at ``levels[0]`` minus gap at the reference ``levels[1]``, on shared items."""
    level, reference = levels
    columns = aligned(
        *(
            run.correct((model, lv, language))
            for lv in (level, reference)
            for language in ("es", "en")
        )
    )
    interval = paired_bootstrap_ci(
        columns, difference_of_differences, rng, settings.n_resamples, settings.confidence
    )
    change = difference_of_differences(*(c.astype(np.float64)[np.newaxis] for c in columns))
    return GapChange(
        model, level, reference, len(columns[0]), float(change[0]), interval.low, interval.high
    )


def paired_levels(cells: Mapping[CellKey, object]) -> dict[str, list[QuantLevel]]:
    """Levels with both languages present, per model, most precise first."""
    levels: dict[str, list[QuantLevel]] = {}
    for model, level, language in cells:
        if language == "es" and (model, level, "en") in cells:
            levels.setdefault(model, []).append(level)
    return {m: sorted(lv, key=PRECISION_ORDER.index) for m, lv in sorted(levels.items())}


@dataclass(frozen=True)
class Comparisons:
    """Gaps, gap changes and quantisation effects under one scoring rule."""

    gaps: list[GapSummary]
    changes: list[GapChange]
    quant_effects: list[QuantEffect]


@dataclass(frozen=True)
class Report:
    """Per-cell summaries, the comparisons under both rules, and the untruncated effects.

    ``untruncated_quant_effects`` are strict quantisation effects on the items
    untruncated at both levels; ``n_items`` counts the items kept.
    """

    cells: list[CellSummary]
    strict: Comparisons
    lenient: Comparisons
    untruncated_quant_effects: list[QuantEffect]


def compare(run: ScoredRun, rng: np.random.Generator, settings: ReportSettings) -> Comparisons:
    """Gaps and gap changes per model, then every quantisation effect, in a fixed order.

    Quantisation effects are drawn last, so adding them left the gap and
    gap-change intervals of earlier reports unchanged.
    """
    gaps, changes = [], []
    levels_by_model = paired_levels(run.cells)
    for model, levels in levels_by_model.items():
        gaps += [summarise_gap(model, level, run, rng, settings) for level in levels]
        changes += [
            summarise_change(model, (level, levels[0]), run, rng, settings) for level in levels[1:]
        ]
    return Comparisons(gaps, changes, quant_effects(run, levels_by_model, rng, settings))


def quant_effects(
    run: ScoredRun,
    levels_by_model: Mapping[str, Sequence[QuantLevel]],
    rng: np.random.Generator,
    settings: ReportSettings,
) -> list[QuantEffect]:
    """Every level against the most precise level of its model, in each language."""
    return [
        summarise_quant_effect((model, level, language), levels[0], run, rng, settings)
        for model, levels in levels_by_model.items()
        for level in levels[1:]
        for language in LANGUAGES
    ]


def build_report(cells: Mapping[CellKey, Sequence[ItemRecord]], settings: ReportSettings) -> Report:
    """Compute every summary from one generator seeded with ``settings.seed``.

    The draw order is cells, strict comparisons, lenient comparisons, then
    the untruncated quantisation effects, so each later check leaves every
    earlier interval unchanged.
    """
    rng = np.random.default_rng(settings.seed)
    cell_rows = [summarise_cell(key, cells[key], rng, settings) for key in sorted(cells)]
    strict = compare(ScoredRun(cells, strict_correct), rng, settings)
    lenient = compare(ScoredRun(cells, lenient_correct), rng, settings)
    complete = ScoredRun(untruncated(cells), strict_correct)
    untruncated_effects = quant_effects(complete, paired_levels(cells), rng, settings)
    return Report(cell_rows, strict, lenient, untruncated_effects)


SummaryRow = CellSummary | GapSummary | GapChange | QuantEffect


def write_csv(path: Path, rows: Sequence[SummaryRow], row_type: type[SummaryRow]) -> None:
    """Write dataclass rows to ``path`` with a header taken from ``row_type``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=[f.name for f in fields(row_type)], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def write_comparisons(run_dir: Path, prefix: str, comparisons: Comparisons) -> None:
    """Write the gap, gap-change and quantisation-effect CSVs, file names prefixed."""
    write_csv(run_dir / f"{prefix}gaps.csv", comparisons.gaps, GapSummary)
    write_csv(run_dir / f"{prefix}gap_changes.csv", comparisons.changes, GapChange)
    write_csv(run_dir / f"{prefix}quant_effects.csv", comparisons.quant_effects, QuantEffect)


def points(value: float) -> str:
    """Format a proportion as signed percentage points with one decimal."""
    return f"{100 * value:+.1f}"


def headline_markdown(report: Report, confidence: float) -> str:
    """Markdown table of accuracies, gaps, CIs, McNemar p-values and MDE."""
    level = round(100 * confidence)
    lines = [
        f"| Model | Quantisation | n | English | Spanish | Gap (es - en, pp) | {level} % CI (pp) "
        "| McNemar mid-p | MDE (pp) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for gap in report.strict.gaps:
        mde = "n/a" if gap.mde is None else f"{100 * gap.mde:.1f}"
        lines.append(
            f"| {gap.model} | {gap.level} | {gap.n_items} | {100 * gap.accuracy_en:.1f} % "
            f"| {100 * gap.accuracy_es:.1f} % | {points(gap.gap)} "
            f"| [{points(gap.ci_low)}, {points(gap.ci_high)}] | {gap.p_mid:.3g} | {mde} |"
        )
    return "\n".join(lines) + "\n"


def plot_gaps(gaps: Sequence[GapSummary], path: Path) -> None:
    """Gap with CI per quantisation level, one series per model."""
    figure = Figure(figsize=(6.4, 3.8), dpi=150)
    axis = figure.subplots()
    models = list(dict.fromkeys(gap.model for gap in gaps))
    levels = sorted({gap.level for gap in gaps}, key=PRECISION_ORDER.index)
    offsets = np.linspace(-0.12, 0.12, len(models)) if len(models) > 1 else [0.0]
    for index, model in enumerate(models):
        rows = [gap for gap in gaps if gap.model == model]
        x = [levels.index(gap.level) + offsets[index] for gap in rows]
        y = [100 * gap.gap for gap in rows]
        errors = [
            [y_ - 100 * g.ci_low for y_, g in zip(y, rows, strict=True)],
            [100 * g.ci_high - y_ for y_, g in zip(y, rows, strict=True)],
        ]
        axis.errorbar(
            x,
            y,
            yerr=errors,
            label=model,
            color=SERIES_COLOURS[index],
            marker=SERIES_MARKERS[index],
            markersize=6,
            linewidth=2,
            capsize=3,
        )
    axis.axhline(0.0, color="#999999", linewidth=1)
    axis.set_xticks(range(len(levels)), levels)
    axis.set_xlabel("GGUF quantisation level")
    axis.set_ylabel("Spanish - English accuracy (pp)")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    axis.set_xlim(-0.5, len(levels) - 0.5)
    if len(models) > 1:
        axis.legend(frameon=False, fontsize=8)
    else:
        axis.set_title(models[0], fontsize=9, loc="left")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)


def write_report(run_dir: Path, figure_path: Path, settings: ReportSettings) -> Report:
    """Compute the report for ``run_dir`` and write CSVs, Markdown and figure.

    Raises
    ------
    FileNotFoundError
        If ``run_dir`` holds no cell records.
    """
    cells = load_run(run_dir)
    if not cells:
        raise FileNotFoundError(f"no cell records under {run_dir}")
    report = build_report(cells, settings)
    write_csv(run_dir / "cells.csv", report.cells, CellSummary)
    write_comparisons(run_dir, "", report.strict)
    write_comparisons(run_dir, "lenient_", report.lenient)
    write_csv(
        run_dir / "quant_effects_untruncated.csv", report.untruncated_quant_effects, QuantEffect
    )
    (run_dir / "headline.md").write_text(
        headline_markdown(report, settings.confidence), encoding="utf-8"
    )
    plot_gaps(report.strict.gaps, figure_path)
    return report
