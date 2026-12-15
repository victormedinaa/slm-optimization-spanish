"""Command-line entry point and composition root."""

import argparse
import logging
import time
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import URLError

from pydantic import ValidationError

from slm_es.config import (
    ConfigError,
    JsonlItemsConfig,
    Language,
    QuantisationConfig,
    ReplayRuntimeConfig,
    RunConfig,
    load_config,
)
from slm_es.generation import CellSettings, StaleResultsError, evaluate_grid
from slm_es.items import Item, ItemFileError, read_items
from slm_es.metadata import (
    METADATA_FILENAME,
    collect_report_metadata,
    collect_run_metadata,
    file_digests,
    write_report_metadata,
    write_run_metadata,
)
from slm_es.mgsm import (
    MGSM_COMMIT,
    PINNED_MGSM,
    ChecksumError,
    MgsmFormatError,
    ParallelItemsError,
    load_mgsm,
    refresh_tsv,
)
from slm_es.report import ReportSettings, write_report
from slm_es.runtime import (
    ModelDigestError,
    ModelNotAvailableError,
    OllamaRuntime,
    ReplayRuntime,
    Runtime,
    verify_ollama_model,
)
from slm_es.stats import paired_minimum_detectable_effect
from slm_es.transport import UrllibJsonClient, fetch_bytes

logger = logging.getLogger(__name__)

DEFAULT_RESAMPLES = 10_000
CONFIDENCE = 0.95
MCNEMAR_ALPHA = 0.05
TARGET_POWER = 0.8
MGSM_ITEMS = 250
MGSM_DIRECTORY = Path("data/mgsm")
MGSM_LANGUAGES: tuple[Language, ...] = ("es", "en")
DISCORDANT_RATES = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)

USER_ERRORS = (
    ConfigError,
    ItemFileError,
    FileNotFoundError,
    ValidationError,
    ChecksumError,
    MgsmFormatError,
    ParallelItemsError,
    URLError,
    StaleResultsError,
    ModelNotAvailableError,
    ModelDigestError,
)


def positive_int(text: str) -> int:
    """Parse a strictly positive integer for argparse."""
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Return the ``slm-es`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="slm-es",
        description="Spanish-versus-English MGSM evaluation of small instruct models.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser(
        "evaluate",
        help="Run every model x quantisation x language cell of a config; resumable.",
    )
    evaluate.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Run config YAML, for example configs/smoke.yaml. Paths inside it are "
        "relative to the current directory.",
    )
    evaluate.add_argument(
        "--limit",
        type=positive_int,
        default=None,
        help="Evaluate only the first N items per language (for timing passes). "
        "Default: all items.",
    )
    fetch = commands.add_parser(
        "fetch-mgsm",
        help="Optional: re-download the Spanish and English MGSM test files at the "
        "pinned commit and replace the committed copies only if their SHA-256 matches.",
    )
    fetch.add_argument(
        "--directory",
        type=Path,
        default=MGSM_DIRECTORY,
        help=f"Where the TSV files are written (default: {MGSM_DIRECTORY}).",
    )
    report = commands.add_parser(
        "report",
        help="Compute accuracies, paired gaps, McNemar tests and bootstrap CIs for a run "
        "and write cells.csv, gaps.csv, gap_changes.csv, quant_effects.csv, headline.md "
        "and a figure.",
    )
    report.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Run directory holding <model>/<level>/<language>.jsonl, for example "
        "runs/smoke or results/headline.",
    )
    report.add_argument(
        "--figure",
        type=Path,
        default=None,
        help="Where to write the gap-versus-quantisation PNG (default: "
        "<run-dir>/gap_vs_quant.png).",
    )
    report.add_argument(
        "--resamples",
        type=positive_int,
        default=DEFAULT_RESAMPLES,
        help=f"Bootstrap resamples (default: {DEFAULT_RESAMPLES}).",
    )
    report.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed of the bootstrap generator (default: 0).",
    )
    mde = commands.add_parser(
        "mde",
        help="Tabulate the minimum detectable paired accuracy difference (McNemar, "
        f"alpha {MCNEMAR_ALPHA}, power {TARGET_POWER}) for several discordant rates.",
    )
    mde.add_argument(
        "--items",
        type=positive_int,
        default=MGSM_ITEMS,
        help=f"Number of paired items (default: {MGSM_ITEMS}).",
    )
    mde.add_argument(
        "--output",
        type=Path,
        required=True,
        help="CSV file to write, for example results/mde_n250.csv.",
    )
    return parser


def run_mde(n_items: int, output: Path) -> None:
    """Write and print the minimum detectable effect for each discordant rate."""
    rows = [
        (rate, paired_minimum_detectable_effect(n_items, rate, MCNEMAR_ALPHA, TARGET_POWER))
        for rate in DISCORDANT_RATES
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = ["n_items,discordant_rate,mde_points"]
    lines += [f"{n_items},{rate:.2f},{100 * mde:.1f}" for rate, mde in rows]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def report_inputs(run_dir: Path) -> list[Path]:
    """The cell records and, when present, the run manifest that a report reads."""
    manifest = run_dir / METADATA_FILENAME
    return sorted(run_dir.glob("*/*/*.jsonl")) + ([manifest] if manifest.is_file() else [])


def run_report(run_dir: Path, figure: Path | None, resamples: int, seed: int) -> None:
    """Write the statistics, figure and ``report.json`` provenance of one run.

    The git state is read before any output is written, so regenerating
    tracked summaries that change does not mark the analysis commit dirty.
    """
    settings = ReportSettings(resamples, CONFIDENCE, MCNEMAR_ALPHA, TARGET_POWER, seed)
    figure_path = figure or run_dir / "gap_vs_quant.png"
    provenance = collect_report_metadata(
        {**asdict(settings), "figure": figure_path.as_posix()},
        file_digests(run_dir, report_inputs(run_dir)),
        Path.cwd(),
        datetime.now(UTC),
    )
    report = write_report(run_dir, figure_path, settings)
    write_report_metadata(run_dir, provenance)
    logger.info(
        "%d cells, %d gaps, %d gap changes written to %s",
        len(report.cells),
        len(report.strict.gaps),
        len(report.strict.changes),
        run_dir,
    )


def build_runtime(config: RunConfig, quantisation: QuantisationConfig) -> Runtime:
    """Construct the configured runtime for one model file."""
    runtime = config.runtime
    if isinstance(runtime, ReplayRuntimeConfig):
        return ReplayRuntime.from_jsonl(runtime.replies_path, quantisation.tag)
    client = UrllibJsonClient(runtime.request_timeout_seconds)
    provenance = verify_ollama_model(client, runtime, quantisation)
    return OllamaRuntime(client, runtime, quantisation.tag, config.seed, provenance)


def first_items(items: list[Item], limit: int | None) -> list[Item]:
    """Keep the items whose id is among the first ``limit`` distinct ids."""
    if limit is None:
        return items
    ids = list(dict.fromkeys(item.item_id for item in items))[:limit]
    return [item for item in items if item.item_id in set(ids)]


def load_items(config: RunConfig) -> list[Item]:
    """Read the items of ``config`` in its languages; MGSM files are verified first."""
    source = config.items
    if isinstance(source, JsonlItemsConfig):
        return read_items(source.path, config.languages)
    return load_mgsm(PINNED_MGSM, config.languages, source.directory)


def run_evaluate(config: RunConfig, repo_dir: Path, limit: int | None) -> Path:
    """Evaluate the grid of ``config`` and return the run directory."""
    run_dir = config.output_dir / config.name
    write_run_metadata(run_dir, collect_run_metadata(config, repo_dir, datetime.now(UTC)))
    items = first_items(load_items(config), limit)
    settings = CellSettings(config.generation.max_new_tokens, time.perf_counter)
    added = evaluate_grid(config, items, lambda q: build_runtime(config, q), settings)
    logger.info("added %d records under %s", added, run_dir)
    return run_dir


def run_fetch_mgsm(directory: Path) -> list[Item]:
    """Re-download and verify both MGSM files into ``directory``; return the parsed items."""
    for language in MGSM_LANGUAGES:
        refresh_tsv(PINNED_MGSM, language, directory, fetch_bytes)
    items = load_mgsm(PINNED_MGSM, MGSM_LANGUAGES, directory)
    logger.info("verified %d MGSM items (commit %s) in %s", len(items), MGSM_COMMIT, directory)
    return items


def main(argv: Sequence[str] | None = None) -> None:
    """Parse arguments and dispatch to the chosen command."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    try:
        if args.command == "fetch-mgsm":
            run_fetch_mgsm(args.directory)
        elif args.command == "mde":
            run_mde(args.items, args.output)
        elif args.command == "report":
            run_report(args.run_dir, args.figure, args.resamples, args.seed)
        elif args.command == "evaluate":
            run_evaluate(load_config(args.config), Path.cwd(), args.limit)
    except USER_ERRORS as error:
        raise SystemExit(f"slm-es: error: {error}") from error
