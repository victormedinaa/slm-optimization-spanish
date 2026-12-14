"""Command-line entry point and composition root."""

import argparse
import logging
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import URLError

from pydantic import ValidationError

from slm_es.config import (
    ConfigError,
    QuantisationConfig,
    ReplayRuntimeConfig,
    RunConfig,
    load_config,
)
from slm_es.generation import CellSettings, StaleResultsError, evaluate_grid
from slm_es.items import Item, ItemFileError, read_items, write_items
from slm_es.metadata import collect_run_metadata, write_run_metadata
from slm_es.mgsm import (
    MGSM_COMMIT,
    PINNED_MGSM,
    ChecksumError,
    MgsmFormatError,
    ParallelItemsError,
    load_mgsm,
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
from slm_es.transport import UrllibJsonClient, fetch_bytes

logger = logging.getLogger(__name__)

DEFAULT_RESAMPLES = 10_000
CONFIDENCE = 0.95
MCNEMAR_ALPHA = 0.05
TARGET_POWER = 0.8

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
        help="Download the Spanish and English MGSM test files at the pinned commit, "
        "verify their SHA-256 and write parallel items as JSON Lines.",
    )
    fetch.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/mgsm/raw"),
        help="Where the verified TSV files are kept (default: data/mgsm/raw).",
    )
    fetch.add_argument(
        "--output",
        type=Path,
        default=Path("data/mgsm/items.jsonl"),
        help="Items file to write (default: data/mgsm/items.jsonl).",
    )
    report = commands.add_parser(
        "report",
        help="Compute accuracies, paired gaps, McNemar tests and bootstrap CIs for a run "
        "and write cells.csv, gaps.csv, gap_changes.csv, headline.md and a figure.",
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
    return parser


def run_report(run_dir: Path, figure: Path | None, resamples: int, seed: int) -> None:
    """Write the statistics and figure of one run."""
    settings = ReportSettings(resamples, CONFIDENCE, MCNEMAR_ALPHA, TARGET_POWER, seed)
    report = write_report(run_dir, figure or run_dir / "gap_vs_quant.png", settings)
    logger.info(
        "%d cells, %d gaps, %d gap changes written to %s",
        len(report.cells),
        len(report.gaps),
        len(report.changes),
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


def run_evaluate(config: RunConfig, repo_dir: Path, limit: int | None) -> Path:
    """Evaluate the grid of ``config`` and return the run directory."""
    run_dir = config.output_dir / config.name
    write_run_metadata(run_dir, collect_run_metadata(config, repo_dir, datetime.now(UTC)))
    items = first_items(read_items(config.items_path, config.languages), limit)
    settings = CellSettings(config.generation.max_new_tokens, time.perf_counter)
    added = evaluate_grid(config, items, lambda q: build_runtime(config, q), settings)
    logger.info("added %d records under %s", added, run_dir)
    return run_dir


def run_fetch_mgsm(raw_dir: Path, output: Path) -> Path:
    """Download, verify and convert MGSM; return the items file path."""
    items = load_mgsm(PINNED_MGSM, ("es", "en"), raw_dir, fetch_bytes)
    count = write_items(output, items)
    logger.info("wrote %d MGSM items (commit %s) to %s", count, MGSM_COMMIT, output)
    return output


def main(argv: Sequence[str] | None = None) -> None:
    """Parse arguments and dispatch to the chosen command."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    try:
        if args.command == "fetch-mgsm":
            run_fetch_mgsm(args.raw_dir, args.output)
        elif args.command == "report":
            run_report(args.run_dir, args.figure, args.resamples, args.seed)
        elif args.command == "evaluate":
            run_evaluate(load_config(args.config), Path.cwd(), args.limit)
    except USER_ERRORS as error:
        raise SystemExit(f"slm-es: error: {error}") from error
