"""Command-line entry point and composition root."""

import argparse
import logging
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import URLError

from pydantic import ValidationError

from slm_es.config import ConfigError, RunConfig, load_config
from slm_es.generation import REPLIES_FILENAME, generate_replies, write_replies
from slm_es.items import ItemFileError, read_items, write_items
from slm_es.metadata import collect_run_metadata, write_run_metadata
from slm_es.mgsm import (
    MGSM_COMMIT,
    PINNED_MGSM,
    ChecksumError,
    MgsmFormatError,
    ParallelItemsError,
    load_mgsm,
)
from slm_es.runtime import ReplayRuntime
from slm_es.transport import fetch_bytes

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Return the ``slm-es`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="slm-es",
        description="Spanish-versus-English MGSM evaluation of small instruct models.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser(
        "generate",
        help="Query the configured runtime for every item and write replies plus run.json.",
    )
    generate.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Run config YAML, for example configs/smoke.yaml. Paths inside it are "
        "relative to the current directory.",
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
    return parser


def run_fetch_mgsm(raw_dir: Path, output: Path) -> Path:
    """Download, verify and convert MGSM; return the items file path."""
    items = load_mgsm(PINNED_MGSM, ("es", "en"), raw_dir, fetch_bytes)
    count = write_items(output, items)
    logger.info("wrote %d MGSM items (commit %s) to %s", count, MGSM_COMMIT, output)
    return output


def run_generate(config: RunConfig, repo_dir: Path) -> Path:
    """Run one generation pass and return the run directory."""
    run_dir = config.output_dir / config.name
    record = collect_run_metadata(config, repo_dir, datetime.now(UTC))
    write_run_metadata(run_dir, record)
    items = read_items(config.items_path, config.languages)
    runtime = ReplayRuntime.from_jsonl(config.runtime.replies_path)
    replies = generate_replies(items, runtime, config.generation.max_new_tokens, time.perf_counter)
    count = write_replies(run_dir / REPLIES_FILENAME, replies)
    logger.info("wrote %d replies to %s", count, run_dir / REPLIES_FILENAME)
    return run_dir


def main(argv: Sequence[str] | None = None) -> None:
    """Parse arguments and dispatch to the chosen command."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    try:
        if args.command == "fetch-mgsm":
            run_fetch_mgsm(args.raw_dir, args.output)
        else:
            run_generate(load_config(args.config), Path.cwd())
    except (
        ConfigError,
        ItemFileError,
        FileNotFoundError,
        ValidationError,
        ChecksumError,
        MgsmFormatError,
        ParallelItemsError,
        URLError,
    ) as error:
        raise SystemExit(f"slm-es: error: {error}") from error
