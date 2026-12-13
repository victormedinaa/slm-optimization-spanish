"""Command-line entry point and composition root."""

import argparse
import logging
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from slm_es.config import ConfigError, RunConfig, load_config
from slm_es.generation import REPLIES_FILENAME, generate_replies, write_replies
from slm_es.items import ItemFileError, read_items
from slm_es.metadata import collect_run_metadata, write_run_metadata
from slm_es.runtime import ReplayRuntime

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
    return parser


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
        run_generate(load_config(args.config), Path.cwd())
    except (ConfigError, ItemFileError, FileNotFoundError, ValidationError) as error:
        raise SystemExit(f"slm-es: error: {error}") from error
