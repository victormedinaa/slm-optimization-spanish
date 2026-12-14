"""Resumable evaluation of one grid cell: a model file in one language.

Every item becomes one JSON line holding the prompt, raw reply, extracted
answer, gold answer, verdict, generated tokens and wall-clock seconds, so any
reported number can be traced back to the replies behind it. Lines are
appended and flushed one at a time; a rerun skips items already on disk and
refuses to mix outputs produced from a different prompt.
"""

import json
import logging
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from slm_es.config import Language, QuantisationConfig, QuantLevel, RunConfig
from slm_es.items import Item
from slm_es.prompts import render_prompt
from slm_es.runtime import Runtime
from slm_es.verifier import score_completion

logger = logging.getLogger(__name__)

Timer = Callable[[], float]


@dataclass(frozen=True)
class Cell:
    """One point of the grid."""

    model: str
    level: QuantLevel
    language: Language

    def path(self, run_dir: Path) -> Path:
        """Return the JSON Lines file of this cell inside ``run_dir``."""
        return run_dir / self.model / self.level / f"{self.language}.jsonl"


@dataclass(frozen=True)
class ItemRecord:
    """One auditable, scored reply; ``answer`` is the extracted value as text."""

    model: str
    level: QuantLevel
    language: Language
    item_id: str
    prompt: str
    reply: str
    answer: str | None
    gold: int
    verdict: str
    tokens: int
    truncated: bool
    seconds: float


@dataclass(frozen=True)
class CellSettings:
    """Decoding cap in tokens and the clock used to time each call."""

    max_new_tokens: int
    timer: Timer


class StaleResultsError(ValueError):
    """Raised when stored outputs were produced from a different prompt."""


def read_records(path: Path) -> list[ItemRecord]:
    """Read the complete records of a cell file; a missing file has none."""
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ItemRecord(**json.loads(line)) for line in lines if line.strip()]


def drop_partial_line(path: Path) -> None:
    """Remove a last line left without its newline by an interrupted write."""
    if not path.is_file():
        return
    content = path.read_bytes()
    if content and not content.endswith(b"\n"):
        logger.warning("dropping a partial last line in %s", path)
        path.write_bytes(content[: content.rfind(b"\n") + 1])


def pending_items(items: Iterable[Item], done: Iterable[ItemRecord]) -> list[Item]:
    """Return the items without a stored record, checking stored prompts.

    Raises
    ------
    StaleResultsError
        If a stored record's prompt differs from the prompt rendered now.
    """
    stored = {record.item_id: record.prompt for record in done}
    pending = []
    for item in items:
        prompt = render_prompt(item.question, item.language)
        if item.item_id not in stored:
            pending.append(item)
        elif stored[item.item_id] != prompt:
            raise StaleResultsError(f"{item.item_id}: stored prompt differs; use a new run name")
    return pending


def run_items(
    cell: Cell, items: Iterable[Item], runtime: Runtime, max_new_tokens: int, timer: Timer
) -> Iterator[ItemRecord]:
    """Query the runtime for each item and yield scored records."""
    for item in items:
        prompt = render_prompt(item.question, item.language)
        start = timer()
        completion = runtime.complete(prompt, max_new_tokens)
        seconds = timer() - start
        score = score_completion(completion, item.answer, item.language)
        yield ItemRecord(
            model=cell.model,
            level=cell.level,
            language=cell.language,
            item_id=item.item_id,
            prompt=prompt,
            reply=completion.text,
            answer=None if score.answer is None else str(score.answer),
            gold=item.answer,
            verdict=score.verdict.value,
            tokens=completion.tokens,
            truncated=completion.truncated,
            seconds=seconds,
        )


def append_records(path: Path, records: Iterable[ItemRecord]) -> int:
    """Append records to ``path``, flushing after each line; return how many."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
            handle.flush()
            count += 1
    return count


def evaluate_cell(
    cell: Cell, items: list[Item], runtime: Runtime, run_dir: Path, settings: CellSettings
) -> int:
    """Evaluate the items of ``cell`` not yet on disk and return how many were added."""
    path = cell.path(run_dir)
    drop_partial_line(path)
    pending = pending_items(items, read_records(path))
    records = run_items(cell, pending, runtime, settings.max_new_tokens, settings.timer)
    added = append_records(path, records)
    logger.info(
        "%s/%s/%s: %d new, %d already done",
        *asdict(cell).values(),
        added,
        len(items) - len(pending),
    )
    return added


RuntimeFactory = Callable[[QuantisationConfig], Runtime]
PROVENANCE_FILENAME = "runtime.json"


def check_provenance(directory: Path, provenance: dict[str, str]) -> None:
    """Store a runtime's provenance once; refuse to resume under a different one.

    Raises
    ------
    StaleResultsError
        If ``directory`` already holds outputs from a runtime described differently.
    """
    path = directory / PROVENANCE_FILENAME
    if path.is_file():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored != provenance:
            raise StaleResultsError(f"{path}: runtime changed from {stored} to {provenance}")
        return
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def evaluate_grid(
    config: RunConfig, items: list[Item], build_runtime: RuntimeFactory, settings: CellSettings
) -> int:
    """Evaluate every model x quantisation x language cell; return records added.

    The runtime is built once per model file and reused for both languages.
    """
    run_dir = config.output_dir / config.name
    added = 0
    for model in config.models:
        for quantisation in model.quantisations:
            runtime = build_runtime(quantisation)
            check_provenance(run_dir / model.name / quantisation.level, runtime.describe())
            for language in config.languages:
                cell = Cell(model.name, quantisation.level, language)
                cell_items = [item for item in items if item.language == language]
                added += evaluate_cell(cell, cell_items, runtime, run_dir, settings)
    return added
