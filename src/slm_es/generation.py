"""Query a runtime for every item and store each reply as one JSON line."""

import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from slm_es.config import Language
from slm_es.items import Item
from slm_es.runtime import Runtime

REPLIES_FILENAME = "replies.jsonl"


@dataclass(frozen=True)
class ReplyRecord:
    """One auditable model reply; ``seconds`` is wall-clock time for the call."""

    item_id: str
    language: Language
    prompt: str
    reply: str
    tokens: int
    truncated: bool
    seconds: float


def generate_replies(
    items: Iterable[Item],
    runtime: Runtime,
    max_new_tokens: int,
    timer: Callable[[], float],
) -> Iterator[ReplyRecord]:
    """Yield one record per item, timing each runtime call with ``timer``."""
    for item in items:
        start = timer()
        completion = runtime.complete(item.question, max_new_tokens)
        yield ReplyRecord(
            item_id=item.item_id,
            language=item.language,
            prompt=item.question,
            reply=completion.text,
            tokens=completion.tokens,
            truncated=completion.truncated,
            seconds=timer() - start,
        )


def write_replies(path: Path, records: Iterable[ReplyRecord]) -> int:
    """Write records as JSON Lines to ``path`` and return how many were written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
            count += 1
    return count
