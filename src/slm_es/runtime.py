"""Text-generation runtimes behind one small interface.

The ``Runtime`` protocol is the seam between the evaluation loop and the
process that runs a model. ``ReplayRuntime`` serves recorded replies so the
smoke config and the tests run without a model.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Completion:
    """A runtime reply; ``truncated`` is true when ``max_new_tokens`` cut it short."""

    text: str
    tokens: int
    truncated: bool


class Runtime(Protocol):
    """Anything that turns a prompt into a bounded completion."""

    def complete(self, prompt: str, max_new_tokens: int) -> Completion:
        """Return the reply to ``prompt`` using at most ``max_new_tokens`` tokens."""
        ...


class MissingReplyError(KeyError):
    """Raised when a replay runtime has no recorded reply for a prompt."""


class ReplayRuntime:
    """Serve recorded replies keyed by the exact prompt text.

    Tokens are whitespace-separated words, so truncation at
    ``max_new_tokens`` is reproducible without a tokenizer.
    """

    def __init__(self, replies: Mapping[str, str]) -> None:
        self._replies = dict(replies)

    @classmethod
    def from_jsonl(cls, path: Path) -> "ReplayRuntime":
        """Load ``{"prompt": ..., "reply": ...}`` lines from ``path``."""
        if not path.is_file():
            raise FileNotFoundError(f"replies file not found: {path}")
        lines = path.read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines if line.strip()]
        return cls({str(record["prompt"]): str(record["reply"]) for record in records})

    def complete(self, prompt: str, max_new_tokens: int) -> Completion:
        """Return the recorded reply, cut to ``max_new_tokens`` words."""
        if prompt not in self._replies:
            raise MissingReplyError(f"no recorded reply for prompt: {prompt[:80]!r}")
        words = self._replies[prompt].split()
        kept = words[:max_new_tokens]
        return Completion(text=" ".join(kept), tokens=len(kept), truncated=len(words) > len(kept))
