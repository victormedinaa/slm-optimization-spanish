"""Text-generation runtimes behind one small interface.

The ``Runtime`` protocol is the seam between the evaluation loop and the
process that runs a model. ``ReplayRuntime`` serves recorded replies so the
smoke config and the tests run without a model; ``OllamaRuntime`` talks to an
Ollama server, which runs GGUF files through llama.cpp.
"""

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from slm_es.config import OllamaRuntimeConfig, QuantisationConfig
from slm_es.transport import JsonClient, JsonObject


@dataclass(frozen=True)
class Completion:
    """A runtime reply; ``truncated`` is true when ``max_new_tokens`` cut it short."""

    text: str
    tokens: int
    truncated: bool


class Runtime(Protocol):
    """Anything that turns a prompt into a bounded completion and can describe itself."""

    def complete(self, prompt: str, max_new_tokens: int) -> Completion:
        """Return the reply to ``prompt`` using at most ``max_new_tokens`` tokens."""
        ...

    def describe(self) -> dict[str, str]:
        """Return provenance to store next to the outputs (versions, digests, threads)."""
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
    def from_jsonl(cls, path: Path, tag: str) -> "ReplayRuntime":
        """Load the ``{"tag", "prompt", "reply"}`` lines of ``path`` recorded for ``tag``."""
        if not path.is_file():
            raise FileNotFoundError(f"replies file not found: {path}")
        lines = path.read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines if line.strip()]
        return cls({str(r["prompt"]): str(r["reply"]) for r in records if r["tag"] == tag})

    def complete(self, prompt: str, max_new_tokens: int) -> Completion:
        """Return the recorded reply, cut to ``max_new_tokens`` words."""
        if prompt not in self._replies:
            raise MissingReplyError(f"no recorded reply for prompt: {prompt[:80]!r}")
        words = self._replies[prompt].split()
        kept = words[:max_new_tokens]
        return Completion(text=" ".join(kept), tokens=len(kept), truncated=len(words) > len(kept))

    def describe(self) -> dict[str, str]:
        """Identify the runtime as a replay."""
        return {"runtime": "replay"}


class ModelNotAvailableError(RuntimeError):
    """Raised when the Ollama server does not hold the requested model tag."""


class ModelDigestError(RuntimeError):
    """Raised when the GGUF blob behind a tag does not have the pinned SHA-256."""


class OllamaResponseError(RuntimeError):
    """Raised when an Ollama reply lacks a field the harness needs."""


_BLOB_DIGEST = re.compile(r"^FROM \S*sha256-([0-9a-f]{64})\s*$", re.MULTILINE)
LENGTH_STOP = "length"


def verify_ollama_model(
    client: JsonClient, config: OllamaRuntimeConfig, quantisation: QuantisationConfig
) -> dict[str, str]:
    """Check that the tag is pulled and its GGUF blob has the pinned SHA-256.

    Returns provenance for the results: Ollama version, tag, GGUF SHA-256,
    chat-template source and SHA-256, thread count and context size.

    Raises
    ------
    ModelNotAvailableError
        If the server does not list the tag.
    ModelDigestError
        If the blob digest differs from the pinned one.
    """
    tag = quantisation.tag
    listed = client.get(f"{config.base_url}/api/tags")
    if tag not in {str(model.get("name")) for model in _objects(listed.get("models"))}:
        raise ModelNotAvailableError(f"model {tag} is not pulled; run: ollama pull {tag}")
    shown = client.post(f"{config.base_url}/api/show", {"model": tag})
    digest = _BLOB_DIGEST.search(str(shown.get("modelfile", "")))
    found = None if digest is None else digest.group(1)
    if found != quantisation.sha256:
        raise ModelDigestError(f"{tag}: GGUF SHA-256 {found}, expected {quantisation.sha256}")
    template = str(shown.get("template", ""))
    return {
        "runtime": "ollama",
        "ollama_version": str(client.get(f"{config.base_url}/api/version").get("version")),
        "tag": tag,
        "gguf_sha256": quantisation.sha256,
        "template_source": str(shown.get("template_source", "unknown")),
        "template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
        "num_thread": str(config.num_thread),
        "num_ctx": str(config.num_ctx),
    }


@dataclass(frozen=True)
class OllamaRuntime:
    """Greedy chat completions from one verified model tag on an Ollama server.

    Decoding uses ``temperature=0`` and ``top_k=1`` (greedy), a fixed seed and
    a fixed thread count. Ollama applies the chat template stored with the
    model. A reply that stops with ``done_reason == "length"`` hit
    ``max_new_tokens``. Build it with the provenance returned by
    :func:`verify_ollama_model`.
    """

    client: JsonClient
    config: OllamaRuntimeConfig
    tag: str
    seed: int
    provenance: Mapping[str, str]

    def describe(self) -> dict[str, str]:
        """Return the provenance recorded at verification."""
        return dict(self.provenance)

    def complete(self, prompt: str, max_new_tokens: int) -> Completion:
        """Send one user message and return the greedy reply.

        Raises
        ------
        OllamaResponseError
            If the reply has no message or no generated-token count.
        """
        reply = self.client.post(
            f"{self.config.base_url}/api/chat", self._payload(prompt, max_new_tokens)
        )
        message = reply.get("message")
        tokens = reply.get("eval_count")
        if not isinstance(message, dict) or not isinstance(tokens, int):
            raise OllamaResponseError(f"unexpected reply from Ollama with keys {sorted(reply)}")
        return Completion(
            text=str(message.get("content", "")),
            tokens=tokens,
            truncated=reply.get("done_reason") == LENGTH_STOP,
        )

    def _payload(self, prompt: str, max_new_tokens: int) -> JsonObject:
        return {
            "model": self.tag,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {
                "temperature": 0,
                "top_k": 1,
                "seed": self.seed,
                "num_predict": max_new_tokens,
                "num_thread": self.config.num_thread,
                "num_ctx": self.config.num_ctx,
            },
        }


def _objects(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    return [entry for entry in value if isinstance(entry, dict)]
