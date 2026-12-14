import json
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from slm_es.config import OllamaRuntimeConfig, QuantisationConfig
from slm_es.runtime import (
    MissingReplyError,
    ModelDigestError,
    ModelNotAvailableError,
    OllamaResponseError,
    OllamaRuntime,
    ReplayRuntime,
    verify_ollama_model,
)
from slm_es.transport import JsonObject

words = st.lists(st.text(alphabet="abc123", min_size=1, max_size=5), min_size=1, max_size=30)


@given(reply_words=words, limit=st.integers(min_value=1, max_value=40))
def test_completion_never_exceeds_the_token_limit(reply_words: list[str], limit: int) -> None:
    completion = ReplayRuntime({"p": " ".join(reply_words)}).complete("p", limit)
    assert completion.tokens == min(limit, len(reply_words))
    assert completion.truncated == (len(reply_words) > limit)
    assert completion.text.split() == reply_words[:limit]


def test_unknown_prompt_raises() -> None:
    with pytest.raises(MissingReplyError):
        ReplayRuntime({"p": "r"}).complete("other", 4)


def test_replay_file_is_filtered_by_tag(tmp_path: Path) -> None:
    path = tmp_path / "replies.jsonl"
    rows = [
        {"tag": "a", "prompt": "p", "reply": "from a"},
        {"tag": "b", "prompt": "p", "reply": "b"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert ReplayRuntime.from_jsonl(path, "a").complete("p", 10).text == "from a"


SHA = "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"
TAG = "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M"
CONFIG = OllamaRuntimeConfig(
    kind="ollama", num_thread=4, num_ctx=2048, request_timeout_seconds=60.0
)


class FakeOllama:
    """Answers the Ollama HTTP endpoints from canned JSON and records requests."""

    def __init__(self, chat_reply: JsonObject, blob_sha: str = SHA) -> None:
        self.chat_reply = chat_reply
        self.blob_sha = blob_sha
        self.posts: list[tuple[str, JsonObject]] = []

    def get(self, url: str) -> JsonObject:
        if url.endswith("/api/tags"):
            return {"models": [{"name": TAG}]}
        if url.endswith("/api/version"):
            return {"version": "0.40.22"}
        raise AssertionError(url)

    def post(self, url: str, payload: JsonObject) -> JsonObject:
        self.posts.append((url, payload))
        if url.endswith("/api/show"):
            modelfile = f"FROM /models/blobs/sha256-{self.blob_sha}\nTEMPLATE x"
            return {"modelfile": modelfile, "template": "x", "template_source": "go_template"}
        if url.endswith("/api/chat"):
            return self.chat_reply
        raise AssertionError(url)


def chat_reply(content: str, done_reason: str = "stop") -> JsonObject:
    return {
        "message": {"role": "assistant", "content": content},
        "eval_count": 12,
        "done_reason": done_reason,
    }


def quantisation(tag: str = TAG) -> QuantisationConfig:
    return QuantisationConfig(level="Q4_K_M", tag=tag, sha256=SHA)


def test_verification_records_version_digest_and_template() -> None:
    provenance = verify_ollama_model(FakeOllama(chat_reply("x")), CONFIG, quantisation())
    assert provenance["ollama_version"] == "0.40.22"
    assert provenance["gguf_sha256"] == SHA
    assert provenance["template_source"] == "go_template"
    assert provenance["num_thread"] == "4"


def test_wrong_blob_digest_is_rejected() -> None:
    with pytest.raises(ModelDigestError):
        verify_ollama_model(FakeOllama(chat_reply("x"), blob_sha="f" * 64), CONFIG, quantisation())


def test_missing_model_names_the_pull_command() -> None:
    with pytest.raises(ModelNotAvailableError, match="ollama pull other"):
        verify_ollama_model(FakeOllama(chat_reply("x")), CONFIG, quantisation("other"))


def runtime(fake: FakeOllama) -> OllamaRuntime:
    return OllamaRuntime(fake, CONFIG, TAG, seed=3, provenance={"runtime": "ollama"})


def test_chat_request_is_greedy_and_capped() -> None:
    fake = FakeOllama(chat_reply("Final answer: 18"))
    completion = runtime(fake).complete("prompt", 512)
    url, payload = fake.posts[-1]
    assert url == "http://localhost:11434/api/chat"
    assert payload["messages"] == [{"role": "user", "content": "prompt"}]
    assert payload["options"] == {
        "temperature": 0,
        "top_k": 1,
        "seed": 3,
        "num_predict": 512,
        "num_thread": 4,
        "num_ctx": 2048,
    }
    assert (completion.text, completion.tokens, completion.truncated) == (
        "Final answer: 18",
        12,
        False,
    )


def test_length_stop_marks_truncation() -> None:
    assert runtime(FakeOllama(chat_reply("Final", done_reason="length"))).complete("p", 8).truncated


def test_reply_without_message_is_an_error() -> None:
    with pytest.raises(OllamaResponseError):
        runtime(FakeOllama({"error": "model crashed"})).complete("p", 8)
