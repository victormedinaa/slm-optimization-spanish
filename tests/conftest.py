import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ZERO_SHA = "0" * 64


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def config_dict() -> dict[str, object]:
    return {
        "name": "unit",
        "seed": 7,
        "items": {"kind": "jsonl", "path": "data/smoke/items.jsonl"},
        "languages": ["es", "en"],
        "output_dir": "runs",
        "generation": {"max_new_tokens": 16},
        "runtime": {"kind": "replay", "replies_path": "data/smoke/replies.jsonl"},
        "models": [
            {
                "name": "stub-model",
                "quantisations": [
                    {"level": "F16", "tag": "stub-model:F16", "sha256": ZERO_SHA},
                    {"level": "Q4_K_M", "tag": "stub-model:Q4_K_M", "sha256": ZERO_SHA},
                ],
            }
        ],
    }
