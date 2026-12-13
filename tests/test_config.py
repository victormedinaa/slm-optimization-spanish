from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from slm_es.config import ConfigError, RunConfig, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]

VALID = {
    "name": "smoke",
    "seed": 0,
    "items_path": "data/smoke/items.jsonl",
    "languages": ["es", "en"],
    "output_dir": "runs",
    "generation": {"max_new_tokens": 16},
    "runtime": {"kind": "replay", "replies_path": "data/smoke/replies.jsonl"},
}


def write_yaml(tmp_path: Path, content: object) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    return path


def test_valid_config_round_trips(tmp_path: Path) -> None:
    config = load_config(write_yaml(tmp_path, VALID))
    assert config.languages == ("es", "en")
    assert config.runtime.replies_path == Path("data/smoke/replies.jsonl")
    assert RunConfig.model_validate(config.model_dump(mode="json")) == config


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("languages", ["fr"]),
        ("languages", []),
        ("seed", -1),
        ("name", "has space"),
        ("generation", {"max_new_tokens": 0}),
        ("runtime", {"kind": "ollama", "replies_path": "x"}),
        ("unknown_field", 1),
    ],
)
def test_invalid_field_is_rejected(tmp_path: Path, field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        load_config(write_yaml(tmp_path, {**VALID, field: value}))


def test_missing_file_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "absent.yaml")


def test_non_mapping_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="mapping"):
        load_config(write_yaml(tmp_path, ["a", "b"]))


def test_shipped_configs_validate() -> None:
    for path in sorted((REPO_ROOT / "configs").glob("*.yaml")):
        load_config(path)
