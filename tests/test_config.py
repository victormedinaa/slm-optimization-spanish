from pathlib import Path

import pytest
import yaml
from conftest import REPO_ROOT, ZERO_SHA
from pydantic import ValidationError

from slm_es.config import ConfigError, OllamaRuntimeConfig, RunConfig, load_config


def write_yaml(tmp_path: Path, content: object) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    return path


def test_valid_config_round_trips(tmp_path: Path, config_dict: dict[str, object]) -> None:
    config = load_config(write_yaml(tmp_path, config_dict))
    assert config.languages == ("es", "en")
    assert [q.level for q in config.models[0].quantisations] == ["F16", "Q4_K_M"]
    assert RunConfig.model_validate(config.model_dump(mode="json")) == config


def test_ollama_runtime_is_selected_by_kind(config_dict: dict[str, object]) -> None:
    runtime = {"kind": "ollama", "num_thread": 4, "num_ctx": 2048, "request_timeout_seconds": 60}
    config = RunConfig.model_validate({**config_dict, "runtime": runtime})
    assert isinstance(config.runtime, OllamaRuntimeConfig)
    assert config.runtime.base_url == "http://localhost:11434"


def quantisation(level: str, sha: str = ZERO_SHA) -> dict[str, str]:
    return {"level": level, "tag": "t", "sha256": sha}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("languages", ["fr"]),
        ("languages", []),
        ("seed", -1),
        ("name", "has space"),
        ("generation", {"max_new_tokens": 0}),
        ("runtime", {"kind": "vllm", "replies_path": "x"}),
        ("unknown_field", 1),
        ("models", []),
        ("models", [{"name": "m", "quantisations": [quantisation("Q3")]}]),
        ("models", [{"name": "m", "quantisations": [quantisation("F16", "abc")]}]),
        ("models", [{"name": "m", "quantisations": [quantisation("F16"), quantisation("F16")]}]),
        (
            "models",
            [
                {"name": "m", "quantisations": [quantisation("F16")]},
                {"name": "m", "quantisations": [quantisation("Q8_0")]},
            ],
        ),
    ],
)
def test_invalid_field_is_rejected(
    tmp_path: Path, config_dict: dict[str, object], field: str, value: object
) -> None:
    with pytest.raises(ValidationError):
        load_config(write_yaml(tmp_path, {**config_dict, field: value}))


def test_missing_file_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "absent.yaml")


def test_non_mapping_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="mapping"):
        load_config(write_yaml(tmp_path, ["a", "b"]))


@pytest.mark.parametrize("path", sorted((REPO_ROOT / "configs").glob("*.yaml")), ids=str)
def test_shipped_configs_validate(path: Path) -> None:
    load_config(path)
