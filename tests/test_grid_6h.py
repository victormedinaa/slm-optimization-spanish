from pathlib import Path

import pytest
from conftest import REPO_ROOT

from slm_es.cli import MGSM_ITEMS, load_items
from slm_es.config import MgsmItemsConfig, QuantisationConfig, load_config
from slm_es.generation import CellSettings, evaluate_grid, read_records
from slm_es.runtime import Completion

GRID_6H = REPO_ROOT / "configs" / "grid_6h.yaml"
HEADLINE = REPO_ROOT / "configs" / "headline.yaml"
EXPECTED_CELLS = {
    (model, level, language)
    for model in ("qwen2.5-0.5b-instruct", "qwen2.5-1.5b-instruct")
    for level in ("Q8_0", "Q4_K_M")
    for language in ("es", "en")
}


class FixedReplyRuntime:
    def __init__(self, caps: list[int]) -> None:
        self.caps = caps

    def complete(self, prompt: str, max_new_tokens: int) -> Completion:
        self.caps.append(max_new_tokens)
        return Completion(text="Final answer: 1", tokens=4, truncated=False)

    def describe(self) -> dict[str, str]:
        return {"runtime": "fixed"}


def test_headline_config_is_the_grid_6h_config() -> None:
    assert load_config(HEADLINE) == load_config(GRID_6H)


def test_grid_6h_expands_to_eight_cells_of_all_mgsm_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    config = load_config(GRID_6H).model_copy(update={"output_dir": tmp_path})
    caps: list[int] = []

    def build_runtime(quantisation: QuantisationConfig) -> FixedReplyRuntime:
        return FixedReplyRuntime(caps)

    settings = CellSettings(config.generation.max_new_tokens, iter(range(10**6)).__next__)
    added = evaluate_grid(config, load_items(config), build_runtime, settings)

    run_dir = tmp_path / config.name
    records_per_cell = {
        path.relative_to(run_dir).with_suffix("").parts: len(read_records(path))
        for path in run_dir.rglob("*.jsonl")
    }
    assert set(records_per_cell) == EXPECTED_CELLS
    assert set(records_per_cell.values()) == {250}
    assert added == len(EXPECTED_CELLS) * MGSM_ITEMS == 2000
    assert set(caps) == {config.generation.max_new_tokens}
    assert config.items == MgsmItemsConfig(kind="mgsm", directory=Path("data/mgsm"))
