import json
from pathlib import Path

import pytest

from slm_es.config import QuantisationConfig, RunConfig
from slm_es.generation import (
    Cell,
    CellSettings,
    StaleResultsError,
    check_provenance,
    evaluate_cell,
    evaluate_grid,
    read_records,
)
from slm_es.items import Item
from slm_es.runtime import Completion

ITEMS = [
    Item(item_id=f"i{n}", language="es", question=f"¿Cuánto es {n} más {n}?", answer=2 * n)
    for n in range(1, 4)
]
CELL = Cell("m", "Q4_K_M", "es")


class CountingRuntime:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, prompt: str, max_new_tokens: int) -> Completion:
        self.prompts.append(prompt)
        number = int(prompt.rsplit("es ", maxsplit=1)[-1].split(" ", maxsplit=1)[0])
        return Completion(text=f"Respuesta final: {2 * number}", tokens=3, truncated=False)

    def describe(self) -> dict[str, str]:
        return {"runtime": "counting"}


def settings() -> CellSettings:
    return CellSettings(max_new_tokens=8, timer=iter(range(1000)).__next__)


def test_records_hold_prompt_reply_answer_and_verdict(tmp_path: Path) -> None:
    evaluate_cell(CELL, ITEMS, CountingRuntime(), tmp_path, settings())
    records = read_records(CELL.path(tmp_path))
    assert [r.item_id for r in records] == ["i1", "i2", "i3"]
    assert records[0].prompt.endswith("Problema: ¿Cuánto es 1 más 1?")
    assert (records[0].answer, records[0].gold, records[0].verdict) == ("2", 2, "correct")
    assert records[0].seconds == 1


def test_resume_skips_finished_items(tmp_path: Path) -> None:
    first = CountingRuntime()
    evaluate_cell(CELL, ITEMS[:2], first, tmp_path, settings())
    second = CountingRuntime()
    added = evaluate_cell(CELL, ITEMS, second, tmp_path, settings())
    assert added == 1
    assert len(second.prompts) == 1
    assert [r.item_id for r in read_records(CELL.path(tmp_path))] == ["i1", "i2", "i3"]


def test_partial_last_line_is_dropped_and_redone(tmp_path: Path) -> None:
    evaluate_cell(CELL, ITEMS[:2], CountingRuntime(), tmp_path, settings())
    path = CELL.path(tmp_path)
    path.write_text(path.read_text(encoding="utf-8") + '{"model": "m", "lev', encoding="utf-8")
    runtime = CountingRuntime()
    evaluate_cell(CELL, ITEMS, runtime, tmp_path, settings())
    assert len(runtime.prompts) == 1
    assert len(read_records(path)) == 3


def test_changed_prompt_refuses_to_resume(tmp_path: Path) -> None:
    evaluate_cell(CELL, ITEMS[:1], CountingRuntime(), tmp_path, settings())
    path = CELL.path(tmp_path)
    record = json.loads(path.read_text(encoding="utf-8"))
    record["prompt"] = "an older template"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(StaleResultsError):
        evaluate_cell(CELL, ITEMS, CountingRuntime(), tmp_path, settings())


def test_changed_runtime_refuses_to_resume(tmp_path: Path) -> None:
    check_provenance(tmp_path, {"ollama_version": "1"})
    check_provenance(tmp_path, {"ollama_version": "1"})
    with pytest.raises(StaleResultsError):
        check_provenance(tmp_path, {"ollama_version": "2"})


def test_grid_builds_one_runtime_per_model_file(
    tmp_path: Path, config_dict: dict[str, object]
) -> None:
    config = RunConfig.model_validate(
        {**config_dict, "output_dir": str(tmp_path), "languages": ["es"]}
    )
    built: list[str] = []

    def build(quantisation: QuantisationConfig) -> CountingRuntime:
        built.append(quantisation.level)
        return CountingRuntime()

    added = evaluate_grid(config, ITEMS, build, settings())
    assert built == ["F16", "Q4_K_M"]
    assert added == 6
    assert (tmp_path / "unit" / "stub-model" / "F16" / "runtime.json").is_file()
