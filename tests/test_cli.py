import json
from pathlib import Path

import pytest
from conftest import REPO_ROOT, git

from slm_es.cli import main


def read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def run_smoke(tmp_path: Path, output: str, *extra: str) -> Path:
    config = (REPO_ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8")
    config_path = tmp_path / f"{output}.yaml"
    config_path.write_text(config.replace("output_dir: runs", f"output_dir: {tmp_path / output}"))
    main(["evaluate", "--config", str(config_path), *extra])
    return tmp_path / output / "smoke"


def verdicts(run_dir: Path, level: str, language: str) -> list[object]:
    return [
        row["verdict"] for row in read_jsonl(run_dir / "stub-model" / level / f"{language}.jsonl")
    ]


def without_timing(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [{key: value for key, value in row.items() if key != "seconds"} for row in rows]


@pytest.fixture(autouse=True)
def at_repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)


def test_smoke_config_runs_end_to_end(tmp_path: Path) -> None:
    run_dir = run_smoke(tmp_path, "first")
    assert verdicts(run_dir, "F16", "es") == ["correct"] * 6
    assert verdicts(run_dir, "Q4_K_M", "es") == [
        "correct",
        "wrong",
        "truncated",
        "correct",
        "ambiguous",
        "wrong",
    ]
    metadata = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert metadata["seed"] == 0
    assert metadata["config"]["name"] == "smoke"


def test_smoke_records_are_deterministic(tmp_path: Path) -> None:
    first = run_smoke(tmp_path, "first") / "stub-model" / "Q4_K_M" / "en.jsonl"
    second = run_smoke(tmp_path, "second") / "stub-model" / "Q4_K_M" / "en.jsonl"
    assert without_timing(read_jsonl(first)) == without_timing(read_jsonl(second))


def test_limit_keeps_the_first_items_per_language(tmp_path: Path) -> None:
    run_dir = run_smoke(tmp_path, "limited", "--limit", "2")
    assert len(verdicts(run_dir, "F16", "en")) == 2


def test_help_lists_the_commands(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    assert "evaluate" in out
    assert "fetch-mgsm" in out


def test_non_positive_limit_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["evaluate", "--config", "configs/smoke.yaml", "--limit", "0"])


def test_missing_config_exits_with_a_message(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="config file not found"):
        main(["evaluate", "--config", str(tmp_path / "absent.yaml")])


def test_report_runs_on_the_smoke_outputs(tmp_path: Path) -> None:
    run_dir = run_smoke(tmp_path, "reported")
    main(["report", "--run-dir", str(run_dir), "--resamples", "200"])
    assert (run_dir / "headline.md").read_text(encoding="utf-8").count("| stub-model |") == 2
    assert (run_dir / "gap_vs_quant.png").is_file()
    provenance = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    assert provenance["settings"]["n_resamples"] == 200
    assert "run.json" in provenance["inputs"]
    assert any(name.endswith(".jsonl") for name in provenance["inputs"])
    assert len(provenance["git"]["sha"]) == 40


def test_report_records_the_tree_state_before_it_rewrites_tracked_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = run_smoke(tmp_path, "tracked")
    (run_dir / "cells.csv").write_text("stale\n", encoding="utf-8")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "records")
    monkeypatch.chdir(tmp_path)
    main(["report", "--run-dir", str(run_dir), "--resamples", "200"])
    provenance = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    assert provenance["git"]["dirty"] is False
    assert (run_dir / "cells.csv").read_text(encoding="utf-8") != "stale\n"


def test_mde_table_matches_the_formula(tmp_path: Path) -> None:
    output = tmp_path / "mde.csv"
    main(["mde", "--items", "250", "--output", str(output)])
    rows = output.read_text(encoding="utf-8").splitlines()
    assert rows[0] == "n_items,discordant_rate,mde_points"
    assert "250,0.20,7.9" in rows
