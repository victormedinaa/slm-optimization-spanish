import json
from pathlib import Path

import pytest

from slm_es.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def run_smoke(tmp_path: Path, output: str) -> Path:
    config = (REPO_ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8")
    config_path = tmp_path / f"{output}.yaml"
    config_path.write_text(config.replace("output_dir: runs", f"output_dir: {output}"))
    main(["generate", "--config", str(config_path)])
    return Path(output) / "smoke"


def without_timing(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [{key: value for key, value in row.items() if key != "seconds"} for row in rows]


def test_smoke_config_runs_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    run_dir = run_smoke(tmp_path, str(tmp_path / "first"))
    replies = read_jsonl(run_dir / "replies.jsonl")
    assert [(row["item_id"], row["language"]) for row in replies] == [
        ("smoke-001", "es"),
        ("smoke-001", "en"),
        ("smoke-002", "es"),
        ("smoke-002", "en"),
    ]
    assert [row["truncated"] for row in replies] == [False, False, False, True]
    metadata = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert metadata["seed"] == 0
    assert metadata["config"]["name"] == "smoke"


def test_smoke_replies_are_deterministic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    first = run_smoke(tmp_path, str(tmp_path / "first"))
    second = run_smoke(tmp_path, str(tmp_path / "second"))
    assert without_timing(read_jsonl(first / "replies.jsonl")) == without_timing(
        read_jsonl(second / "replies.jsonl")
    )


def test_help_lists_the_generate_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "generate" in capsys.readouterr().out


def test_missing_config_exits_with_a_message(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="config file not found"):
        main(["generate", "--config", str(tmp_path / "absent.yaml")])
