import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from slm_es.config import RunConfig
from slm_es.metadata import (
    collect_report_metadata,
    collect_run_metadata,
    cpu_model,
    file_digests,
    read_git_state,
    write_report_metadata,
    write_run_metadata,
)

STARTED_AT = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q")
    (tmp_path / "tracked.txt").write_text("a", encoding="utf-8")
    git(tmp_path, "add", "tracked.txt")
    git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def test_clean_repo_reports_sha(repo: Path) -> None:
    state = read_git_state(repo)
    assert state.sha is not None
    assert len(state.sha) == 40
    assert not state.dirty


def test_modified_tracked_file_marks_dirty(repo: Path) -> None:
    (repo / "tracked.txt").write_text("b", encoding="utf-8")
    assert read_git_state(repo).dirty


def test_outside_git_has_no_sha(tmp_path: Path) -> None:
    state = read_git_state(tmp_path)
    assert state.sha is None


def test_written_metadata_holds_config_seed_and_versions(
    repo: Path, config_dict: dict[str, object]
) -> None:
    config = RunConfig.model_validate(config_dict)
    record = collect_run_metadata(config, repo, STARTED_AT)
    path = write_run_metadata(repo / "out", record)
    written = json.loads(path.read_text(encoding="utf-8"))
    assert RunConfig.model_validate(written["config"]) == config
    assert written["seed"] == 7
    assert written["started_at"] == "2026-01-02T03:04:05+00:00"
    assert written["git"]["sha"] == read_git_state(repo).sha
    assert "pydantic" in {name.lower() for name in written["packages"]}


def test_report_metadata_records_input_digests_and_commit(repo: Path) -> None:
    cell = repo / "m" / "Q8_0" / "es.jsonl"
    cell.parent.mkdir(parents=True)
    cell.write_bytes(b"abc")
    inputs = file_digests(repo, [cell])
    record = collect_report_metadata({"seed": 0}, inputs, repo, STARTED_AT)
    written = json.loads(write_report_metadata(repo, record).read_text(encoding="utf-8"))
    assert written["inputs"] == {
        "m/Q8_0/es.jsonl": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    }
    assert written["git"] == {"sha": read_git_state(repo).sha, "dirty": False}
    assert written["settings"] == {"seed": 0}


def test_cpu_model_is_read_from_cpuinfo(tmp_path: Path) -> None:
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\nmodel name\t: Example CPU 9000\n", encoding="utf-8")
    assert cpu_model(cpuinfo) == "Example CPU 9000"
