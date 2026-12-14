"""Provenance written next to every run's outputs.

Each run records the resolved config, the git commit and whether the tree
was dirty, the seed, the interpreter, the CPU model, and the version of
every installed distribution, so a results file can be traced back to the
exact code and environment that produced it.
"""

import json
import platform
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib import metadata
from pathlib import Path

from slm_es.config import RunConfig

METADATA_FILENAME = "run.json"


@dataclass(frozen=True)
class GitState:
    """Commit of the working tree, or ``None`` outside a git checkout."""

    sha: str | None
    dirty: bool


@dataclass(frozen=True)
class RunMetadata:
    """Everything needed to reproduce a run besides the data files."""

    config: dict[str, object]
    seed: int
    git: GitState
    started_at: str
    python: str
    platform: str
    cpu: str
    packages: dict[str, str]


def read_git_state(repo_dir: Path) -> GitState:
    """Return the HEAD commit and dirty flag of ``repo_dir``."""
    head = _git(repo_dir, "rev-parse", "HEAD")
    if head is None:
        return GitState(sha=None, dirty=False)
    status = _git(repo_dir, "status", "--porcelain", "--untracked-files=no")
    return GitState(sha=head, dirty=bool(status))


def _git(repo_dir: Path, *args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def cpu_model(cpuinfo: Path) -> str:
    """Return the CPU model name from a Linux ``cpuinfo`` file, else ``platform.processor()``."""
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                return value.strip()
    return platform.processor() or "unknown"


def installed_packages() -> dict[str, str]:
    """Map every installed distribution name to its version, sorted by name."""
    versions = {dist.metadata["Name"]: dist.version for dist in metadata.distributions()}
    return dict(sorted(versions.items(), key=lambda item: item[0].lower()))


def collect_run_metadata(config: RunConfig, repo_dir: Path, started_at: datetime) -> RunMetadata:
    """Assemble the provenance record for one run.

    ``started_at`` is injected so tests and callers control the clock.
    """
    return RunMetadata(
        config=config.model_dump(mode="json"),
        seed=config.seed,
        git=read_git_state(repo_dir),
        started_at=started_at.isoformat(),
        python=platform.python_version(),
        platform=platform.platform(),
        cpu=cpu_model(Path("/proc/cpuinfo")),
        packages=installed_packages(),
    )


def write_run_metadata(run_dir: Path, record: RunMetadata) -> Path:
    """Write ``record`` as ``run.json`` inside ``run_dir`` and return its path."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / METADATA_FILENAME
    path.write_text(json.dumps(asdict(record), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
