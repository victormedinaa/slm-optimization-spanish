"""Run configuration loaded from YAML and validated with pydantic.

Relative paths in a config file are resolved against the current working
directory, so every command is meant to run from the repository root.
"""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt

Language = Literal["es", "en"]


class ReplayRuntimeConfig(BaseModel):
    """Runtime that returns recorded replies; used by the smoke config and tests."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["replay"]
    replies_path: Path


class GenerationConfig(BaseModel):
    """Decoding limits shared by every runtime."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_new_tokens: PositiveInt


class RunConfig(BaseModel):
    """One generation run: which items, which runtime, where outputs go."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_.-]+$")
    seed: int = Field(ge=0)
    items_path: Path
    languages: tuple[Language, ...] = Field(min_length=1)
    output_dir: Path
    generation: GenerationConfig
    runtime: ReplayRuntimeConfig


class ConfigError(ValueError):
    """Raised when a config file is missing or does not parse into a mapping."""


def load_config(path: Path) -> RunConfig:
    """Read and validate a run config.

    Raises
    ------
    ConfigError
        If the file does not exist or its top level is not a mapping.
    pydantic.ValidationError
        If a field is missing, unknown, or out of range.
    """
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigError(f"config {path} must be a YAML mapping, got {type(raw).__name__}")
    return RunConfig.model_validate(raw)
