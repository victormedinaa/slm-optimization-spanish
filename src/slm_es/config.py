"""Run configuration loaded from YAML and validated with pydantic.

Relative paths in a config file are resolved against the current working
directory, so every command is meant to run from the repository root.
"""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

Language = Literal["es", "en"]
QuantLevel = Literal["F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_0"]
Slug = Annotated[str, Field(min_length=1, pattern=r"^[A-Za-z0-9_.-]+$")]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class JsonlItemsConfig(_Frozen):
    """Items already written as JSON Lines; used by the smoke config and tests."""

    kind: Literal["jsonl"]
    path: Path


class MgsmItemsConfig(_Frozen):
    """The committed MGSM TSV files, checked against their pinned SHA-256 before use."""

    kind: Literal["mgsm"]
    directory: Path


ItemsConfig = Annotated[JsonlItemsConfig | MgsmItemsConfig, Field(discriminator="kind")]


class ReplayRuntimeConfig(_Frozen):
    """Runtime that returns recorded replies; used by the smoke config and tests."""

    kind: Literal["replay"]
    replies_path: Path


class OllamaRuntimeConfig(_Frozen):
    """Ollama server reached over HTTP; it runs GGUF files through llama.cpp.

    ``num_thread`` fixes the CPU thread count, which also fixes the
    floating-point reduction order; ``num_ctx`` is the context window in tokens.
    """

    kind: Literal["ollama"]
    base_url: str = "http://localhost:11434"
    num_thread: PositiveInt
    num_ctx: PositiveInt
    request_timeout_seconds: PositiveFloat


RuntimeConfig = Annotated[ReplayRuntimeConfig | OllamaRuntimeConfig, Field(discriminator="kind")]


class GenerationConfig(_Frozen):
    """Decoding limits shared by every runtime."""

    max_new_tokens: PositiveInt


class QuantisationConfig(_Frozen):
    """One GGUF file of a model: its level, runtime tag and expected SHA-256."""

    level: QuantLevel
    tag: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ModelConfig(_Frozen):
    """A model and the quantisation levels evaluated for it."""

    name: Slug
    quantisations: tuple[QuantisationConfig, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _levels_are_unique(self) -> "ModelConfig":
        levels = [quantisation.level for quantisation in self.quantisations]
        if len(set(levels)) != len(levels):
            raise ValueError(f"model {self.name} lists a quantisation level twice")
        return self


class RunConfig(_Frozen):
    """One evaluation grid: items, languages, models x quantisation levels, runtime."""

    name: Slug
    seed: int = Field(ge=0)
    items: ItemsConfig
    languages: tuple[Language, ...] = Field(min_length=1)
    output_dir: Path
    generation: GenerationConfig
    runtime: RuntimeConfig
    models: tuple[ModelConfig, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _model_names_are_unique(self) -> "RunConfig":
        names = [model.name for model in self.models]
        if len(set(names)) != len(names):
            raise ValueError("model names must be unique")
        return self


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
