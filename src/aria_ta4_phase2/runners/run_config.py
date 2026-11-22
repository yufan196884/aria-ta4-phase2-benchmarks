"""Run config: one YAML file per Run, any field overridable from the CLI.

The runner only takes endpoint URLs and a serving-engine name; it never talks
to a Platform (Kubernetes, vast.ai, ...) or assumes its DNS names.
"""
from __future__ import annotations

import argparse
from dataclasses import MISSING, asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any, Mapping

import yaml

from aria_ta4_phase2.tasks.putnambench import check_language

_REQUIRED = object()


def _field(help_text: str, default: Any = _REQUIRED) -> Any:
    meta = {"help": help_text}
    if default is _REQUIRED:
        return field(metadata=meta)
    return field(default=default, metadata=meta)


@dataclass(frozen=True)
class RunConfig:
    language: str = _field("Formal Language: lean4, isabelle or coq")
    n: int = _field("Problem selection size: first N Problems by problem ID")
    model: str = _field("Served model ID, as listed by the endpoint's /v1/models")
    llm_base_url: str = _field("OpenAI-compatible model endpoint, e.g. http://host:8000/v1")
    verifier_url: str = _field("Verifier endpoint (Kimina for lean4), e.g. http://host:8000")
    engine: str = _field("Serving-engine name, e.g. vllm or sglang (a label, not launched)")
    accelerator: str = _field("Hardware label, e.g. H100")
    accelerator_count: int = _field("Number of accelerators serving the model")
    concurrency: int = _field("Requested concurrency", 1)
    context_window: int = _field("Context window in tokens (matches --max-model-len)", 1_048_576)
    max_output_tokens_per_request: int = _field("Max output tokens per model request", 8192)
    results_root: str = _field("Root directory for Run directories", "results")
    putnambench_root: str = _field("PutnamBench checkout", "third_party/PutnamBench")
    harness_patch: str = _field("DeepSeek Harness profile patch", "configs/deepseek_harness/eidf.patch.yml")

    def validate(self) -> None:
        check_language(self.language)
        for name in ("n", "accelerator_count", "concurrency", "context_window",
                     "max_output_tokens_per_request"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        for name in ("model", "llm_base_url", "verifier_url", "engine", "accelerator"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} must be nonempty")
        for name in ("llm_base_url", "verifier_url"):
            if not re.match(r"^https?://", getattr(self, name)):
                raise ValueError(f"{name} must be an http(s) URL")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce(name: str, kind: type, value: Any) -> Any:
    if kind is int:
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            raise ValueError(f"{name} must be an integer, got {value!r}")
        try:
            return int(value)
        except ValueError:
            raise ValueError(f"{name} must be an integer, got {value!r}") from None
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a string, got {value!r}")
    return str(value)


_FIELD_TYPES = {f.name: (int if f.type in (int, "int") else str) for f in fields(RunConfig)}


def resolve_config(file_values: Mapping[str, Any], overrides: Mapping[str, Any]) -> RunConfig:
    """Merge YAML values with CLI overrides (overrides win) and validate."""
    unknown = sorted(set(file_values) - set(_FIELD_TYPES))
    if unknown:
        raise ValueError(f"Unknown run config field(s): {', '.join(unknown)}")
    merged = dict(file_values)
    merged.update({k: v for k, v in overrides.items() if v is not None})
    values = {name: _coerce(name, _FIELD_TYPES[name], v) for name, v in merged.items()}
    missing = [f.name for f in fields(RunConfig)
               if f.name not in values and f.default is MISSING]
    if missing:
        raise ValueError(f"Missing required run config field(s): {', '.join(missing)}")
    config = RunConfig(**values)
    config.validate()
    return config


def load_yaml(path: Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: run config must be a YAML mapping")
    return data


def add_override_arguments(parser: argparse.ArgumentParser) -> None:
    """One ``--<field>`` flag per RunConfig field, defaulting to 'not given'."""
    for f in fields(RunConfig):
        parser.add_argument(
            "--" + f.name.replace("_", "-"), dest=f.name, default=None,
            type=_FIELD_TYPES[f.name], help=f.metadata["help"],
        )


def overrides_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return {f.name: getattr(args, f.name) for f in fields(RunConfig)}


def _path_component(value: str) -> str:
    """Make a label safe as one directory name (e.g. 'zai-org/GLM' -> 'zai-org_GLM')."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("._")
    if not cleaned:
        raise ValueError(f"Cannot use {value!r} as a path component")
    return cleaned


def run_dir_for(config: RunConfig, timestamp: datetime | None = None) -> Path:
    """results/<model>/putnambench-<language>/<accelerator>-x-<count>/<engine>/concurrency-<c>/<timestamp>/"""
    stamp = (timestamp or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return (
        Path(config.results_root)
        / _path_component(config.model)
        / f"putnambench-{config.language}"
        / f"{_path_component(config.accelerator)}-x-{config.accelerator_count}"
        / _path_component(config.engine)
        / f"concurrency-{config.concurrency}"
        / stamp
    )
