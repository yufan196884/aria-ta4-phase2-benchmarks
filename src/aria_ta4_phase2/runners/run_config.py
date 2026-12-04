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
from typing import Any, Mapping, Optional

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
    # Recorded in the Phase 1 metadata/metrics files only (labels; nothing is launched or checked).
    engine_version: Optional[str] = _field("Serving-engine version, e.g. 0.22.0; null = not recorded", None)
    precision: Optional[str] = _field("Model weight precision, e.g. fp8 or bf16; null = not recorded", None)
    cpu_type: Optional[str] = _field("CPU model of the serving host; null = not recorded", None)
    num_cpus: Optional[int] = _field("CPU count of the serving host; null = not recorded", None)
    # Cost: the accelerator label selects the hardware catalog entry; the rent price is per GPU-hour.
    rent_usd_per_gpu_hour: Optional[float] = _field(
        "Rent price in USD per accelerator-hour, for rent tasks/$; null = rent cost not computed", None)
    # Serving-engine telemetry (extra data; the Phase 1 metrics come from the recording proxy).
    engine_metrics_url: Optional[str] = _field(
        "Serving-engine Prometheus endpoint, e.g. http://host:8000/metrics; null = no snapshots", None)
    engine_metrics_interval_s: Optional[float] = _field(
        "Also snapshot the engine metrics every this many seconds; null = only before and after", None)
    deployment_manifest: Optional[str] = _field(
        "Deployment manifest (image digests, serving args, model revision) recorded in the Run "
        "provenance, e.g. deploy/<platform>/pins.yaml; null = not recorded", None)
    continuous_usage_stats: bool = _field(
        "Ask the engine for cumulative usage on every streamed chunk, so a cancelled request's tokens are "
        "measured rather than estimated (changes the chunks the Harness sees)", False)
    context_window: int = _field("Context window in tokens (matches --max-model-len)", 1_048_576)
    max_output_tokens_per_request: int = _field("Max output tokens per model request", 8192)
    results_root: str = _field("Root directory for Run directories", "results")
    putnambench_root: str = _field("PutnamBench checkout", "third_party/PutnamBench")
    harness_patch: str = _field("DeepSeek Harness profile patch", "configs/deepseek_harness/glm_openai.patch.yml")
    agent_mode: str = _field("Agent protocol: full-source-v1, file-edit-v1 or file-edit-v2", "full-source-v1")
    mathlib_source_root: Optional[str] = _field("Read-only pinned Mathlib checkout", None)
    mathlib_revision: Optional[str] = _field("Exact Mathlib commit deployed on verifier", None)
    submission_verifier_url: Optional[str] = _field("Clean trusted online submission verifier endpoint", None)
    diagnostic_candidate_grading: bool = _field("Grade last pre-cap candidate separately", False)
    lean_incremental_url: Optional[str] = _field(
        "Optional incremental Lean session service (incremental-repl-v1) behind verify_file in file-edit "
        "modes; null = off (stateless Kimina checks). Grading never uses it", None)
    # Task budget.
    wall_clock_cap_s: float = _field("Per-Task wall-clock cap in seconds; the Task stops when it is hit", 3600.0)
    token_cap: Optional[int] = _field(
        "Per-Task cap on generated tokens (reasoning + output, compaction included); null = off", None)
    # Agent settings. Sampling defaults follow Phase 1; set per model in its run config.
    verify_lean_timeout_s: float = _field("Compilation budget across header and body", 120.0)
    verify_lean_infotree: bool = _field("Request original information trees for verifier debugging", False)
    temperature: float = _field("Sampling temperature", 1.0)
    top_p: Optional[float] = _field("Sampling top_p; unset (null) leaves the engine default", None)
    seed_base: int = _field("Per-Task seed is seed_base + task index", 42)
    thinking: bool = _field("Model thinking mode (GLM enable_thinking)", True)
    preserve_thinking: bool = _field("Keep earlier reasoning in multi-turn history (GLM clear_thinking=false)", True)
    compaction_threshold_ratio: float = _field("Compact when context exceeds this fraction of the window", 0.8)
    compaction_headroom_tokens: int = _field("Extra headroom below the window before compaction", 65536)
    compaction_retain_ratio: float = _field("Recent context kept after compaction, as a window fraction", 0.16)
    max_tokens_continuations: int = _field(
        "When the Harness ends a session because a model request hit max_output_tokens_per_request "
        "(finish reason max-tokens), send this many continuation messages in the same session, within the "
        "Task budget; 0 = off (the Task records limitation max_tokens_finish)", 0)

    def validate(self) -> None:
        check_language(self.language)
        if self.agent_mode not in ("full-source-v1", "file-edit-v1", "file-edit-v2"):
            raise ValueError("agent_mode must be full-source-v1, file-edit-v1 or file-edit-v2")
        if self.agent_mode == "file-edit-v2":
            if not self.submission_verifier_url or not re.match(r"^https?://", self.submission_verifier_url):
                raise ValueError("file-edit-v2 requires a clean submission_verifier_url")
            if self.submission_verifier_url.rstrip("/") == self.verifier_url.rstrip("/"):
                raise ValueError("Submission verifier must be separate from interactive verifier")
            if not self.mathlib_source_root or not self.mathlib_revision:
                raise ValueError("file-edit-v2 requires pinned Mathlib source and revision")
        if self.lean_incremental_url is not None:
            if not re.match(r"^https?://", self.lean_incremental_url):
                raise ValueError("lean_incremental_url must be an http(s) URL (or null)")
            if self.agent_mode not in ("file-edit-v1", "file-edit-v2"):
                raise ValueError("lean_incremental_url needs a file-edit agent_mode (it serves verify_file)")
            if self.verify_lean_infotree:
                raise ValueError("lean_incremental_url does not return information trees; "
                                 "set verify_lean_infotree false")
            others = {u.rstrip("/") for u in (self.verifier_url, self.submission_verifier_url) if u}
            if self.lean_incremental_url.rstrip("/") in others:
                raise ValueError("lean_incremental_url must be a separate service from the stateless verifiers")
        for name in ("n", "accelerator_count", "concurrency", "context_window",
                     "max_output_tokens_per_request"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.wall_clock_cap_s <= 0:
            raise ValueError("wall_clock_cap_s must be positive")
        if self.token_cap is not None and self.token_cap < 1:
            raise ValueError("token_cap must be positive (or null for no cap)")
        if self.verify_lean_timeout_s <= 0:
            raise ValueError("verify_lean_timeout_s must be positive")
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if self.top_p is not None and not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.seed_base < 0:
            raise ValueError("seed_base must be non-negative")
        for name in ("compaction_threshold_ratio", "compaction_retain_ratio"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} must be in (0, 1)")
        if self.max_tokens_continuations < 0:
            raise ValueError("max_tokens_continuations must be non-negative")
        if self.max_output_tokens_per_request >= self.context_window:
            raise ValueError("max_output_tokens_per_request must be below context_window")
        if self.compaction_headroom_tokens < 0:
            raise ValueError("compaction_headroom_tokens must be non-negative")
        if self.compaction_threshold_tokens() <= 0:
            raise ValueError("context_window is too small for the output reservation and compaction headroom")
        if self.rent_usd_per_gpu_hour is not None and not self.rent_usd_per_gpu_hour > 0:
            raise ValueError("rent_usd_per_gpu_hour must be positive (or null)")
        if self.num_cpus is not None and self.num_cpus < 1:
            raise ValueError("num_cpus must be positive (or null)")
        if self.engine_metrics_url is not None and not re.match(r"^https?://", self.engine_metrics_url):
            raise ValueError("engine_metrics_url must be an http(s) URL (or null)")
        if self.engine_metrics_interval_s is not None:
            if not self.engine_metrics_interval_s > 0:
                raise ValueError("engine_metrics_interval_s must be positive (or null)")
            if self.engine_metrics_url is None:
                raise ValueError("engine_metrics_interval_s needs engine_metrics_url")
        for name in ("model", "llm_base_url", "verifier_url", "engine", "accelerator"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} must be nonempty")
        for name in ("llm_base_url", "verifier_url"):
            if not re.match(r"^https?://", getattr(self, name)):
                raise ValueError(f"{name} must be an http(s) URL")

    def task_seed(self, task_index: int) -> int:
        return self.seed_base + task_index

    def compaction_threshold_tokens(self) -> int:
        """Context size that triggers compaction, as dsh-compaction-basic computes it."""
        ratio_limit = int(self.context_window * self.compaction_threshold_ratio)
        headroom_limit = (self.context_window - self.max_output_tokens_per_request
                          - self.compaction_headroom_tokens)
        return min(ratio_limit, headroom_limit)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_TRUE = {"true", "yes", "on", "1"}
_FALSE = {"false", "no", "off", "0"}
_NULL = {"null", "none", ""}


def _coerce(name: str, kind: type, optional: bool, value: Any) -> Any:
    if optional and (value is None or (isinstance(value, str) and value.strip().lower() in _NULL)):
        return None
    if kind is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in _TRUE | _FALSE:
            return value.strip().lower() in _TRUE
        raise ValueError(f"{name} must be true or false, got {value!r}")
    if kind is float:
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError(f"{name} must be a number, got {value!r}")
        try:
            return float(value)
        except ValueError:
            raise ValueError(f"{name} must be a number, got {value!r}") from None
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


_TYPE_NAMES = {"int": int, "float": float, "bool": bool, "str": str}


def _field_type(annotation: Any) -> tuple[type, bool]:
    """(base type, optional) from a RunConfig annotation such as 'Optional[float]'."""
    text = annotation if isinstance(annotation, str) else getattr(annotation, "__name__", str(annotation))
    match = re.fullmatch(r"Optional\[(\w+)\]", text)
    if match:
        return _TYPE_NAMES[match.group(1)], True
    return _TYPE_NAMES[text], False


_FIELD_TYPES = {f.name: _field_type(f.type) for f in fields(RunConfig)}


def resolve_config(file_values: Mapping[str, Any], overrides: Mapping[str, Any]) -> RunConfig:
    """Merge YAML values with CLI overrides (overrides win) and validate."""
    unknown = sorted(set(file_values) - set(_FIELD_TYPES))
    if unknown:
        raise ValueError(f"Unknown run config field(s): {', '.join(unknown)}")
    merged = dict(file_values)
    merged.update({k: v for k, v in overrides.items() if v is not None})
    values = {name: _coerce(name, *_FIELD_TYPES[name], v) for name, v in merged.items()}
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
        kind, optional = _FIELD_TYPES[f.name]
        # Booleans and optionals are parsed as strings ("false", "null") in resolve_config.
        arg_type = str if kind is bool or optional else kind
        parser.add_argument(
            "--" + f.name.replace("_", "-"), dest=f.name, default=None,
            type=arg_type, help=f.metadata["help"],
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
