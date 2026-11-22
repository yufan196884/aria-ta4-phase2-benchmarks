"""PutnamBench benchmark entry point: one YAML run config -> one Run.

Builds the Problem selection from the pinned PutnamBench submodule, gives each
Problem file verbatim (plus the versioned system prompt) to DeepSeek Harness as
one Task (pass@1), and writes per-Task records. Grading is a separate pass and
is NOT done here.

    python -m aria_ta4_phase2.runners.run_putnambench --config configs/runs/putnambench_lean4.yaml \\
        --llm-base-url http://localhost:8000/v1 --verifier-url http://localhost:8001
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from aria_ta4_phase2.agents import deepseek_harness_agent as harness_agent
from aria_ta4_phase2.runners.run_config import (
    RunConfig, add_override_arguments, load_yaml, overrides_from_args, resolve_config, run_dir_for,
)
from aria_ta4_phase2.serving.sampling_proxy import Sampling, SamplingProxy
from aria_ta4_phase2.tasks.putnambench import Problem, select_problems
from aria_ta4_phase2.tasks.putnambench_prompt import PROMPT_VERSION, build_task_message, prompt_sha256

HARNESS_PROVIDER = "eidf-glm"  # provider name defined in the harness patch
# Reasoning efforts the harness patch declares for GLM ("off" -> enable_thinking=false).
THINKING_ON_EFFORT = "high"
THINKING_OFF_EFFORT = "off"


def reasoning_effort(config: RunConfig) -> str:
    return THINKING_ON_EFFORT if config.thinking else THINKING_OFF_EFFORT


def harness_available() -> bool:
    return harness_agent.DeepSeekHarness is not None


def putnambench_commit(root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Cannot determine PutnamBench commit at {root}: {exc}") from exc
    return out.stdout.strip()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def agent_settings(config: RunConfig) -> dict[str, Any]:
    """Agent-side settings derived from the run config, recorded in the Run metadata."""
    return {
        "verify_lean": {
            "timeout_s": config.verify_lean_timeout_s,
            "on_timeout": "tool_error returned to the agent; the Task continues",
        },
        "sampling": {
            "temperature": config.temperature,
            "top_p": config.top_p,
            "seed": f"{config.seed_base} + task_index",
            "applied_by": "runner sampling proxy (every chat-completions request)",
        },
        "context_window": config.context_window,
        "max_output_tokens_per_request": config.max_output_tokens_per_request,
        "compaction": {
            "enabled": True,
            "plugin": "@deepseek-ai/dsh-compaction-basic",
            "auto": True,
            "threshold_ratio": config.compaction_threshold_ratio,
            "headroom_tokens": config.compaction_headroom_tokens,
            "retain_ratio": config.compaction_retain_ratio,
            "threshold_tokens": config.compaction_threshold_tokens(),
        },
        "turn_limit": None,
        "thinking": {
            "enabled": config.thinking,
            "reasoning_effort": reasoning_effort(config),
            "preserve_reasoning_in_history": config.preserve_thinking,
            "reasoning_tokens_counted_as_output": True,
        },
    }


def build_metadata(config: RunConfig, problems: list[Problem], started_at: datetime) -> dict[str, Any]:
    return {
        "run_type": "putnambench",
        "started_at": started_at.isoformat(),
        "config": config.to_dict(),
        "agent_settings": agent_settings(config),
        "putnambench_commit": putnambench_commit(Path(config.putnambench_root)),
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": prompt_sha256(),
        "harness_patch_sha256": sha256_file(Path(config.harness_patch)),
        "attempts_per_problem": 1,
        "problem_ids": [p.problem_id for p in problems],
        "graded": False,
    }


def harness_environment(config: RunConfig, llm_base_url: str | None = None) -> dict[str, str]:
    """Environment variables the harness patch reads for endpoints and agent settings.

    ``llm_base_url`` is the sampling proxy's address; it defaults to the endpoint itself.
    """
    return {
        "LLM_BASE_URL": llm_base_url or config.llm_base_url,
        "LLM_MODEL_ID": config.model,
        "LLM_CONTEXT_WINDOW": str(config.context_window),
        "LEAN_SERVER_URL": config.verifier_url,
        "LEAN_TOOL_TIMEOUT_S": f"{config.verify_lean_timeout_s:g}",
        "ARIA_PRESERVE_THINKING": "true" if config.preserve_thinking else "false",
        "ARIA_COMPACTION_THRESHOLD_RATIO": repr(config.compaction_threshold_ratio),
        "ARIA_COMPACTION_HEADROOM_TOKENS": str(config.compaction_headroom_tokens),
        "ARIA_COMPACTION_RETAIN_RATIO": repr(config.compaction_retain_ratio),
        "ARIA_PYTHON_BIN": os.environ.get("ARIA_PYTHON_BIN", sys.executable),
    }


def parse_config(argv: list[str] | None = None) -> RunConfig:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="YAML run config")
    add_override_arguments(parser)
    args = parser.parse_args(argv)
    try:
        return resolve_config(load_yaml(args.config), overrides_from_args(args))
    except (OSError, ValueError, NotImplementedError) as exc:
        parser.error(str(exc))


def run(config: RunConfig) -> Path:
    if config.concurrency != 1:
        raise NotImplementedError("Only concurrency 1 is implemented so far")
    if not Path(config.harness_patch).is_file():
        raise FileNotFoundError(f"Harness patch not found: {config.harness_patch}")
    problems = select_problems(config.language, config.n, Path(config.putnambench_root))
    # Check before creating the Run directory so a missing SDK leaves nothing behind.
    if not harness_available():
        raise RuntimeError("DeepSeek Harness SDK not installed: pip install -e '.[harness]'")
    started_at = datetime.now(timezone.utc)
    metadata = build_metadata(config, problems, started_at)

    run_dir = run_dir_for(config, started_at)
    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists, refusing to overwrite: {run_dir}")
    run_dir.mkdir(parents=True)
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    workspace = run_dir / "workspace"
    workspace.mkdir()

    start = time.perf_counter()
    with SamplingProxy(config.llm_base_url) as proxy:
        os.environ.update(harness_environment(config, proxy.base_url))
        _run_tasks(config, problems, run_dir, workspace, proxy)

    elapsed = time.perf_counter() - start
    (run_dir / "run_summary.json").write_text(json.dumps({
        "tasks": len(problems),
        "wall_time_s": elapsed,
        "note": "Not graded; task success is decided by a separate Grader pass.",
    }, indent=2) + "\n", encoding="utf-8")
    return run_dir


def _run_tasks(config: RunConfig, problems: list[Problem], run_dir: Path, workspace: Path,
               proxy: SamplingProxy) -> None:
    with harness_agent.DeepSeekHarnessAgent(
        provider=HARNESS_PROVIDER, model=config.model,
        workspace=workspace, dsh_home=run_dir / "dsh-home",
        patch=Path(config.harness_patch), max_tokens=config.max_output_tokens_per_request,
        reasoning_effort=reasoning_effort(config),
    ) as agent, (run_dir / "tasks.jsonl").open("w", encoding="utf-8") as out:
        for index, problem in enumerate(problems):
            message = build_task_message(problem.read_source())
            record: dict[str, Any] = {
                "task_index": index,
                "problem_id": problem.problem_id,
                "language": problem.language,
                "problem_file_sha256": sha256_file(problem.path),
                "task_message_sha256": hashlib.sha256(message.encode("utf-8")).hexdigest(),
                "seed": config.task_seed(index),
            }
            proxy.begin_task(Sampling(config.temperature, config.top_p, config.task_seed(index)))
            tic = time.perf_counter()
            try:
                result = agent.solve(problem.problem_id, message)
                record.update(asdict(result))
                record["status"] = "completed"
            except Exception as exc:  # infrastructure failure: Task is `error`
                record.update(status="error", error_type=type(exc).__name__, error=str(exc)[:2000])
            record["wall_time_s"] = time.perf_counter() - tic
            record["usage"] = asdict(proxy.end_task())
            record["solved"] = None  # decided later by the Grader
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{index + 1}/{len(problems)}] {problem.problem_id}: {record['status']}", flush=True)


def main(argv: list[str] | None = None) -> None:
    config = parse_config(argv)
    run_dir = run(config)
    print(f"Run written to {run_dir}")


if __name__ == "__main__":
    main()
