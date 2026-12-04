"""PutnamBench benchmark entry point: one YAML run config -> one Run.

Builds the Problem selection from the pinned PutnamBench submodule, gives each
Problem file verbatim (plus the versioned system prompt) to DeepSeek Harness as
one Task (pass@1), and writes per-Task records. Grading is a separate pass and
is NOT done here.

Requested concurrency ``c`` runs up to ``c`` Tasks at once: ``c`` slots, each
with its own recording-proxy route, take the next Problem as soon as their
previous Task ends. Each attempt owns its runtime and persistent workspace. Each Task keeps its own wall-clock
cap, token cap and status; stopping one Task closes only its slot's runtime.

    python -m aria_ta4_phase2.runners.run_putnambench --config configs/runs/putnambench_lean4.yaml \\
        --llm-base-url http://localhost:8000/v1 --verifier-url http://localhost:8001
"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any
from uuid import uuid4

from aria_ta4_phase2.agents import deepseek_harness_agent as harness_agent
from aria_ta4_phase2.metrics.phase1_files import VERIFIER_CALL_LOG
from aria_ta4_phase2.runners import provenance, task_budget
from aria_ta4_phase2.runners.run_config import (
    RunConfig, add_override_arguments, load_yaml, overrides_from_args, resolve_config, run_dir_for,
)
from aria_ta4_phase2.serving import engine_telemetry
from aria_ta4_phase2.serving.recording_proxy import RecordingProxy, Sampling
from aria_ta4_phase2.tasks.putnambench import Problem, select_problems
from aria_ta4_phase2.tasks.putnambench_prompt import task_message, task_prompt_version, task_prompt_hash
from aria_ta4_phase2.tools.task_workspace import initialize_workspace, atomic_write, WorkspaceFiles
from aria_ta4_phase2.tools.verifier_artifacts import close_interrupted_calls

from aria_ta4_phase2.tools.trusted_submission import SubmissionStore, POLICY, MODE, digest
from aria_ta4_phase2.runners.grade_putnambench import DEFAULT_GRADER_CONFIG

HARNESS_PROVIDER = "glm-openai"  # provider name defined in the harness patch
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
        "agent_mode": config.agent_mode,
        "workspace_policy": "isolated-attempt-v1",
        "grading_policy": POLICY if config.agent_mode == MODE else "legacy",
        "online_grader_sha256": sha256_file(DEFAULT_GRADER_CONFIG) if config.agent_mode == MODE else None,
        "task_budget": {
            "wall_clock_cap_s": config.wall_clock_cap_s,
            "clock": "starts with the Task's agent session (not while queued); includes model time, "
                     "tool wait and compaction; excludes grading",
            "on_wall_clock_cap": "session stopped at once, no extra submit turn; status wall_clock_exhausted",
            "token_cap": config.token_cap,
            "token_cap_counts": "generated tokens (completion_tokens, reasoning included) of all the Task's "
                                "model requests, compaction included; prompt tokens excluded; null = no cap",
            "on_token_cap": "checked as each model request ends; session stopped at once, no extra submit "
                            "turn; status token_cap_exhausted",
            "token_cap_accounting": "completed requests' engine-reported completion_tokens plus cancelled "
                                    "requests' measured (continuous usage) or estimated (streamed chunks) "
                                    "tokens; a request with no usage adds 0, so the cap is not a hard limit",
        },
        "token_accounting": {
            "continuous_usage_stats": config.continuous_usage_stats,
            "cancelled_requests": "kept in detailed-results (request_outcome cancelled) with measured or "
                                  "estimated tokens; see metrics_.putnambench.token_accounting",
        },
        "verify_lean": {
            "timeout_s": config.verify_lean_timeout_s,
            "http_timeout_s": config.verify_lean_timeout_s + 30,
            "mcp_timeout_s": config.verify_lean_timeout_s + 60,
            "infotree": config.verify_lean_infotree,
            "on_timeout": "tool_error returned to the agent; the Task continues",
            "backend": "incremental-repl-v1 (verify_file; other Lean tools stateless)"
                       if config.lean_incremental_url else "kimina-stateless",
            "incremental_fallback": "stateless verifier_url when the incremental service is unavailable"
                                    if config.lean_incremental_url else None,
        },
        "sampling": {
            "temperature": config.temperature,
            "top_p": config.top_p,
            "seed": f"{config.seed_base} + task_index",
            "applied_by": "runner recording proxy (every chat-completions request)",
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
            "observed_sdk_behaviour": "docs/compaction.md: with SDK 0.2.3a3 auto-compaction was not observed "
                                      "in the stub diagnostic; near the window the runtime shrinks max tokens, "
                                      "then ends with CONTEXT_WINDOW_EXCEEDED (status context_exhausted)",
        },
        "max_tokens_finish": {
            "continuations": config.max_tokens_continuations,
            "continuation_message_sha256": hashlib.sha256(
                harness_agent.CONTINUATION_MESSAGE.encode("utf-8")).hexdigest(),
            "on_finish": "session continued in place, within the Task budget" if config.max_tokens_continuations
                         else "no continuation; the Task records limitation max_tokens_finish",
        },
        "turn_limit": None,
        "thinking": {
            "enabled": config.thinking,
            "reasoning_effort": reasoning_effort(config),
            "preserve_reasoning_in_history": config.preserve_thinking,
            "reasoning_tokens_counted_as_output": True,
        },
    }


def detailed_results_name(config: RunConfig, started_at: datetime) -> str:
    """Phase 1 file name: ``detailed-results_<dataset>_<YYYYMMDD_HHMMSS>.jsonl``, one row per model request."""
    return f"detailed-results_putnambench-{config.language}_{started_at:%Y%m%d_%H%M%S}.jsonl"


def run_provenance(config: RunConfig, commit: str | None = None) -> dict[str, Any]:
    """Resolved identifiers of the code, dataset, harness, engine and deployment (``provenance``)."""
    settings = agent_settings(config)
    return provenance.collect(
        config,
        putnambench_commit=commit if commit is not None else putnambench_commit(Path(config.putnambench_root)),
        prompt_version=task_prompt_version(config.agent_mode), prompt_sha256=task_prompt_hash(config.agent_mode),
        harness_patch_sha256=sha256_file(Path(config.harness_patch)),
        online_grader_sha256=settings["online_grader_sha256"] or sha256_file(DEFAULT_GRADER_CONFIG),
    )


def build_metadata(config: RunConfig, problems: list[Problem], started_at: datetime) -> dict[str, Any]:
    commit = putnambench_commit(Path(config.putnambench_root))
    return {
        "run_type": "putnambench",
        "started_at": started_at.isoformat(),
        "config": config.to_dict(),
        "agent_settings": agent_settings(config),
        "provenance": run_provenance(config, commit),
        "putnambench_commit": commit,
        "prompt_version": task_prompt_version(config.agent_mode),
        "prompt_sha256": task_prompt_hash(config.agent_mode),
        "harness_patch_sha256": sha256_file(Path(config.harness_patch)),
        "attempts_per_problem": 1,
        "problem_ids": [p.problem_id for p in problems],
        "graded": False,
        "detailed_results_file": detailed_results_name(config, started_at),
        "verifier_call_log": VERIFIER_CALL_LOG,
        "engine_telemetry": engine_telemetry.describe(config),
    }


def harness_environment(config: RunConfig, llm_base_url: str | None = None,
                        verifier_call_log: Path | None = None, slot: int = 0,
                        task_id: str = "", attempt: str = "", workspace: Path | None = None) -> dict[str, str]:
    """Environment variables the harness patch reads for endpoints and agent settings.

    ``llm_base_url`` is the recording proxy's address for this slot; it defaults to the endpoint itself.
    ``verifier_call_log`` is where the Lean tool logs each Verifier call (off when None).
    ``slot`` is the concurrency slot the runtime serves, logged with each Verifier call.
    """
    return {
        "LLM_BASE_URL": llm_base_url or config.llm_base_url,
        "LLM_MODEL_ID": config.model,
        "LLM_CONTEXT_WINDOW": str(config.context_window),
        "LEAN_SERVER_URL": config.verifier_url,
        "LEAN_TOOL_TIMEOUT_S": f"{config.verify_lean_timeout_s:g}",
        "LEAN_HTTP_TIMEOUT_S": f"{config.verify_lean_timeout_s + 30:g}",
        "LEAN_DEBUG_INFOTREE": str(config.verify_lean_infotree).lower(),
        "ARIA_PRESERVE_THINKING": "true" if config.preserve_thinking else "false",
        "ARIA_COMPACTION_THRESHOLD_RATIO": repr(config.compaction_threshold_ratio),
        "ARIA_COMPACTION_HEADROOM_TOKENS": str(config.compaction_headroom_tokens),
        "ARIA_COMPACTION_RETAIN_RATIO": repr(config.compaction_retain_ratio),
        "ARIA_PYTHON_BIN": os.environ.get("ARIA_PYTHON_BIN", sys.executable),
        "ARIA_VERIFIER_CALL_LOG": str(Path(verifier_call_log).resolve()) if verifier_call_log else "",
        "ARIA_TASK_SLOT": str(slot),
        "ARIA_TASK_ID": task_id,
        "ARIA_ATTEMPT_ID": attempt,
        "ARIA_TASK_WORKSPACE": str(workspace.resolve()) if workspace else "",
        "ARIA_AGENT_MODE": config.agent_mode,
        "ARIA_MATHLIB_ROOT": str(Path(config.mathlib_source_root).resolve()) if config.mathlib_source_root else "",
        "ARIA_MATHLIB_REVISION": config.mathlib_revision or "",
        "ARIA_GRADER_CONFIG": str(DEFAULT_GRADER_CONFIG.resolve()),
        "ARIA_SUBMISSION_VERIFIER": config.submission_verifier_url or "",
        "ARIA_LEAN_INCREMENTAL_URL": config.lean_incremental_url or "",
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
    detailed_results = run_dir / detailed_results_name(config, started_at)
    with engine_telemetry.session_recorder(config, run_dir, "run"), \
            RecordingProxy(config.llm_base_url, detailed_results_path=detailed_results,
                           continuous_usage_stats=config.continuous_usage_stats) as proxy:
        status_counts = _run_tasks(config, list(enumerate(problems)), run_dir, workspace, proxy)

    elapsed = time.perf_counter() - start
    (run_dir / "run_summary.json").write_text(json.dumps({
        "tasks": len(problems),
        "requested_concurrency": config.concurrency,
        "status_counts": status_counts,
        "wall_time_s": elapsed,
        "note": "Not graded; task success is decided by a separate Grader pass, which also writes the "
                "Phase 1 metadata_/metrics_/output-data_ files.",
    }, indent=2) + "\n", encoding="utf-8")
    return run_dir


def _run_tasks(config: RunConfig, items: list[tuple[int, Problem]], run_dir: Path, workspace: Path,
               proxy: RecordingProxy, *, dsh_home: Path | None = None, append: bool = False,
               extra_fields: dict[int, dict[str, Any]] | None = None) -> dict[str, int]:
    """Run the Tasks ``items`` (task index, Problem), up to ``config.concurrency`` at once, one record each;
    returns the count of each status among them.

    Records are written to ``tasks.jsonl`` as Tasks end (after the records already there when ``append``),
    then the file is sorted by task index. ``extra_fields`` adds fields to the record of a task index.
    The legacy workspace/dsh_home arguments are retained for callers; attempt
    directories now own their session stores.
    """
    counts = {status: 0 for status in task_budget.TASK_STATUSES}
    queue = iter(items)
    lock = threading.Lock()
    stop = threading.Event()  # set when a slot fails outside any Task, so the others take no new Task
    failures: list[BaseException] = []
    done = 0
    tasks_path = run_dir / "tasks.jsonl"

    def slot_worker(slot: int, out: Any) -> None:
        nonlocal done
        try:
            while not stop.is_set():
                with lock:
                    item = next(queue, None)
                if item is None:
                    return
                index, problem = item
                attempt = uuid4().hex
                attempt_root = run_dir / "attempts" / str(index) / attempt
                task_workspace = initialize_workspace(attempt_root, problem.read_source())
                if config.agent_mode == MODE:
                    atomic_write(attempt_root / "original.lean", problem.read_source())
                try:
                    agent = _slot_agent(config, run_dir, task_workspace, proxy, slot, dsh_home,
                                        problem.problem_id, attempt)
                    with closing(agent):
                        record = _run_one_task(config, agent, proxy, slot, index, problem)
                finally:
                    close_interrupted_calls(run_dir / VERIFIER_CALL_LOG, attempt)
                record["attempt_id"] = attempt
                record["workspace"] = str(task_workspace.relative_to(run_dir))
                record["agent_mode"] = config.agent_mode
                if config.agent_mode == "file-edit-v1" and record["status"] == task_budget.COMPLETED:
                    if record.get("final_response", "").strip() == "SUBMIT":
                        source = WorkspaceFiles(task_workspace.resolve()).read("solution.lean")
                        atomic_write(attempt_root / "submission.lean", source)
                        record["submission_path"] = str((attempt_root / "submission.lean").relative_to(run_dir))
                        record["submission_sha256"] = hashlib.sha256(source.encode()).hexdigest()
                        record["submitted_source"] = source
                if config.agent_mode == MODE:
                    record["grading_policy"] = POLICY
                    record["execution_status"] = record["status"]
                    record["grading_status"] = "pending"
                    record["diagnostic_candidate_grading"] = config.diagnostic_candidate_grading
                    record.setdefault("submission_status", "missing")
                    if record.get("submitted_source") is not None:
                        record["submission_path"] = str((attempt_root / "submission.lean").relative_to(run_dir))
                record.update((extra_fields or {}).get(index, {}))
                with lock:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()
                    counts[record["status"]] += 1
                    done += 1
                    print(f"[{done}/{len(items)}] {problem.problem_id}: {record['status']}", flush=True)
        except BaseException as exc:  # re-raised in the main thread
            stop.set()
            with lock:
                failures.append(exc)

    slots = min(config.concurrency, len(items))
    with tasks_path.open("a" if append else "w", encoding="utf-8") as out:
        threads = [threading.Thread(target=slot_worker, args=(slot, out), name=f"task-slot-{slot}", daemon=True)
                   for slot in range(slots)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    _sort_task_records(tasks_path)
    if failures:
        raise failures[0]
    return counts


def _slot_agent(config: RunConfig, run_dir: Path, workspace: Path, proxy: RecordingProxy,
                slot: int, dsh_home: Path | None, task_id: str, attempt: str) -> harness_agent.DeepSeekHarnessAgent:
    """Fresh runtime for this attempt, using the concurrency slot’s proxy route."""
    env = harness_environment(config, proxy.base_url_for(slot), run_dir / VERIFIER_CALL_LOG,
                              slot=slot, task_id=task_id, attempt=attempt, workspace=workspace)
    return harness_agent.DeepSeekHarnessAgent(
        provider=HARNESS_PROVIDER, model=config.model,
        workspace=workspace, dsh_home=workspace.parent / "dsh-home",
        patch=Path(config.harness_patch), max_tokens=config.max_output_tokens_per_request,
        reasoning_effort=reasoning_effort(config),
        env=env, max_tokens_continuations=config.max_tokens_continuations,
    )


def _run_one_task(config: RunConfig, agent: Any, proxy: RecordingProxy, slot: int, index: int,
                  problem: Problem) -> dict[str, Any]:
    """Run one Task on ``slot``'s runtime and return its ``tasks.jsonl`` record."""
    message = task_message(problem.read_source(), config.agent_mode)
    record: dict[str, Any] = {
        "task_index": index,
        "problem_id": problem.problem_id,
        "language": problem.language,
        "problem_file_sha256": sha256_file(problem.path),
        "task_message_sha256": hashlib.sha256(message.encode("utf-8")).hexdigest(),
        "seed": config.task_seed(index),
        "slot": slot,
    }
    token_cap = task_budget.TokenCapSignal()
    proxy.begin_task(
        Sampling(config.temperature, config.top_p, config.task_seed(index)),
        example_index=index, problem_id=problem.problem_id,
        token_cap=config.token_cap, on_token_cap=token_cap.reach, slot=slot,
    )
    store = SubmissionStore(Path(agent.workspace).parent) if config.agent_mode == MODE else None
    outcome = _run_task(agent, problem.problem_id, message, config.wall_clock_cap_s, token_cap,
                        startup_metrics=record, store=store)
    record.update(outcome.record_fields())
    if outcome.result is not None:
        record.update(asdict(outcome.result))
    record["usage"] = asdict(proxy.end_task(slot))
    record["limitation"] = limitation(outcome, record["usage"], config.max_output_tokens_per_request)
    record["solved"] = None  # decided later by the Grader
    return record


def _sort_task_records(path: Path) -> None:
    """Rewrite ``tasks.jsonl`` in task-index order (concurrent Tasks end out of order)."""
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    lines.sort(key=lambda line: json.loads(line)["task_index"])
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    os.replace(tmp, path)


def _run_task(agent: Any, problem_id: str, message: str,
              wall_clock_cap_s: float, token_cap: task_budget.TokenCapSignal | None = None,
              *, startup_metrics: dict[str, Any] | None = None, store=None,
              ) -> task_budget.TaskOutcome[harness_agent.HarnessTaskResult]:
    # Starting (or restarting) the runtime is not part of the Task's session, so not of its clock.
    startup = time.perf_counter()
    try:
        agent.start()
    except Exception as exc:
        return task_budget.error_outcome(exc, datetime.now(timezone.utc), time.perf_counter())
    finally:
        if startup_metrics is not None:
            startup_metrics["runtime_startup_s"] = time.perf_counter() - startup
    if store is not None:
        store.start(wall_clock_cap_s)
        store.candidate(WorkspaceFiles(Path(agent.workspace)).read("solution.lean"))

    def abort():
        if store is not None:
            store.stop(token_cap.reached_at if token_cap and token_cap.reached else None)
        agent.abort()

    outcome = task_budget.run_with_task_budget(
        lambda: agent.solve(problem_id, message), abort, wall_clock_cap_s,
        token_cap=token_cap,
    )
    if store is not None:
        cutoff = token_cap.reached_at if token_cap and token_cap.reached else None
        store.stop(cutoff)
        accepted = store.accepted()
        candidate = store.latest_candidate()
        if startup_metrics is not None:
            startup_metrics["submission_status"] = "accepted" if accepted else "missing"
            if accepted:
                startup_metrics.update(submitted_source=accepted["source"],
                                       submission_sha256=accepted["sha256"],
                                       submission_accepted_at=accepted["accepted_at"],
                                       online_grader_sha256=accepted["grader_sha256"])
            if candidate is not None:
                startup_metrics.update(candidate_source=candidate, candidate_sha256=digest(candidate))
    outcome = classify_harness_finish(outcome)
    if outcome.status == task_budget.ERROR:
        # The runtime may be broken: drop it so the next Task starts on a fresh one
        # (at either cap, run_with_task_budget has already aborted it).
        try:
            agent.abort()
        except Exception:
            pass
    return outcome


MAX_TOKENS_FINISH = "max_tokens_finish"
CONTEXT_WINDOW_LIMITATION = "context_window_exceeded"
CONTEXT_CLAMPED_LIMITATION = "context_window_clamped"


def classify_harness_finish(
    outcome: task_budget.TaskOutcome[harness_agent.HarnessTaskResult],
) -> task_budget.TaskOutcome[harness_agent.HarnessTaskResult]:
    """Classify how the Harness ended a session that returned on its own.

    - Finish reason ``error`` with runtime code ``CONTEXT_WINDOW_EXCEEDED``: the
      history no longer fits the context window. A model/harness limitation,
      not an infrastructure failure: status ``context_exhausted`` (never retried).
    - Any other finish reason ``error`` (e.g. the model endpoint kept failing):
      an infrastructure failure, status ``error``.
    """
    result = outcome.result
    if outcome.status != task_budget.COMPLETED or result is None or result.finish_reason != "error":
        return outcome
    if getattr(result, "error_code", None) == harness_agent.CONTEXT_WINDOW_EXCEEDED:
        return replace(outcome, status=task_budget.CONTEXT_EXHAUSTED)
    detail = result.final_response[:2000] or getattr(result, "error_message", None) \
        or "Harness ended the session with finish reason 'error'"
    return replace(outcome, status=task_budget.ERROR, error_type="HarnessFinishError", error=detail)


def limitation(outcome: task_budget.TaskOutcome[Any], usage: dict[str, Any] | None = None,
               max_output_tokens: int | None = None) -> str | None:
    """A known limitation that ended the Task, recorded so it is never mistaken for a clean finish.

    ``max_tokens_finish``: the session ended because its last model request hit
    ``max_output_tokens_per_request`` (after any configured continuations); the
    Task is ``completed`` but its final response is truncated.
    ``context_window_clamped``: the same finish, but the Harness had lowered that
    request's output limit below ``max_output_tokens_per_request`` because the
    history nearly filled the context window (compaction did not make room).
    ``context_window_exceeded``: status ``context_exhausted``.
    """
    if outcome.status == task_budget.CONTEXT_EXHAUSTED:
        return CONTEXT_WINDOW_LIMITATION
    result = outcome.result
    if outcome.status == task_budget.COMPLETED and result is not None \
            and result.finish_reason in harness_agent.MAX_TOKENS_FINISHES:
        requested = (usage or {}).get("last_requested_max_tokens")
        if max_output_tokens is not None and isinstance(requested, int) and requested < max_output_tokens:
            return CONTEXT_CLAMPED_LIMITATION
        return MAX_TOKENS_FINISH
    return None


def main(argv: list[str] | None = None) -> None:
    config = parse_config(argv)
    run_dir = run(config)
    print(f"Run written to {run_dir}")


if __name__ == "__main__":
    main()
