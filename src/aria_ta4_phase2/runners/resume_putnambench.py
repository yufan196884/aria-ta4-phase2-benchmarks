"""Resume an interrupted or partly failed PutnamBench Run.

Resuming re-runs, from scratch, only the Tasks whose status is ``error``
(infrastructure failures) and the Tasks that never ended (no record in
``tasks.jsonl``, e.g. because the runner was killed). ``completed``,
``wall_clock_exhausted`` and ``token_cap_exhausted`` Tasks are kept exactly as
they are: a re-run Task is still pass@1, and a model failure is never retried.
A re-run Task gets the same task index, seed and prompt as before.

    python -m aria_ta4_phase2.runners.resume_putnambench <run_dir> \\
        [--llm-base-url http://localhost:8000/v1] [--verifier-url http://localhost:8001]

Only the endpoints may differ from the Run's config (a new deployment of the
same model, engine and hardware); everything else is read from ``metadata.json``.
The resume refuses to start if the Problem selection, prompt, harness patch or
PutnamBench commit no longer match what the Run recorded.

What it changes in the Run directory:

- What the discarded attempts left behind moves to ``superseded/resume-<k>/``:
  their ``tasks.jsonl`` records, ``detailed-results`` rows and Verifier calls,
  plus ``run_summary.json``, ``grading.json`` and the Phase 1 ``metadata_``,
  ``metrics_`` and ``output-data_`` files, which no longer describe the Run.
  The live files keep only the data of the Tasks that stand.
- The re-run Tasks' records are appended to ``tasks.jsonl``; a retried Task's
  record has ``retries`` (how many times it was re-run) and ``previous_errors``.
- ``metadata.json`` gets one ``resumes`` entry per resume (retried and
  never-started Tasks, endpoints, wall time), ``retry_count`` and
  ``retried_problem_ids``; its grading is cleared (``graded: false``).
- ``run_summary.json`` is rewritten over all Tasks, with one ``sessions``
  entry per runner session. The Run's wall time is the sum of the sessions'
  wall times; an interrupted session's wall time is estimated from the last
  timestamp it left behind.

Grade the Run again afterwards: the Grader re-grades every Task and rewrites
the Phase 1 files, which then report the retries.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Iterable, Optional

from aria_ta4_phase2.metrics.phase1_files import VERIFIER_CALL_LOG, phase1_paths
from aria_ta4_phase2.runners import run_putnambench, task_budget
from aria_ta4_phase2.runners.run_config import RunConfig, resolve_config
from aria_ta4_phase2.serving import engine_telemetry
from aria_ta4_phase2.serving.recording_proxy import RecordingProxy
from aria_ta4_phase2.tasks.putnambench import Problem, select_problems
from aria_ta4_phase2.tasks.putnambench_prompt import task_prompt_version, task_prompt_hash

# Task statuses that are final: a resume never re-runs these Tasks.
KEPT_STATUSES = (task_budget.COMPLETED, task_budget.WALL_CLOCK_EXHAUSTED, task_budget.TOKEN_CAP_EXHAUSTED,
                 task_budget.CONTEXT_EXHAUSTED)
SUPERSEDED_DIR = "superseded"
# Run-level files a resume makes stale; they are moved aside, not deleted.
STALE_FILES = ("run_summary.json", "grading.json")
RUN_SUMMARY_NOTE = ("Not graded; task success is decided by a separate Grader pass, which also writes the "
                    "Phase 1 metadata_/metrics_/output-data_ files.")
WALL_TIME_NOTE = ("Run wall time = sum of the runner sessions' wall times (the original run and each resume); "
                  "time between sessions is excluded. An interrupted session's wall time is estimated from "
                  "the last timestamp it left behind.")


# --- reading the Run --------------------------------------------------------

def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl_tolerant(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """JSON lines of ``path`` (none if missing) and any lines that do not parse (e.g. cut off by a kill)."""
    if not path.is_file():
        return [], []
    rows, broken = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            broken.append(line)
    return rows, broken


def _jsonl(rows: Iterable[dict[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def _append(path: Path, text: str) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(text)


def _write_atomic(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _parse_time(value: Any) -> Optional[datetime]:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def resume_config(metadata: dict[str, Any], llm_base_url: Optional[str] = None,
                  verifier_url: Optional[str] = None, engine_metrics_url: Optional[str] = None) -> RunConfig:
    """The Run's own config, with only the endpoints optionally replaced."""
    return resolve_config(metadata["config"], {"llm_base_url": llm_base_url, "verifier_url": verifier_url,
                                               "engine_metrics_url": engine_metrics_url})


def check_unchanged(config: RunConfig, metadata: dict[str, Any]) -> list[Problem]:
    """The Run's Problem selection, after checking that nothing a re-run Task depends on has changed."""
    problems = select_problems(config.language, config.n, Path(config.putnambench_root))
    if [p.problem_id for p in problems] != metadata["problem_ids"]:
        raise ValueError("The Problem selection differs from the one the Run recorded")
    patch = Path(config.harness_patch)
    if not patch.is_file():
        raise FileNotFoundError(f"Harness patch not found: {patch}")
    checks = {
        "prompt_version": task_prompt_version(config.agent_mode),
        "prompt_sha256": task_prompt_hash(config.agent_mode),
        "harness_patch_sha256": run_putnambench.sha256_file(patch),
        "putnambench_commit": run_putnambench.putnambench_commit(Path(config.putnambench_root)),
    }
    if config.agent_mode == "file-edit-v2":
        from aria_ta4_phase2.runners.grade_putnambench import DEFAULT_GRADER_CONFIG
        if metadata["agent_settings"]["online_grader_sha256"] != run_putnambench.sha256_file(DEFAULT_GRADER_CONFIG):
            raise ValueError("Cannot resume with a changed online grader policy")
    changed = [name for name, value in checks.items() if metadata.get(name) != value]
    if changed:
        raise ValueError(f"Cannot resume: {', '.join(changed)} differ(s) from what the Run recorded")
    return problems


# --- runner sessions and wall time -------------------------------------------

def _latest_timestamp(since: datetime, records: Iterable[dict[str, Any]], rows: Iterable[dict[str, Any]],
                      calls: Iterable[dict[str, Any]]) -> Optional[datetime]:
    """The last moment after ``since`` the Run left a trace of (Task end, model request end, Verifier call end)."""
    stamps = [_parse_time(r.get("ended_at")) for r in records]
    stamps += [_parse_time(r.get("request_ended_at")) for r in rows]
    for call in calls:
        start = _parse_time(call.get("started_at"))
        latency = call.get("latency_s")
        if start is not None and isinstance(latency, (int, float)):
            stamps.append(datetime.fromtimestamp(start.timestamp() + latency, timezone.utc))
    stamps = [s for s in stamps if s is not None and s >= since]
    return max(stamps) if stamps else None


def previous_sessions(metadata: dict[str, Any], summary: Optional[dict[str, Any]],
                      records: list[dict[str, Any]], rows: list[dict[str, Any]],
                      calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The runner sessions so far, each with its wall time; the last is estimated if it was interrupted."""
    if summary is not None:
        if "sessions" in summary:
            return list(summary["sessions"])
        return [{"session": "run", "started_at": metadata["started_at"],
                 "wall_time_s": summary["wall_time_s"], "wall_time_estimated": False}]
    # No run_summary.json: the last session never finished.
    resumes = metadata.get("resumes") or []
    if resumes:
        sessions = list(resumes[-1].get("sessions_before", []))
        started = resumes[-1]["resumed_at"]
        name = f"resume-{resumes[-1]['resume']}"
    else:
        sessions, started, name = [], metadata["started_at"], "run"
    start = _parse_time(started)
    end = _latest_timestamp(start, records, rows, calls)
    sessions.append({"session": name, "started_at": started,
                     "wall_time_s": (end - start).total_seconds() if end else 0.0,
                     "wall_time_estimated": True})
    return sessions


# --- resume -----------------------------------------------------------------

def _in_kept_span(call: dict[str, Any], spans: list[tuple[datetime, datetime, Any]]) -> bool:
    started = _parse_time(call.get("started_at"))
    if started is None:
        return False
    for start, end, slot in spans:
        if call.get("slot") is not None and slot is not None and call["slot"] != slot:
            continue
        if start <= started <= end:
            return True
    return False


def plan_resume(problems: list[Problem], records: list[dict[str, Any]]
                ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[int]]:
    """Split the Run's records into (kept, errored) and list the task indices that never ended."""
    by_index: dict[int, dict[str, Any]] = {}
    for record in records:
        index = int(record["task_index"])
        if index in by_index:
            raise ValueError(f"tasks.jsonl has two records for task index {index}")
        if not 0 <= index < len(problems) or record.get("problem_id") != problems[index].problem_id:
            raise ValueError(f"tasks.jsonl record {index} ({record.get('problem_id')}) is not in the Run")
        by_index[index] = record
    kept = [r for r in by_index.values() if r.get("status") in KEPT_STATUSES]
    errored = [r for r in by_index.values() if r.get("status") not in KEPT_STATUSES]
    unstarted = [i for i in range(len(problems)) if i not in by_index]
    return (sorted(kept, key=lambda r: r["task_index"]), sorted(errored, key=lambda r: r["task_index"]),
            unstarted)


def retry_fields(record: dict[str, Any]) -> dict[str, Any]:
    """Fields a retried Task's new record carries about the attempts it replaces."""
    previous = list(record.get("previous_errors") or [])
    previous.append({key: record.get(key) for key in ("error_type", "error", "started_at", "ended_at", "slot")})
    return {"retries": int(record.get("retries") or 0) + 1, "previous_errors": previous}


def run_summary(records: list[dict[str, Any]], config: RunConfig, sessions: list[dict[str, Any]],
                metadata: dict[str, Any]) -> dict[str, Any]:
    counts = {status: 0 for status in task_budget.TASK_STATUSES}
    for record in records:
        counts[record["status"]] += 1
    return {
        "tasks": len(metadata["problem_ids"]),
        "requested_concurrency": config.concurrency,
        "status_counts": counts,
        "wall_time_s": sum(float(s["wall_time_s"]) for s in sessions),
        "wall_time": WALL_TIME_NOTE,
        "sessions": sessions,
        "retry_count": metadata.get("retry_count", 0),
        "retried_problem_ids": metadata.get("retried_problem_ids", []),
        "note": RUN_SUMMARY_NOTE,
    }


def resume(run_dir: Path, llm_base_url: Optional[str] = None, verifier_url: Optional[str] = None,
           engine_metrics_url: Optional[str] = None) -> dict[str, Any]:
    """Resume the Run in ``run_dir``; returns its ``resumes`` entry, or ``{}`` if there is nothing to do."""
    run_dir = Path(run_dir)
    metadata_path, tasks_path = run_dir / "metadata.json", run_dir / "tasks.jsonl"
    metadata = _read_json(metadata_path)
    config = resume_config(metadata, llm_base_url, verifier_url, engine_metrics_url)
    problems = check_unchanged(config, metadata)
    if not run_putnambench.harness_available():
        raise RuntimeError("DeepSeek Harness SDK not installed: pip install -e '.[harness]'")

    summary_path = run_dir / "run_summary.json"
    summary = _read_json(summary_path) if summary_path.is_file() else None
    records, broken_records = _read_jsonl_tolerant(tasks_path)
    detailed_path = run_dir / metadata["detailed_results_file"]
    rows, broken_rows = _read_jsonl_tolerant(detailed_path)
    calls_path = run_dir / VERIFIER_CALL_LOG
    for attempt_dir in (run_dir / "verifier-artifacts").glob("*"):
        if attempt_dir.is_dir():
            run_putnambench.close_interrupted_calls(calls_path, attempt_dir.name)
    calls, broken_calls = _read_jsonl_tolerant(calls_path)

    kept, errored, unstarted = plan_resume(problems, records)
    if summary is not None and not errored and not unstarted:
        return {}
    sessions = previous_sessions(metadata, summary, records, rows, calls)

    resumes = metadata.setdefault("resumes", [])
    # Retried Tasks whose re-run an interrupted resume never finished keep their retry history.
    extra = {int(i): fields for i, fields in (resumes[-1].get("pending_retries") or {}).items()} if resumes else {}
    if resumes:
        resumes[-1].pop("pending_retries", None)
    extra = {i: fields for i, fields in extra.items() if i in unstarted}
    extra.update({int(r["task_index"]): retry_fields(r) for r in errored})

    # Move aside what the discarded attempts and the stale run-level files hold.
    number = len(resumes) + 1
    archive = run_dir / SUPERSEDED_DIR / f"resume-{number}"
    # It may exist if an earlier attempt at this resume failed before recording itself; append to it then.
    archive.mkdir(parents=True, exist_ok=True)
    kept_indices = {int(r["task_index"]) for r in kept}
    spans = [(s, e, r.get("slot")) for s, e, r in
             ((_parse_time(r.get("started_at")), _parse_time(r.get("ended_at")), r) for r in kept)
             if s is not None and e is not None]
    kept_rows = [r for r in rows if int(r["example_index"]) in kept_indices]
    kept_attempts = {r["attempt_id"] for r in kept if r.get("attempt_id")}

    def keep_call(call: dict) -> bool:
        if call.get("attempt_id"):
            return call["attempt_id"] in kept_attempts
        return _in_kept_span(call, spans)

    kept_calls = [c for c in calls if keep_call(c)]
    # Archive discarded and interrupted attempt directories, keeping relative paths.
    attempts_root = run_dir / "attempts"
    for index_dir in attempts_root.glob("*"):
        for attempt_dir in index_dir.iterdir():
            if attempt_dir.name in kept_attempts:
                continue
            destination = archive / attempt_dir.relative_to(run_dir)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(attempt_dir), str(destination))
    for artifact_dir in (run_dir / "verifier-artifacts").glob("*"):
        if artifact_dir.is_dir() and artifact_dir.name not in kept_attempts:
            destination = archive / artifact_dir.relative_to(run_dir)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(artifact_dir), str(destination))
    _append(archive / "tasks.jsonl", _jsonl(errored) + "".join(b + "\n" for b in broken_records))
    _append(archive / detailed_path.name, _jsonl(r for r in rows if int(r["example_index"]) not in kept_indices)
            + "".join(b + "\n" for b in broken_rows))
    _append(archive / VERIFIER_CALL_LOG,
            _jsonl(c for c in calls if not keep_call(c)) + "".join(b + "\n" for b in broken_calls))
    stale = [run_dir / name for name in STALE_FILES]
    stale += [p for kind, p in phase1_paths(run_dir, metadata).items() if kind != "detailed_results"]
    for path in stale:
        if path.is_file():
            shutil.move(str(path), str(archive / path.name))
    _write_atomic(tasks_path, _jsonl(kept))
    if detailed_path.is_file() or kept_rows:
        _write_atomic(detailed_path, _jsonl(kept_rows))
    if calls_path.is_file():
        _write_atomic(calls_path, _jsonl(kept_calls))

    retried = [{"task_index": r["task_index"], "problem_id": r["problem_id"], "status": r.get("status"),
                "error_type": r.get("error_type"), "error": r.get("error")} for r in errored]
    entry: dict[str, Any] = {
        "resume": number,
        "resumed_at": datetime.now(timezone.utc).isoformat(),
        "retried_tasks": retried,
        "unstarted_problem_ids": [problems[i].problem_id for i in unstarted],
        "llm_base_url": config.llm_base_url,
        "verifier_url": config.verifier_url,
        "engine_metrics_url": config.engine_metrics_url,
        # The endpoints may have moved: record what this session actually ran against.
        "provenance": run_putnambench.run_provenance(config, metadata.get("putnambench_commit")),
        "superseded_dir": str(archive.relative_to(run_dir)),
        "sessions_before": sessions,
        "pending_retries": {str(i): fields for i, fields in extra.items()},  # dropped once the resume ends
    }
    resumes.append(entry)
    metadata["retry_count"] = sum(len(r["retried_tasks"]) for r in resumes)
    metadata["retried_problem_ids"] = sorted({t["problem_id"] for r in resumes for t in r["retried_tasks"]})
    metadata["graded"] = False
    metadata.pop("grading", None)
    _write_atomic(metadata_path, json.dumps(metadata, indent=2) + "\n")

    # Re-run the Tasks from scratch, appending their records and model requests.
    todo = sorted([int(r["task_index"]) for r in errored] + unstarted)
    start = time.perf_counter()
    if todo:
        workspace = run_dir / "workspace"
        workspace.mkdir(exist_ok=True)
        with engine_telemetry.session_recorder(config, run_dir, f"resume-{number}"), \
                RecordingProxy(config.llm_base_url, detailed_results_path=detailed_path,
                               continuous_usage_stats=config.continuous_usage_stats) as proxy:
            run_putnambench._run_tasks(
                config, [(i, problems[i]) for i in todo], run_dir, workspace, proxy,
                dsh_home=run_dir / "dsh-home" / f"resume-{number}", append=True, extra_fields=extra)
    elapsed = time.perf_counter() - start

    records = _read_jsonl_tolerant(tasks_path)[0]
    entry.pop("pending_retries")
    entry["ended_at"] = datetime.now(timezone.utc).isoformat()
    entry["wall_time_s"] = elapsed
    entry["status_counts"] = {s: sum(1 for r in records if int(r["task_index"]) in todo and r["status"] == s)
                              for s in task_budget.TASK_STATUSES}
    sessions = sessions + [{"session": f"resume-{number}", "started_at": entry["resumed_at"],
                            "wall_time_s": elapsed, "wall_time_estimated": False}]
    _write_atomic(metadata_path, json.dumps(metadata, indent=2) + "\n")
    _write_atomic(summary_path, json.dumps(run_summary(records, config, sessions, metadata), indent=2) + "\n")
    return entry


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory (holds metadata.json, tasks.jsonl)")
    parser.add_argument("--llm-base-url", default=None, help="Model endpoint, if it moved since the Run")
    parser.add_argument("--verifier-url", default=None, help="Verifier endpoint, if it moved since the Run")
    parser.add_argument("--engine-metrics-url", default=None,
                        help="Serving-engine metrics endpoint, if it moved since the Run")
    args = parser.parse_args(argv)
    try:
        entry = resume(args.run_dir, args.llm_base_url, args.verifier_url, args.engine_metrics_url)
    except (OSError, ValueError, NotImplementedError) as exc:
        parser.error(str(exc))
    if not entry:
        print("Nothing to resume: the Run finished and no Task has status 'error'.")
        return
    counts = entry["status_counts"]
    print(f"Resume {entry['resume']}: retried {len(entry['retried_tasks'])} errored Task(s), ran "
          f"{len(entry['unstarted_problem_ids'])} never-started Task(s); "
          + ", ".join(f"{k} {v}" for k, v in counts.items() if v))
    if counts.get(task_budget.ERROR):
        print(f"{counts[task_budget.ERROR]} Task(s) errored again; resume again once the cause is fixed.")
    print(f"Grade the Run again: python -m aria_ta4_phase2.runners.grade_putnambench {args.run_dir} "
          "--verifier-url <grading Verifier>")


if __name__ == "__main__":
    main()
