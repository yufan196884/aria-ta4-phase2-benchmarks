"""Grade a finished PutnamBench Run: the trusted Grader, run as its own step.

Run it after the Run has finished, against its own Verifier instance, so that
grading neither competes with agent tool calls nor counts toward task latency.
It is idempotent: re-running it (e.g. after a Grader fix) recomputes every
verdict from the Run's ``tasks.jsonl`` and the pinned PutnamBench files.

    python -m aria_ta4_phase2.runners.grade_putnambench <run_dir> --verifier-url http://localhost:8002

Writes, in the Run directory:

- ``tasks.jsonl``: each record gets ``solved``, ``eval_passed``, ``eval_score``,
  ``eval_details`` (Phase 1 names) and, for answer-style Problems,
  ``submitted_solution`` and ``reference_solution``;
- ``grading.json``: Grader version and config hash, environment, per-reason
  counts, task success out of N and the answers to review by hand;
- ``metadata.json``: ``graded`` and a ``grading`` summary;
- the Phase 1 ``metadata_``, ``metrics_`` and ``output-data_`` files
  (``aria_ta4_phase2.metrics.phase1_files``), next to the Run's ``detailed-results_``.

Exit status is 1 if any Task hit a Verifier failure (``grader_error``): its
verdict is not final, so re-run the Grader.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable, Optional

from aria_ta4_phase2.grading.lean_grader import (
    COMPILE_TIMEOUT, GRADER_ERROR, NO_SUBMISSION, GraderConfig, OriginalProblem, Verdict,
    compile_source, extract_final_submission, judge_compilation, not_solved, parse_original, precheck,
)
from aria_ta4_phase2.metrics.phase1_files import write_phase1_files
from aria_ta4_phase2.runners import task_budget
from aria_ta4_phase2.serving.lean_client import KiminaLeanClient, LeanServerError, LeanServerTimeout
from aria_ta4_phase2.tasks.putnambench import list_problems

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GRADER_CONFIG = REPO_ROOT / "configs" / "grader" / "putnambench_lean4.yaml"
# Fields this Grader owns in tasks.jsonl; recomputed on every pass.
GRADE_FIELDS = ("solved", "eval_passed", "eval_score", "eval_details", "submitted_solution", "reference_solution")
LATENCY_NOTE = ("Grading is a separate pass after the Run, on its own Verifier instance; it is excluded "
                "from task latency (unlike Phase 1, whose task latency included the LLM judge).")
# Extra seconds the HTTP client waits beyond Kimina's own compile timeout.
HTTP_MARGIN_S = 60.0

Compile = Callable[[str, str], dict[str, Any]]


def grade_task(record: dict[str, Any], original: OriginalProblem, config: GraderConfig,
               compile_fn: Compile) -> Verdict:
    """Verdict for one Task record. Only ``completed`` Tasks have a Final submission."""
    if record.get("grading_policy") == "trusted-pre-cap-v1":
        submission = record.get("submitted_source")
        if (record.get("submission_status") != "accepted" or not isinstance(submission, str)
                or hashlib.sha256(submission.encode()).hexdigest() != record.get("submission_sha256")
                or not record.get("submission_accepted_at")):
            return not_solved(NO_SUBMISSION, "no trusted pre-cap submission")
        if record.get("online_grader_sha256") != config.sha256:
            return Verdict(False, GRADER_ERROR, "Online and independent grader policies differ")
        return grade_task({"status": task_budget.COMPLETED, "agent_mode": "file-edit-v1",
                           "submitted_source": submission}, original, config, compile_fn)
    if record.get("status") != task_budget.COMPLETED:
        return not_solved(NO_SUBMISSION, f"no submission (Task status {record.get('status')})")
    if record.get("agent_mode") == "file-edit-v1":
        submission = record.get("submitted_source")
    else:
        submission = extract_final_submission(record.get("final_response"))
    rejection, submitted = precheck(original.problem_id, original, submission, config)
    if rejection is not None:
        return rejection
    code, axiom_line = compile_source(submission, original.problem_id)
    try:
        response = compile_fn(code, original.problem_id)
    except LeanServerTimeout as exc:
        return not_solved(COMPILE_TIMEOUT, f"compilation timed out ({exc})", submitted_solution=submitted)
    except (LeanServerError, OSError) as exc:
        return Verdict(False, GRADER_ERROR, f"Verifier request failed: {exc}")
    return judge_compilation(response, original.problem_id, axiom_line, config, submitted)


def grade_fields(verdict: Verdict, original: OriginalProblem, config: GraderConfig) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "solved": None if verdict.is_grader_error else verdict.solved,
        "eval_passed": verdict.solved,
        "eval_score": 1.0 if verdict.solved else 0.0,
        "eval_details": {
            "verdict": "grader_error" if verdict.is_grader_error else ("solved" if verdict.solved else "not_solved"),
            "reason": verdict.reason,
            "message": verdict.message,
            "grader_version": config.version,
            "lean_time_s": verdict.lean_time_s,
            "axioms": verdict.axioms,
        },
    }
    if original.is_answer_style:
        fields["submitted_solution"] = verdict.submitted_solution
        fields["reference_solution"] = original.reference_solution
    return fields


def _display_path(path: Path) -> str:
    """Repository-relative when possible, so results do not record local absolute paths."""
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_atomic(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load_originals(metadata: dict[str, Any], records: list[dict[str, Any]],
                   putnambench_root: Path) -> dict[str, OriginalProblem]:
    """Parse each Task's original Problem file, checking it is the file the Task was given."""
    language = metadata["config"]["language"]
    files = {p.problem_id: p for p in list_problems(language, putnambench_root)}
    originals = {}
    for record in records:
        problem_id = record["problem_id"]
        problem = files.get(problem_id)
        if problem is None:
            raise FileNotFoundError(f"{problem_id}: not found under {putnambench_root}")
        if hashlib.sha256(problem.path.read_bytes()).hexdigest() != record.get("problem_file_sha256"):
            raise ValueError(f"{problem_id}: PutnamBench file differs from the one the Task was given")
        originals[problem_id] = parse_original(problem_id, problem.read_source())
    return originals


def grade_run(run_dir: Path, verifier_url: str, grader_config: Path = DEFAULT_GRADER_CONFIG,
              compile_timeout_s: Optional[float] = None, putnambench_root: Optional[Path] = None,
              compile_fn: Optional[Compile] = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Grade every Task of a finished Run in place; returns the grading summary."""
    run_dir = Path(run_dir)
    config = GraderConfig.load(grader_config)
    timeout = compile_timeout_s if compile_timeout_s is not None else config.compile_timeout_s
    metadata_path, tasks_path = run_dir / "metadata.json", run_dir / "tasks.jsonl"
    if not (run_dir / "run_summary.json").is_file():
        raise FileNotFoundError(f"{run_dir}: no run_summary.json; grade only finished Runs")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["config"]["language"] != "lean4":
        raise NotImplementedError("Only lean4 Runs can be graded so far")
    records = _read_jsonl(tasks_path)
    root = Path(putnambench_root or metadata["config"]["putnambench_root"])
    originals = load_originals(metadata, records, root)
    if compile_fn is None:
        client = KiminaLeanClient(verifier_url, timeout=timeout, http_timeout=timeout + HTTP_MARGIN_S)
        compile_fn = lambda code, problem_id: client.verify(code, custom_id=problem_id)  # noqa: E731

    started_at = datetime.now(timezone.utc)
    tic = time.perf_counter()
    reasons: Counter[str] = Counter()
    answer_review = []
    for index, record in enumerate(records):
        original = originals[record["problem_id"]]
        verdict = grade_task(record, original, config, compile_fn)
        for name in GRADE_FIELDS:
            record.pop(name, None)
        record.update(grade_fields(verdict, original, config))
        if record.get("grading_policy") == "trusted-pre-cap-v1":
            record["grading_status"] = record["eval_details"]["verdict"]
            record.pop("candidate_grade", None)
            candidate = record.get("candidate_source")
            if (record.get("diagnostic_candidate_grading") and isinstance(candidate, str)
                    and hashlib.sha256(candidate.encode()).hexdigest() == record.get("candidate_sha256")):
                diagnostic = grade_task({"status": "completed", "agent_mode": "file-edit-v1",
                                         "submitted_source": candidate}, original, config, compile_fn)
                record["candidate_grade"] = grade_fields(diagnostic, original, config)["eval_details"]
        reasons[verdict.reason] += 1
        if verdict.solved and original.is_answer_style:
            answer_review.append({"problem_id": original.problem_id,
                                  "submitted_solution": verdict.submitted_solution,
                                  "reference_solution": original.reference_solution})
        log(f"[{index + 1}/{len(records)}] {original.problem_id}: {verdict.message}")
    _write_atomic(tasks_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))

    n = len(metadata.get("problem_ids") or records)
    solved = sum(1 for r in records if r["solved"])
    summary = {
        "grader_version": config.version,
        "grader_config_sha256": config.sha256,
        "grader_config": _display_path(grader_config),
        "lean_environment": config.lean_environment,
        "verifier_url": verifier_url,
        "compile_timeout_s": timeout,
        "started_at": started_at.isoformat(),
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "wall_time_s": time.perf_counter() - tic,
        "tasks": n,
        "solved": solved,
        "task_success": solved / n if n else 0.0,
        "grader_errors": reasons.get(GRADER_ERROR, 0),
        "reason_counts": dict(sorted(reasons.items())),
        "answer_checked_against_reference": False,
        "answer_review": answer_review,
        "task_latency": LATENCY_NOTE,
    }
    _write_atomic(run_dir / "grading.json", json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    metadata["graded"] = summary["grader_errors"] == 0
    metadata["grading"] = {
        "file": "grading.json",
        "grader_version": config.version,
        "grader_config_sha256": config.sha256,
        "graded_at": summary["ended_at"],
        "task_latency": LATENCY_NOTE,
    }
    _write_atomic(metadata_path, json.dumps(metadata, indent=2) + "\n")
    write_phase1_files(run_dir)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Finished Run directory (holds metadata.json, tasks.jsonl)")
    parser.add_argument("--verifier-url", required=True,
                        help="The grading Verifier (Kimina) endpoint; use a separate instance from the Run's")
    parser.add_argument("--grader-config", type=Path, default=DEFAULT_GRADER_CONFIG, help="Versioned Grader config")
    parser.add_argument("--compile-timeout-s", type=float, default=None,
                        help="Override the config's compile timeout per submission")
    parser.add_argument("--putnambench-root", type=Path, default=None,
                        help="PutnamBench checkout (default: the Run config's putnambench_root)")
    args = parser.parse_args(argv)
    summary = grade_run(args.run_dir, args.verifier_url, args.grader_config,
                        args.compile_timeout_s, args.putnambench_root)
    print(f"Solved {summary['solved']}/{summary['tasks']} ({summary['grader_version']})")
    if summary["grader_errors"]:
        print(f"{summary['grader_errors']} Task(s) hit a Verifier failure; re-run the Grader.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
