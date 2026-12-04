"""Write a graded Run's Phase 1 (TEASBench) result files.

Each Run ends up with the four Phase 1 files, named and laid out as Phase 1
names them, so the website's post-processing reads them unchanged::

    metadata_putnambench-<language>_<YYYYMMDD_HHMMSS>.json
    metrics_putnambench-<language>_<YYYYMMDD_HHMMSS>.json
    detailed-results_putnambench-<language>_<YYYYMMDD_HHMMSS>.jsonl   (one row per model request)
    output-data_putnambench-<language>_<YYYYMMDD_HHMMSS>.jsonl        (one row per Task)

The recording proxy writes ``detailed-results_`` during the Run; this module
writes the other three from it, ``tasks.jsonl`` (with the Grader's verdicts),
``run_summary.json`` and the Verifier-call log. Phase 1 fields keep their
names and meaning; Putnam-specific values are only added (new keys, and a
``putnambench`` section in ``metadata_`` and ``metrics_``, and the ``cost``,
``energy`` and supplementary ``engine_telemetry`` sections in ``metrics_``).

The Grader calls :func:`write_phase1_files` after every pass. To rewrite the
files of an already graded Run (e.g. after a metrics fix)::

    python -m aria_ta4_phase2.metrics.phase1_files <run_dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

from aria_ta4_phase2.metrics.aggregator import (
    AGENTCAP_COMMIT, METRIC_DEFINITIONS, TaskTotals, compute_metrics, task_totals,
)
from aria_ta4_phase2.runners.provenance import observed_engine_version
from aria_ta4_phase2.serving import engine_telemetry

DETAILED_PREFIX = "detailed-results_"
VERIFIER_CALL_LOG = "verifier-calls.jsonl"
JUDGE_LOCATION = "local"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def file_suffix(metadata: dict[str, Any]) -> str:
    """``putnambench-<language>_<YYYYMMDD_HHMMSS>``, shared by the four files (from the detailed-results name)."""
    name = metadata["detailed_results_file"]
    if not (name.startswith(DETAILED_PREFIX) and name.endswith(".jsonl")):
        raise ValueError(f"Unexpected detailed-results file name: {name}")
    return name[len(DETAILED_PREFIX):-len(".jsonl")]


def phase1_paths(run_dir: Path, metadata: dict[str, Any]) -> dict[str, Path]:
    suffix = file_suffix(metadata)
    return {
        "metadata": run_dir / f"metadata_{suffix}.json",
        "metrics": run_dir / f"metrics_{suffix}.json",
        "detailed_results": run_dir / f"detailed-results_{suffix}.jsonl",
        "output_data": run_dir / f"output-data_{suffix}.jsonl",
    }


def engine_version(run_meta: dict[str, Any]) -> Optional[str]:
    """The run config's ``engine_version`` label, else the version the engine reported at Run start."""
    return run_meta["config"].get("engine_version") or observed_engine_version(run_meta.get("provenance"))


def hardware_section(config: dict[str, Any], version: Optional[str] = None) -> dict[str, Any]:
    """Phase 1 ``metrics_.hardware``; utilisation fields stay empty, as in Phase 1."""
    return {
        "gpu_type": config["accelerator"],
        "num_gpus": config["accelerator_count"],
        f"{config['engine']}_version": version if version is not None else config.get("engine_version"),
        "avg_gpu_utilization_pct": "",
        "peak_gpu_memory_used_mb": "",
        "avg_cpu_utilization_pct": "",
    }


def build_phase1_metadata(run_meta: dict[str, Any], metrics: dict[str, Any], suffix: str,
                          eval_judge: str) -> dict[str, Any]:
    """Phase 1 ``metadata_`` sections, plus ``metric_definitions`` and ``putnambench``."""
    config = run_meta["config"]
    extras = metrics["putnambench"]
    return {
        "hardware": {
            "gpu_type": config["accelerator"],
            "num_gpus": config["accelerator_count"],
            "cpu_type": config.get("cpu_type"),
            "num_cpus": config.get("num_cpus"),
        },
        "model_config": {
            "model_name": config["model"],
            "precision": config.get("precision"),
        },
        "system_environment": {
            "inference_engine": config["engine"],
            f"{config['engine']}_version": engine_version(run_meta),
            "is_local": True,
            "dataset": f"putnambench_{config['language']}",
            "num_examples": extras["num_tasks"],
            "max_turns": None,  # no turn limit
            "max_tokens": config["max_output_tokens_per_request"],
            "temperature": config["temperature"],
            "concurrency": config["concurrency"],
            "observed_max_concurrency": extras["peak_task_concurrency"],
            "observed_max_simultaneous_llm_requests": extras["peak_simultaneous_model_requests"],
            "timestamp": "_".join(suffix.rsplit("_", 2)[1:]),  # YYYYMMDD_HHMMSS
            "judge_location": JUDGE_LOCATION,
            "judge_model": eval_judge,
        },
        "metric_definitions": METRIC_DEFINITIONS,
        "putnambench": {
            "language": config["language"],
            "problem_ids": run_meta.get("problem_ids"),
            "putnambench_commit": run_meta.get("putnambench_commit"),
            "prompt_version": run_meta.get("prompt_version"),
            "prompt_sha256": run_meta.get("prompt_sha256"),
            "harness_patch_sha256": run_meta.get("harness_patch_sha256"),
            "attempts_per_problem": run_meta.get("attempts_per_problem"),
            "agent_settings": run_meta.get("agent_settings"),
            "grading": run_meta.get("grading"),
            "graded": run_meta.get("graded"),
            "retry_count": run_meta.get("retry_count", 0),
            "retried_problem_ids": run_meta.get("retried_problem_ids", []),
            "resumes": [{k: v for k, v in r.items() if k != "sessions_before"}
                        for r in run_meta.get("resumes", [])],
            "started_at": run_meta.get("started_at"),
            "engine_telemetry": run_meta.get("engine_telemetry"),
            "provenance": run_meta.get("provenance"),
            "run_config": config,
            "agentcap_formulas_commit": AGENTCAP_COMMIT,
        },
    }


def output_data_row(record: dict[str, Any], totals: TaskTotals) -> dict[str, Any]:
    """One Phase 1 ``output-data`` row for a Task record, plus Putnam-specific fields."""
    details = record.get("eval_details")
    errors = [f"{record.get('error_type')}: {record.get('error')}"] if record.get("status") == "error" else []
    row = {
        "index": record["task_index"],
        "task_id": record["problem_id"],
        "input_tokens": totals.input_tokens,
        "output_tokens": totals.output_tokens,
        "tool_call_count": totals.tool_calls,
        "num_requests": totals.requests,
        # The Harness finish reason; a Task stopped by the runner has none, so its status stands in.
        "finish_reason": record.get("finish_reason") or record.get("status"),
        "e2e_latency_s": record.get("wall_time_s"),
        "output_text": record.get("final_response") or "",
        "errors": errors,
        "eval_passed": bool(record.get("eval_passed")),
        "eval_score": float(record.get("eval_score") or 0.0),
        # Phase 1 stores the judge's details as a JSON string.
        "eval_details": details if isinstance(details, str) else json.dumps(details, ensure_ascii=False),
        # Putnam-specific additions.
        "problem_id": record["problem_id"],
        "status": record.get("status"),
        "solved": record.get("solved"),
        "seed": record.get("seed"),
        "started_at": record.get("started_at"),
        "ended_at": record.get("ended_at"),
        "cached_tokens": totals.cached_tokens,
        "requests_by_kind": totals.by_kind,
        "failed_requests": totals.failed_requests,
        "retries": int(record.get("retries") or 0),
        "token_accounting": totals.accounting(),
        "limitation": record.get("limitation"),
    }
    for key in ("submitted_solution", "reference_solution"):
        if key in record:
            row[key] = record[key]
    return row


def retry_metrics(run_meta: dict[str, Any]) -> dict[str, Any]:
    """``metrics_.putnambench`` retry fields, from the resumes recorded in ``metadata.json``."""
    return {
        "retry_count": run_meta.get("retry_count", 0),
        "retried_problem_ids": run_meta.get("retried_problem_ids", []),
        "resumes": len(run_meta.get("resumes", [])),
    }


def write_phase1_files(run_dir: Path) -> dict[str, Path]:
    """Write ``metadata_``, ``metrics_`` and ``output-data_`` for a graded Run; returns all four paths."""
    run_dir = Path(run_dir)
    run_meta = _read_json(run_dir / "metadata.json")
    summary_path = run_dir / "run_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"{run_dir}: no run_summary.json; the Run has not finished")
    records = _read_jsonl(run_dir / "tasks.jsonl")
    if any("eval_passed" not in r for r in records) or "grading" not in run_meta:
        raise ValueError(f"{run_dir}: not graded; run the Grader first (task success needs its verdicts)")
    paths = phase1_paths(run_dir, run_meta)
    rows = _read_jsonl(paths["detailed_results"]) if paths["detailed_results"].is_file() else []
    if not paths["detailed_results"].is_file():
        paths["detailed_results"].touch()  # a Run with no model requests still has all four files
    call_log = run_dir / VERIFIER_CALL_LOG
    verifier_calls: Optional[list[dict[str, Any]]] = _read_jsonl(call_log) if call_log.is_file() else None

    config = run_meta["config"]
    eval_judge = run_meta["grading"]["grader_version"]
    n = len(run_meta.get("problem_ids") or records)
    metrics = compute_metrics(
        n=n, records=records, rows=rows,
        wall_time_s=float(_read_json(summary_path)["wall_time_s"]),
        eval_judge=eval_judge, hardware=hardware_section(config, engine_version(run_meta)),
        verifier_calls=verifier_calls, requested_concurrency=config["concurrency"],
        rent_usd_per_gpu_hour=config.get("rent_usd_per_gpu_hour"),
    )
    metrics["putnambench"].update(retry_metrics(run_meta))
    metrics["engine_telemetry"] = engine_telemetry.summarize(run_dir, run_meta)
    suffix = file_suffix(run_meta)
    metadata = build_phase1_metadata(run_meta, metrics, suffix, eval_judge)
    totals = task_totals(rows)

    paths["metrics"].write_text(json.dumps(metrics, indent=4) + "\n", encoding="utf-8")
    paths["metadata"].write_text(json.dumps(metadata, indent=4) + "\n", encoding="utf-8")
    with paths["output_data"].open("w", encoding="utf-8") as out:
        for record in records:
            row = output_data_row(record, totals.get(int(record["task_index"]), TaskTotals()))
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Graded Run directory")
    args = parser.parse_args(argv)
    for kind, path in write_phase1_files(args.run_dir).items():
        print(f"{kind}: {path}")


if __name__ == "__main__":
    main()
