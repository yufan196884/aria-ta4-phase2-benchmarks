"""Compare graded PutnamBench ablation Runs (#46) with metric provenance.

    python scripts/summarize_ablations.py --plan ablation-plan/plan.json \
        A=results/.../<ts> B=results/.../<ts> ... --out ablation-summary

Reads each Run's Phase 1 files (``metrics_*.json``), ``metadata.json``,
``tasks.jsonl``, ``verifier-calls.jsonl``, the recording proxy's
``detailed-results_*.jsonl`` and file-mode tool logs, and writes
``<out>.json`` and ``<out>.md``. Every value says where it came from; a metric
the Run does not have is reported as ``{"unavailable": reason}``, never as 0.
A variant whose Run config differs from its planned config, or whose
``compare_to`` Run differs in hardware/model/budget, is flagged not comparable.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

UTILIZATION_UNAVAILABLE = ("not collected: the runner records no CPU/GPU utilization (no DCGM/node exporter "
                           "scrape); attach one or read the Platform's monitoring for the Run's interval")
SHARED = ("model", "engine", "accelerator", "accelerator_count", "concurrency", "n", "seed_base", "temperature",
          "top_p", "thinking", "preserve_thinking", "wall_clock_cap_s", "token_cap", "context_window",
          "max_output_tokens_per_request", "verify_lean_timeout_s", "compaction_threshold_ratio",
          "compaction_headroom_tokens", "compaction_retain_ratio")


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _one(run: Path, pattern: str) -> Optional[Path]:
    matches = sorted(run.glob(pattern))
    return matches[-1] if matches else None


def _get(data: Any, *path: str) -> Any:
    for key in path:
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


def _val(value: Any, source: str, reason: str = "not in this Run's files") -> dict[str, Any]:
    return {"value": value, "source": source} if value is not None else {"unavailable": reason, "source": source}


def _sum(values: Iterable[Any]) -> Optional[float]:
    values = [v for v in values if isinstance(v, (int, float))]
    return sum(values) if values else None


def summarize_run(run: Path) -> dict[str, Any]:
    meta = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    config = meta.get("config") or {}
    metrics_path = _one(run, "metrics_*.json")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path else None
    m = metrics_path.name if metrics_path else "metrics_ (missing: Run not graded)"
    tasks = _jsonl(run / "tasks.jsonl")
    calls = [c for c in _jsonl(run / "verifier-calls.jsonl") if c.get("status") != "in_progress"]
    detailed = _jsonl(_one(run, "detailed-results_*.jsonl") or run / "missing")
    discovery = [r for p in run.glob("attempts/*/*/discovery-calls.jsonl") for r in _jsonl(p)]
    submissions = [r for p in run.glob("attempts/*/*/submission-calls.jsonl") for r in _jsonl(p)]
    reasoning = [r.get("reasoning_tokens") for r in detailed]
    e2e = _get(metrics, "performance", "e2e_s")
    gpus = config.get("accelerator_count")
    statuses: dict[str, int] = {}
    for t in tasks:
        statuses[t.get("status", "unknown")] = statuses.get(t.get("status", "unknown"), 0) + 1
    timeouts = sum(1 for c in calls if c.get("error_type") in ("timeout", "compile_timeout", "http_timeout"))
    return {
        "run_dir": str(run),
        "graded": metrics is not None,
        "code_commit": _get(meta, "provenance", "code", "commit") or _get(meta, "provenance", "code_commit"),
        "agent_mode": config.get("agent_mode", "full-source-v1 (pre-#37 Run)"),
        "config": {k: config.get(k) for k in SHARED},
        "success": {
            "solved": _val(_get(metrics, "putnambench", "solved"), f"{m}.putnambench.solved"),
            "task_success": _val(_get(metrics, "quality", "acc"), f"{m}.quality.acc (Solved / N)"),
            "grader_reasons": _val(_get(metrics, "putnambench", "grader_reason_counts"), f"{m}.putnambench"),
        },
        "termination": {
            "status_counts": _val(statuses or None, "tasks.jsonl status"),
            "limitations": _val({t["problem_id"]: t["limitation"] for t in tasks if t.get("limitation")} or {},
                                "tasks.jsonl limitation"),
        },
        "tokens": {
            "output_tokens_total": _val(_get(metrics, "putnambench", "token_accounting", "output_tokens_total"),
                                        f"{m}.putnambench.token_accounting (exact + cancelled measured/estimated)"),
            "output_tokens_provenance": _val(_get(metrics, "putnambench", "token_accounting",
                                                  "output_tokens_total_provenance"), f"{m}.putnambench.token_accounting"),
            "reasoning_tokens": _val(_sum(reasoning), "detailed-results reasoning_tokens (completed requests)",
                                     "engine did not report completion_tokens_details.reasoning_tokens"),
            "input_tokens": _val(_get(metrics, "agentic", "total_input_tokens"), f"{m}.agentic.total_input_tokens"),
            "cache_hit_rate": _val(_get(metrics, "putnambench", "token_accounting", "cached_tokens",
                                        "hit_rate_over_reported_requests") if metrics else None,
                                   f"{m}.putnambench.token_accounting.cached_tokens (reported requests only)",
                                   "no request reported cached tokens"),
        },
        "serving": {
            "ttft_s": _val(_get(metrics, "performance", "ttft"), f"{m}.performance.ttft (mean, all requests)"),
            "decode_tok_s_per_user": _val(_get(metrics, "performance", "output_throughput_tok_s"),
                                          f"{m}.performance.output_throughput_tok_s"),
            "compaction_requests": _val(_get(metrics, "putnambench", "requests_by_kind", "compaction", "requests"),
                                        f"{m}.putnambench.requests_by_kind.compaction"),
            "engine_telemetry": _val(_get(metrics, "engine_telemetry"), f"{m}.engine_telemetry",
                                     "engine_metrics_url not set for this Run"),
        },
        "lean": {
            "verify_calls": _val(len(calls) if calls or (run / "verifier-calls.jsonl").exists() else None,
                                 "verifier-calls.jsonl", "no verifier-call log (pre-#34 Run)"),
            "compile_timeouts": _val(timeouts if calls else None, "verifier-calls.jsonl error_type"),
            "lean_time_s": _val(_sum(c.get("lean_time_s") for c in calls), "verifier-calls.jsonl lean_time_s"),
            "verifier_wait_s": _val(_sum(c.get("queue_time_s") for c in calls), "verifier-calls.jsonl queue_time_s",
                                    "verifier did not report queue time (unpatched image)"),
            "verify_latency_s": _val(_sum(c.get("latency_s") for c in calls), "verifier-calls.jsonl latency_s"),
            "incremental_backend_calls": _val(sum(1 for c in calls if c.get("verifier_backend")) if calls else None,
                                              "verifier-calls.jsonl verifier_backend"),
            "discovery_calls": _val(len(discovery) if discovery else None, "attempts/*/discovery-calls.jsonl",
                                    "no discovery tools in this mode"),
            "submission_calls": _val(len(submissions) if submissions else None, "attempts/*/submission-calls.jsonl",
                                     "no trusted submission in this mode"),
        },
        "latency": {
            "avg_task_latency_s": _val(_get(metrics, "performance", "avg_e2e_latency_s"),
                                       f"{m}.performance.avg_e2e_latency_s"),
            "avg_tool_wait_s": _val(_get(metrics, "putnambench", "avg_tool_wait_s"), f"{m}.putnambench.avg_tool_wait_s"),
            "run_wall_s": _val(e2e, f"{m}.performance.e2e_s"),
        },
        "resources": {
            "gpu_hours": _val(e2e * gpus / 3600 if e2e is not None and gpus else None,
                              "e2e_s x accelerator_count / 3600 (reserved, not utilized)"),
            "cpu_utilization": {"unavailable": UTILIZATION_UNAVAILABLE},
            "gpu_utilization": {"unavailable": UTILIZATION_UNAVAILABLE},
        },
    }


def compare(plan: dict[str, Any], plan_dir: Path, runs: dict[str, Path]) -> dict[str, Any]:
    out: dict[str, Any] = {"plan": plan.get("manifest"), "stage": plan.get("stage"),
                           "problem_ids": plan.get("problem_ids"), "variants": {}}
    for name, run in runs.items():
        entry = plan["variants"].get(name)
        summary = summarize_run(run)
        notes = []
        if entry is None:
            notes.append("variant not in plan")
        else:
            planned = yaml.safe_load((plan_dir / f"{name}.yaml").read_text(encoding="utf-8"))
            meta_config = json.loads((run / "metadata.json").read_text(encoding="utf-8")).get("config") or {}
            drift = sorted(k for k, v in planned.items() if k in meta_config and meta_config[k] != v
                           and k not in ("llm_base_url", "verifier_url", "results_root"))
            if drift:
                notes.append(f"Run config differs from plan in {drift}")
            commit = summary["code_commit"]
            if isinstance(commit, str) and not (commit.startswith(entry["repo_ref"]) or entry["repo_ref"].startswith(commit)):
                notes.append(f"code commit {commit} is not planned ref {entry['repo_ref']}")
            elif not isinstance(commit, str):
                summary["code_commit"] = None  # pre-#36 Runs record no provenance; check the ref by hand
            summary["levels"] = entry["levels"]
            summary["compare_to"] = entry["compare_to"]
            summary["factors"] = entry["factors"]
        out["variants"][name] = {**summary, "notes": notes}
    for name, summary in out["variants"].items():
        other = summary.get("compare_to")
        if other in out["variants"]:
            diff = sorted(k for k in SHARED if summary["config"].get(k) != out["variants"][other]["config"].get(k))
            if diff:
                summary["notes"].append(f"not comparable with {other}: {diff} differ")
        summary["comparable"] = not summary["notes"]
    for name in plan["variants"]:
        if name not in runs:
            out["variants"][name] = {"unavailable": "no Run supplied"
                                     + (" (optional variant)" if plan["variants"][name]["optional"] else "")}
    return out


def _cell(metric: Any) -> str:
    if not isinstance(metric, dict):
        return str(metric)
    if "unavailable" in metric:
        return "n/a"
    value = metric["value"]
    return f"{value:.3g}" if isinstance(value, float) else json.dumps(value) if isinstance(value, dict) else str(value)


def markdown(summary: dict[str, Any]) -> str:
    rows = [("Solved", "success", "solved"), ("Task success", "success", "task_success"),
            ("Statuses", "termination", "status_counts"), ("Output tokens", "tokens", "output_tokens_total"),
            ("Reasoning tokens", "tokens", "reasoning_tokens"), ("Cache hit rate", "tokens", "cache_hit_rate"),
            ("TTFT (s)", "serving", "ttft_s"), ("Decode tok/s/user", "serving", "decode_tok_s_per_user"),
            ("Compaction requests", "serving", "compaction_requests"), ("Verify calls", "lean", "verify_calls"),
            ("Compile timeouts", "lean", "compile_timeouts"), ("Lean time (s)", "lean", "lean_time_s"),
            ("Verifier wait (s)", "lean", "verifier_wait_s"), ("Avg Task latency (s)", "latency", "avg_task_latency_s"),
            ("GPU-hours", "resources", "gpu_hours"), ("CPU/GPU utilization", "resources", "gpu_utilization")]
    names = list(summary["variants"])
    lines = [f"# Ablation summary ({summary['stage']}: {', '.join(summary['problem_ids'] or [])})", "",
             "| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for label, section, key in rows:
        cells = [_cell(v.get(section, {}).get(key)) if "unavailable" not in v else "not run" for v in summary["variants"].values()]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "n/a = unavailable for that Run; see the JSON for the reason and source of every value.", ""]
    for name, v in summary["variants"].items():
        if "unavailable" in v:
            lines.append(f"- **{name}**: {v['unavailable']}")
        else:
            lines.append(f"- **{name}** ({v['agent_mode']}, commit {v['code_commit']}): "
                         + ("comparable" if v["comparable"] else "; ".join(v["notes"])))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, required=True, help="plan.json from scripts/plan_ablations.py")
    parser.add_argument("runs", nargs="+", metavar="VARIANT=RUN_DIR")
    parser.add_argument("--out", type=Path, required=True, help="Output prefix (.json and .md are written)")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    runs = {k: Path(v) for k, v in (item.split("=", 1) for item in args.runs)}
    summary = compare(plan, args.plan.parent, runs)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    args.out.with_suffix(".md").write_text(markdown(summary), encoding="utf-8")
    print(markdown(summary))


if __name__ == "__main__":
    main()
