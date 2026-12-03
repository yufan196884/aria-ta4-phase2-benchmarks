"""Phase 1 (TEASBench) agentic metrics from recording-proxy rows and Grader verdicts.

The formulas are ported from AgentCAP (the Phase 1 producer) at commit
``AGENTCAP_COMMIT``; each one cites its source. Nothing here imports AgentCAP,
and nothing does I/O: :func:`compute_metrics` takes plain records and returns
the ``metrics_`` sections, so the formulas can be tested on synthetic data.

Two definitions differ from some Phase 1 sources, which disagree among
themselves; both are recorded in the metadata (:data:`METRIC_DEFINITIONS`):

- **TTFT** is the mean ``prefill_time_s`` over *all* model requests
  (``agent_cap/agents/teas_output.py::write_teas_outputs``), not the mean over
  Tasks of the first request's (``agent_cap/imo_output.py::reconstruct_request_timings``).
- **TPOT** is total decode time / total output tokens over the whole Run,
  not the mean of per-Task TPOTs.

Compaction requests count toward every token and speed metric; the
request-kind split is reported separately as an addition.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import math
import statistics
from typing import Any, Iterable, Mapping, Optional, Sequence

from aria_ta4_phase2.metrics.cost_energy import TEASBENCH_COMMIT, compute_cost_energy
from aria_ta4_phase2.runners.task_budget import TASK_STATUSES

AGENTCAP_COMMIT = "d687dbeb57407fb5f89e18717f4632364119beee"
REQUEST_KINDS = ("agent", "compaction")

METRIC_DEFINITIONS: dict[str, str] = {
    "source": f"Formulas ported from AgentCAP {AGENTCAP_COMMIT} (agent_cap/imo_output.py, "
              "agent_cap/agents/teas_output.py); no AgentCAP dependency.",
    "model_requests": "Every chat-completions request the recording proxy saw during a Task (one "
                      "detailed-results row each), agent and compaction requests alike.",
    "ttft": "Mean prefill_time_s (first streamed token - request start) over ALL model requests with a "
            "streamed token, compaction included. Not the per-Task first-request TTFT some Phase 1 "
            "producers report.",
    "p99_ttft": "99th percentile of prefill_time_s over the same requests.",
    "tpot": "Total decode_time_s / total output_tokens over all model requests with a streamed token and "
            "output_tokens > 0 (decode_time_s = stream end - first streamed token).",
    "p99_tpot": "99th percentile over Tasks of each Task's decode time / output tokens (Phase 1).",
    "decode_time_s": "Sum of decode_time_s over the requests used for tpot.",
    "p99_decode_time_s": "99th percentile over Tasks of each Task's summed decode_time_s (Phase 1).",
    "output_throughput_tok_s": "Tokens/s per user: total output_tokens / total decode_time_s over the "
                               "requests used for tpot (= 1 / tpot).",
    "e2e_s": "Run wall time as the runner measured it (run_summary.json wall_time_s): all Tasks, "
             "excluding grading. For a resumed Run, the sum of the runner sessions' wall times.",
    "avg_e2e_latency_s": "Mean Task latency (wall_time_s from agent-session start to stop), over every "
                         "Task with a record whatever its status. Grading is excluded, unlike Phase 1 "
                         "whose latency included the LLM judge.",
    "p50_e2e_latency_s": "Median Task latency.",
    "p99_e2e_latency_s": "99th percentile of Task latency.",
    "examples_per_second": "Tasks / e2e_s.",
    "tokens_per_task": "avg_total_input_tokens / avg_total_output_tokens: per-Task sums of engine-reported "
                       "prompt_tokens / completion_tokens (reasoning included), averaged over Tasks.",
    "tool_calls_per_task": "avg_tool_call_count: tool calls the model issued (num_tool_calls of each "
                           "request), summed per Task and averaged over Tasks.",
    "acc": "Task success: Tasks the Grader marked Solved / N, where N is the full Problem selection. "
           "Tasks that were not graded, errored or are missing count as not Solved.",
    "percentiles": "Linear interpolation between closest ranks (statistics.quantiles, method='inclusive').",
    "verifier_call_latency_s": "Wall time of each verify_lean call that reached the Verifier, as timed "
                               "by the Lean MCP tool (Putnam-specific addition). Each call is assigned to "
                               "the Task of its concurrency slot that was running when it started.",
    "tool_wait_s": "Per Task: wall_time_s - sum of its model requests' request_latency_s, floored at 0 "
                   "(Putnam-specific addition).",
    "retry_count": "Number of times an errored Task (infrastructure failure) was re-run from scratch by a "
                   "resume, over all resumes; retried_problem_ids lists those Tasks. Only the last attempt "
                   "of a Task counts in every metric; task success stays out of N (Putnam-specific addition).",
    "requested_concurrency": "The run config's concurrency: the most Tasks the runner lets run at once.",
    "peak_task_concurrency": "Largest number of Tasks running at once, from Task started_at/ended_at "
                             "(observed_max_concurrency). The reported operating point.",
    "average_task_concurrency": "Sum of Task latencies / e2e_s, clamped to at least 1 (1 when e2e_s is 0 "
                                "or no Task has a latency). Cost and energy are divided across Tasks by "
                                f"this value. Port of TEASBench {TEASBENCH_COMMIT[:7]} "
                                "postprocessing/agentic_cost_metrics/compute_agentic_cost.py::"
                                "achieved_concurrency.",
    "llm_active_s": "Per Task: the sum of its model requests' request_latency_s, capped at its wall_time_s "
                    "(= wall_time_s - tool_wait_s). Measured by the recording proxy; TEASBench estimates it "
                    "from TTFT/TPOT.",
    "buy_cost": "metrics_.cost.buy, TEASBench active_resource mode: (gpu_$/h x mean llm_active_s + "
                "cpu_$/h x mean tool_wait_s) / 3600 / average_task_concurrency, where each $/h = price x "
                "count x 1.2 / (5 yr x 0.9 utilisation in hours) + TDP x count / 1000 x $0.15/kWh "
                "(workstation tier: 3 yr x 0.4). tasks_per_usd = 1 / cost_per_task_usd. Port of TEASBench "
                f"{TEASBENCH_COMMIT[:7]} postprocessing/agentic_cost_metrics/compute_agentic_cost.py.",
    "rent_cost": "metrics_.cost.rent: avg_e2e_latency_s x rent_usd_per_gpu_hour (run config) x num_gpus / 3600 "
                 "/ average_task_concurrency (TEASBench compute_costs_lumped). Null without a rent price.",
    "hardware_catalog": "The run config's accelerator label selects the entry (case and punctuation "
                        f"ignored). Ported from TEASBench {TEASBENCH_COMMIT[:7]} "
                        "postprocessing/moe_cost_metrics/hardware_catalog.py; values it lacks are null "
                        "placeholders, and every figure depending on one is null.",
    "energy": "metrics_.energy, an ESTIMATE from nameplate TDP, not measured power: joules_per_task = "
              "((gpu TDP x num_gpus + host CPU TDP x num_cpus) x mean llm_active_s + idle draw x num_gpus x "
              "mean tool_wait_s) / average_task_concurrency; tasks_per_kj = 1000 / joules_per_task; "
              "decode_tokens_per_joule = avg_total_output_tokens / joules_per_task. Idle draw is a "
              "placeholder (TEASBench has none), so these are null until it is sourced.",
}


# --- statistics (ported) ----------------------------------------------------

def finite_nonnegative(value: Any) -> Optional[float]:
    """Port of ``agent_cap/imo_output.py::_finite_nonnegative_number``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) and parsed >= 0.0 else None


def mean(values: Sequence[float]) -> Optional[float]:
    """Port of ``agent_cap/imo_output.py::_mean``."""
    return float(statistics.mean(values)) if values else None


def median(values: Sequence[float]) -> Optional[float]:
    """As ``p50_e2e_latency_s`` in ``agent_cap/imo_output.py::write_metrics_file``."""
    return float(statistics.median(values)) if values else None


def p99(values: Sequence[float]) -> Optional[float]:
    """Port of ``agent_cap/imo_output.py::_p99``."""
    if not values:
        return None
    if len(values) == 1:
        return float(values[0])
    return float(statistics.quantiles(values, n=100, method="inclusive")[98])


def average_concurrency(latencies: Sequence[float], wall_time_s: float) -> float:
    """Mean Tasks in flight: sum of Task latencies / Run wall time, clamped to at least 1.

    Port of TEASBench ``postprocessing/agentic_cost_metrics/compute_agentic_cost.py::achieved_concurrency``
    (with per-Task latencies): 1.0 when it cannot be derived (no wall time or no latencies).
    """
    if wall_time_s <= 0 or not latencies:
        return 1.0
    return max(1.0, sum(latencies) / wall_time_s)


def peak_overlap(intervals: Iterable[tuple[datetime, datetime]]) -> int:
    """Largest number of intervals open at once; an interval ending as another starts does not overlap it."""
    events = []
    for start, end in intervals:
        events.append((start, 1))
        events.append((max(start, end), -1))
    events.sort(key=lambda e: (e[0], e[1]))  # ends (-1) before starts (+1) at the same instant
    current = peak = 0
    for _, step in events:
        current += step
        peak = max(peak, current)
    return peak


# --- per-Task aggregation ---------------------------------------------------

@dataclass
class TaskTotals:
    """One Task's model requests, summed (one ``output-data`` row's numbers)."""
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    tool_calls: int = 0
    max_input_tokens: int = 0
    failed_requests: int = 0
    request_latency_s: float = 0.0
    # Requests with a streamed token and output tokens: the TPOT population.
    decode_time_s: float = 0.0
    decoded_output_tokens: int = 0
    by_kind: dict[str, dict[str, int]] = field(
        default_factory=lambda: {k: {"requests": 0, "input_tokens": 0, "output_tokens": 0} for k in REQUEST_KINDS})

    def add(self, row: Mapping[str, Any]) -> None:
        input_tokens = int(row.get("input_tokens") or 0)
        output_tokens = int(row.get("output_tokens") or 0)
        self.requests += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cached_tokens += int(row.get("cached_tokens") or 0)
        self.tool_calls += int(row.get("num_tool_calls") or 0)
        self.max_input_tokens = max(self.max_input_tokens, input_tokens)
        if row.get("http_status", 200) != 200 or row.get("client_disconnected"):
            self.failed_requests += 1
        self.request_latency_s += finite_nonnegative(row.get("request_latency_s")) or 0.0
        decode = finite_nonnegative(row.get("decode_time_s"))
        if decode is not None and output_tokens > 0:
            self.decode_time_s += decode
            self.decoded_output_tokens += output_tokens
        kind = row.get("request_kind") if row.get("request_kind") in REQUEST_KINDS else "agent"
        split = self.by_kind[kind]
        split["requests"] += 1
        split["input_tokens"] += input_tokens
        split["output_tokens"] += output_tokens

    @property
    def tpot_s(self) -> Optional[float]:
        return self.decode_time_s / self.decoded_output_tokens if self.decoded_output_tokens else None


def task_totals(rows: Iterable[Mapping[str, Any]]) -> dict[int, TaskTotals]:
    """``detailed-results`` rows summed per Task (``example_index``)."""
    totals: dict[int, TaskTotals] = {}
    for row in rows:
        totals.setdefault(int(row["example_index"]), TaskTotals()).add(row)
    return totals


def _parse_time(value: Any) -> Optional[datetime]:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def assign_verifier_calls(calls: Iterable[Mapping[str, Any]],
                          records: Iterable[Mapping[str, Any]]) -> dict[int, list[float]]:
    """Latencies of the Verifier calls that started within each Task's [started_at, ended_at].

    Under concurrency several Tasks overlap, so a call and a Task that both carry a
    concurrency ``slot`` only match when the slots agree (one Task per slot at a time).
    """
    spans = []
    for record in records:
        start, end = _parse_time(record.get("started_at")), _parse_time(record.get("ended_at"))
        if start is not None and end is not None:
            spans.append((start, end, int(record["task_index"]), record.get("slot")))
    out: dict[int, list[float]] = {}
    for call in calls:
        started, latency = _parse_time(call.get("started_at")), finite_nonnegative(call.get("latency_s"))
        if started is None or latency is None:
            continue
        call_slot = call.get("slot")
        for start, end, index, slot in spans:
            if call_slot is not None and slot is not None and call_slot != slot:
                continue
            if start <= started <= end:
                out.setdefault(index, []).append(latency)
                break
    return out


# --- the metrics_ file ------------------------------------------------------

def compute_metrics(*, n: int, records: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]],
                    wall_time_s: float, eval_judge: str, hardware: Mapping[str, Any],
                    verifier_calls: Optional[Sequence[Mapping[str, Any]]] = None,
                    requested_concurrency: int = 1,
                    rent_usd_per_gpu_hour: Optional[float] = None) -> dict[str, Any]:
    """The ``metrics_`` sections: Phase 1's four, unchanged, plus ``putnambench``, ``cost`` and ``energy``.

    ``records`` are graded ``tasks.jsonl`` records (one per Task that ran),
    ``rows`` the ``detailed-results`` rows, ``n`` the Problem selection size.
    ``verifier_calls`` is None when the Run kept no Verifier-call log.
    ``hardware`` carries the run config's ``gpu_type`` label and ``num_gpus``, which
    select the cost catalog entry.
    """
    if n < 1:
        raise ValueError("n must be positive")
    totals = task_totals(rows)
    indexes = [int(r["task_index"]) for r in records]
    per_task = [totals.get(i, TaskTotals()) for i in indexes]
    tasks = len(per_task)

    # agent_cap/imo_output.py::write_metrics_file, "performance" (latencies from the runner's Task clock).
    latencies = [v for v in (finite_nonnegative(r.get("wall_time_s")) for r in records) if v is not None]
    # TTFT over all requests: agent_cap/agents/teas_output.py::write_teas_outputs (ttfts).
    ttfts = [v for v in (finite_nonnegative(row.get("prefill_time_s")) for row in rows) if v is not None]
    total_decode = sum(t.decode_time_s for t in per_task)
    total_decoded_tokens = sum(t.decoded_output_tokens for t in per_task)
    task_tpots = [t.tpot_s for t in per_task if t.tpot_s is not None]
    task_decodes = [t.decode_time_s for t in per_task if t.decoded_output_tokens]
    performance = {
        "e2e_s": float(wall_time_s),
        "avg_e2e_latency_s": mean(latencies),
        "p50_e2e_latency_s": median(latencies),
        "p99_e2e_latency_s": p99(latencies),
        "examples_per_second": tasks / wall_time_s if wall_time_s > 0 else 0.0,
        "ttft": mean(ttfts),
        "p99_ttft": p99(ttfts),
        "tpot": total_decode / total_decoded_tokens if total_decoded_tokens else None,
        "p99_tpot": p99(task_tpots),
        "decode_time_s": total_decode if total_decoded_tokens else None,
        "p99_decode_time_s": p99(task_decodes),
        # agent_cap/imo_output.py::write_metrics_file: total_output / total_decode_time.
        "output_throughput_tok_s": total_decoded_tokens / total_decode if total_decode > 0 else None,
    }

    # agent_cap/imo_output.py::write_metrics_file, "agentic".
    total_input = sum(t.input_tokens for t in per_task)
    total_output = sum(t.output_tokens for t in per_task)
    total_cached = sum(t.cached_tokens for t in per_task)
    total_requests = sum(t.requests for t in per_task)
    agentic = {
        "avg_total_input_tokens": mean([float(t.input_tokens) for t in per_task]),
        "avg_total_output_tokens": mean([float(t.output_tokens) for t in per_task]),
        "avg_tool_call_count": mean([float(t.tool_calls) for t in per_task]),
        "avg_num_requests": mean([float(t.requests) for t in per_task]),
        "avg_input_tokens_per_request": total_input / total_requests if total_requests else None,
        "avg_output_tokens_per_request": total_output / total_requests if total_requests else None,
        "avg_max_input_tokens_per_request": mean([float(t.max_input_tokens) for t in per_task]),
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "total_cached_tokens": total_cached,
        "avg_cache_hit_rate": total_cached / total_input if total_input else 0.0,
        "total_requests": total_requests,
        "total_tool_calls": sum(t.tool_calls for t in per_task),
    }

    # Task success out of N, always: agent_cap/imo_output.py::write_metrics_file ("acc") divides by
    # the number of results; here every Problem of the selection counts, run or not.
    solved = sum(1 for r in records if r.get("solved") is True)
    quality = {"acc": solved / n, "claim_coverage": "", "eval_judge": eval_judge}

    extras = _putnam_extras(
        n=n, records=records, rows=rows, per_task=per_task, totals=totals, solved=solved,
        latencies=latencies, wall_time_s=wall_time_s, verifier_calls=verifier_calls,
        requested_concurrency=requested_concurrency)
    split = [s for s in (active_and_tool_wait(r, totals) for r in records) if s is not None]
    return {
        "performance": performance,
        "agentic": agentic,
        "quality": quality,
        "hardware": dict(hardware),
        "putnambench": extras,
        **compute_cost_energy(
            hardware_label=str(hardware.get("gpu_type") or ""), num_gpus=int(hardware.get("num_gpus") or 0),
            rent_usd_per_gpu_hour=rent_usd_per_gpu_hour,
            avg_e2e_latency_s=performance["avg_e2e_latency_s"],
            avg_llm_active_s=mean([a for a, _ in split]), avg_tool_wait_s=mean([w for _, w in split]),
            avg_output_tokens=agentic["avg_total_output_tokens"],
            average_task_concurrency=extras["average_task_concurrency"]),
    }


def active_and_tool_wait(record: Mapping[str, Any], totals: Mapping[int, TaskTotals]) -> Optional[tuple[float, float]]:
    """(LLM-active s, Tool wait s) of one Task: its model requests' latency capped at its latency, and the rest.

    None for a Task with no latency, so the means cover the same Tasks as avg_e2e_latency_s.
    """
    wall = finite_nonnegative(record.get("wall_time_s"))
    if wall is None:
        return None
    active = min(wall, totals.get(int(record["task_index"]), TaskTotals()).request_latency_s)
    return active, wall - active


def _putnam_extras(*, n, records, rows, per_task, totals, solved, latencies, wall_time_s,
                   verifier_calls, requested_concurrency) -> dict[str, Any]:
    status_counts = {s: 0 for s in TASK_STATUSES}
    for record in records:
        if record.get("status") in status_counts:
            status_counts[record["status"]] += 1
    reasons: dict[str, int] = {}
    for record in records:
        details = record.get("eval_details")
        if isinstance(details, dict) and details.get("reason"):
            reasons[details["reason"]] = reasons.get(details["reason"], 0) + 1

    by_kind = {k: {"requests": 0, "input_tokens": 0, "output_tokens": 0} for k in REQUEST_KINDS}
    for t in per_task:
        for kind, split in t.by_kind.items():
            for key, value in split.items():
                by_kind[kind][key] += value

    intervals = [(s, e) for s, e in ((_parse_time(r.get("started_at")), _parse_time(r.get("ended_at")))
                                     for r in records) if s is not None and e is not None]
    request_intervals = [(s, e) for s, e in ((_parse_time(r.get("request_started_at")),
                                              _parse_time(r.get("request_ended_at"))) for r in rows)
                         if s is not None and e is not None]

    verifier: Optional[dict[str, Any]] = None
    if verifier_calls is not None:
        all_latencies = [v for v in (finite_nonnegative(c.get("latency_s")) for c in verifier_calls)
                         if v is not None]
        assigned = assign_verifier_calls(verifier_calls, records)
        verifier = {
            "total_calls": len(all_latencies),
            "avg_calls_per_task": mean([float(len(assigned.get(int(r["task_index"]), []))) for r in records]),
            "avg_latency_s": mean(all_latencies),
            "p50_latency_s": median(all_latencies),
            "p99_latency_s": p99(all_latencies),
            "total_latency_s": sum(all_latencies),
            "timeouts": sum(1 for c in verifier_calls if c.get("error_type") in {"timeout", "compile_timeout", "http_timeout"}),
        }

    tool_waits = [max(0.0, (finite_nonnegative(r.get("wall_time_s")) or 0.0)
                      - totals.get(int(r["task_index"]), TaskTotals()).request_latency_s) for r in records]
    graded = [r for r in records if "eval_passed" in r]
    return {
        "num_tasks": n,
        "tasks_with_record": len(records),
        "solved": solved,
        "task_success": solved / n,
        "graded_tasks": len(graded),
        "grader_errors": sum(1 for r in graded if r.get("solved") is None),
        "grader_reason_counts": dict(sorted(reasons.items())),
        "status_counts": status_counts,
        "requests_by_kind": by_kind,
        "failed_requests": sum(t.failed_requests for t in per_task),
        "verifier_calls": verifier,
        "avg_tool_wait_s": mean(tool_waits),
        "requested_concurrency": requested_concurrency,
        "peak_task_concurrency": peak_overlap(intervals),
        "average_task_concurrency": average_concurrency(latencies, wall_time_s),
        "peak_simultaneous_model_requests": peak_overlap(request_intervals),
    }
