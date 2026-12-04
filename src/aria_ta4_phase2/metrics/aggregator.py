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
    "token_accounting": "metrics_.putnambench.token_accounting (Putnam-specific addition; Phase 1 fields "
                        "unchanged). output_tokens_completed_exact: engine-reported completion_tokens of "
                        "completed requests. output_tokens_cancelled_measured: the latest engine usage report "
                        "of cancelled requests (client disconnect or broken upstream stream; only with "
                        "continuous usage stats). output_tokens_cancelled_estimated: cancelled requests with no "
                        "engine usage, estimated as the number of streamed token-bearing chunks (an ESTIMATE). "
                        "output_tokens_total = the three summed; its provenance says whether it includes "
                        "partial engine counts or estimates, and output_tokens_total_complete is false when "
                        "some request reported no usage and had nothing to estimate from (missing_usage). "
                        "cached_tokens separates requests whose engine reported prompt_tokens_details."
                        "cached_tokens (zero included) from those that did not (unknown, not a miss); "
                        "hit_rate_over_reported_requests uses only the former. Per-Task counts come from the "
                        "recording proxy's per-request rows; engine-wide counters (engine_telemetry) are "
                        "never allocated to Tasks.",
    "limitation_counts": "Tasks per recorded limitation: max_tokens_finish (the Harness ended the session "
                         "because the final model request hit max_output_tokens_per_request), "
                         "context_window_clamped (the same, but the Harness had lowered that request's output "
                         "limit because the history nearly filled the context window) and "
                         "context_window_exceeded (the Harness could not fit the history in the context "
                         "window; status context_exhausted).",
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

def _kind_split() -> dict[str, Any]:
    return {"requests": 0, "input_tokens": 0, "output_tokens": 0, "request_latency_s": 0.0,
            "failed_requests": 0, "cancelled_requests": 0, "estimated_output_tokens": 0}


def row_outcome(row: Mapping[str, Any]) -> str:
    """``completed``/``cancelled``/``failed``; inferred for rows written before the field existed."""
    outcome = row.get("request_outcome")
    if outcome in ("completed", "cancelled", "failed"):
        return outcome
    if row.get("http_status", 200) != 200:
        return "failed"
    return "cancelled" if row.get("client_disconnected") else "completed"


def row_usage_status(row: Mapping[str, Any]) -> str:
    """``exact``/``partial``/``estimated``/``missing``; inferred for older rows."""
    status = row.get("usage_status")
    if status in ("exact", "partial", "estimated", "missing"):
        return status
    if not row.get("usage_reported"):
        return "missing"
    return "exact" if row_outcome(row) == "completed" else "partial"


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
    by_kind: dict[str, dict[str, Any]] = field(default_factory=lambda: {k: _kind_split() for k in REQUEST_KINDS})
    # Token-accounting provenance (Putnam-specific additions).
    completed_requests: int = 0
    cancelled_requests: int = 0
    http_failed_requests: int = 0
    output_tokens_exact: int = 0  # completed requests with an engine usage report
    output_tokens_cancelled_measured: int = 0  # cancelled requests' latest engine usage report
    output_tokens_cancelled_estimated: int = 0  # cancelled requests without usage: streamed-chunk count
    requests_missing_usage: int = 0  # completed or cancelled requests with no usage and no estimate
    cached_reported_requests: int = 0
    cached_unavailable_requests: int = 0
    cached_reported_input_tokens: int = 0  # prompt tokens of the requests that reported a cache count
    cached_reported_tokens: int = 0  # cached tokens of those requests
    length_finishes: int = 0
    late_requests: int = 0  # requests that ended after their Task was stopped
    finish_reasons: dict[str, int] = field(default_factory=dict)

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
        latency = finite_nonnegative(row.get("request_latency_s")) or 0.0
        self.request_latency_s += latency
        decode = finite_nonnegative(row.get("decode_time_s"))
        if decode is not None and output_tokens > 0:
            self.decode_time_s += decode
            self.decoded_output_tokens += output_tokens
        outcome, usage_status = row_outcome(row), row_usage_status(row)
        estimated = int(row.get("estimated_output_tokens") or 0) if usage_status == "estimated" else 0
        kind = row.get("request_kind") if row.get("request_kind") in REQUEST_KINDS else "agent"
        split = self.by_kind[kind]
        split["requests"] += 1
        split["input_tokens"] += input_tokens
        split["output_tokens"] += output_tokens
        split["request_latency_s"] += latency
        split["failed_requests"] += int(outcome == "failed")
        split["cancelled_requests"] += int(outcome == "cancelled")
        split["estimated_output_tokens"] += estimated

        if outcome == "completed":
            self.completed_requests += 1
        elif outcome == "cancelled":
            self.cancelled_requests += 1
        else:
            self.http_failed_requests += 1
        if usage_status == "exact":
            self.output_tokens_exact += output_tokens
        elif usage_status == "partial":
            self.output_tokens_cancelled_measured += output_tokens
        elif usage_status == "estimated":
            self.output_tokens_cancelled_estimated += estimated
        elif outcome != "failed":
            self.requests_missing_usage += 1
        if row.get("cached_tokens_reported"):
            self.cached_reported_requests += 1
            self.cached_reported_input_tokens += input_tokens
            self.cached_reported_tokens += int(row.get("cached_tokens") or 0)
        elif outcome != "failed" and usage_status != "missing":
            self.cached_unavailable_requests += 1
        finish = row.get("finish_reason")
        if finish is not None:
            self.finish_reasons[str(finish)] = self.finish_reasons.get(str(finish), 0) + 1
            self.length_finishes += int(finish == "length")
        self.late_requests += int(bool(row.get("finished_after_task_end")))

    @property
    def tpot_s(self) -> Optional[float]:
        return self.decode_time_s / self.decoded_output_tokens if self.decoded_output_tokens else None

    @property
    def output_tokens_total(self) -> int:
        """Generated tokens including cancelled requests: exact + measured + estimated."""
        return self.output_tokens_exact + self.output_tokens_cancelled_measured + self.output_tokens_cancelled_estimated

    def provenance(self) -> str:
        """How ``output_tokens_total`` was obtained (see ``token_accounting`` in METRIC_DEFINITIONS)."""
        if self.output_tokens_cancelled_estimated:
            return "includes_estimates"
        if self.output_tokens_cancelled_measured:
            return "includes_partial_engine_counts"
        return "exact"

    def accounting(self) -> dict[str, Any]:
        """The per-Task token-accounting fields of an ``output-data`` row."""
        return {
            "output_tokens_exact": self.output_tokens_exact,
            "output_tokens_cancelled_measured": self.output_tokens_cancelled_measured,
            "output_tokens_cancelled_estimated": self.output_tokens_cancelled_estimated,
            "output_tokens_total": self.output_tokens_total,
            "output_tokens_total_provenance": self.provenance(),
            "output_tokens_total_complete": self.requests_missing_usage == 0,
            "cancelled_requests": self.cancelled_requests,
            "requests_missing_usage": self.requests_missing_usage,
            "requests_cached_tokens_unavailable": self.cached_unavailable_requests,
            "length_finishes": self.length_finishes,
            "late_requests": self.late_requests,
        }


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


def token_accounting(per_task: Sequence[TaskTotals]) -> dict[str, Any]:
    """``metrics_.putnambench.token_accounting``: output and cache counts with their provenance."""
    def total(name: str) -> int:
        return sum(getattr(t, name) for t in per_task)

    exact, measured, estimated = (total("output_tokens_exact"), total("output_tokens_cancelled_measured"),
                                  total("output_tokens_cancelled_estimated"))
    missing = total("requests_missing_usage")
    reported_input = total("cached_reported_input_tokens")
    cached_reported = total("cached_reported_tokens")
    finish: dict[str, int] = {}
    for t in per_task:
        for reason, count in t.finish_reasons.items():
            finish[reason] = finish.get(reason, 0) + count
    return {
        "output_tokens_completed_exact": exact,
        "output_tokens_cancelled_measured": measured,
        "output_tokens_cancelled_estimated": estimated,
        "output_tokens_total": exact + measured + estimated,
        "output_tokens_total_provenance": ("includes_estimates" if estimated else
                                           "includes_partial_engine_counts" if measured else "exact"),
        "output_tokens_total_complete": missing == 0,
        "requests": {
            "completed": total("completed_requests"),
            "cancelled": total("cancelled_requests"),
            "failed": total("http_failed_requests"),
            "missing_usage": missing,
            "finished_after_task_end": total("late_requests"),
            "length_finishes": total("length_finishes"),
        },
        "cached_tokens": {
            "requests_reported": total("cached_reported_requests"),
            "requests_unavailable": total("cached_unavailable_requests"),
            "total_reported": cached_reported,
            "hit_rate_over_reported_requests": cached_reported / reported_input if reported_input else None,
            "complete": total("cached_unavailable_requests") == 0,
        },
        "finish_reason_counts": dict(sorted(finish.items())),
    }


def _limitation_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        if record.get("limitation"):
            counts[record["limitation"]] = counts.get(record["limitation"], 0) + 1
    return dict(sorted(counts.items()))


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

    by_kind = {k: _kind_split() for k in REQUEST_KINDS}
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
        "token_accounting": token_accounting(per_task),
        "limitation_counts": _limitation_counts(records),
        "verifier_calls": verifier,
        "avg_tool_wait_s": mean(tool_waits),
        "requested_concurrency": requested_concurrency,
        "peak_task_concurrency": peak_overlap(intervals),
        "average_task_concurrency": average_concurrency(latencies, wall_time_s),
        "peak_simultaneous_model_requests": peak_overlap(request_intervals),
    }
