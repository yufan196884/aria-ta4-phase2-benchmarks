# Phase 1 metrics files

Each graded Run has the four Phase 1 (TEASBench) result files in its Run directory, with Phase 1's file names, top-level sections and field names, so the website maintainer's post-processing reads them unchanged:

| File | Written by | Content |
|---|---|---|
| `metadata_putnambench-<language>_<YYYYMMDD_HHMMSS>.json` | Grader pass | `hardware`, `model_config`, `system_environment` (Phase 1), plus `metric_definitions` and `putnambench` |
| `metrics_putnambench-<language>_<YYYYMMDD_HHMMSS>.json` | Grader pass | `performance`, `agentic`, `quality`, `hardware` (Phase 1), plus `putnambench` |
| `detailed-results_putnambench-<language>_<YYYYMMDD_HHMMSS>.jsonl` | Recording proxy, during the Run | One row per Model request |
| `output-data_putnambench-<language>_<YYYYMMDD_HHMMSS>.jsonl` | Grader pass | One row per Task |

The timestamp is the Run's start (UTC). The Grader writes the three files after every pass, because task success needs its verdicts. To rewrite them for an already graded Run, for example after a metrics fix:

```bash
python -m aria_ta4_phase2.metrics.phase1_files <run_dir>
```

The formulas are in `src/aria_ta4_phase2/metrics/aggregator.py`. They are **ported** from AgentCAP (commit `d687dbe`), with a source citation on each, and nothing imports AgentCAP.

## Metrics

All of them are computed from the recording proxy's `detailed-results` rows, `tasks.jsonl` (Task status, timestamps and Grader verdicts), `run_summary.json` and the Verifier-call log. Compaction requests count toward every token and speed metric.

| Metric | Field | Definition |
|---|---|---|
| TTFT per user | `performance.ttft` (`p99_ttft`) | Mean `prefill_time_s` over **all** Model requests with a streamed token, compaction included. Phase 1 sources disagree here (some average each Task's first request), so this definition is recorded in the metadata. |
| TPOT | `performance.tpot` | Total `decode_time_s` / total `output_tokens`, over requests with a streamed token and output tokens. `p99_tpot` is the 99th percentile of per-Task TPOT, as in Phase 1. |
| Tokens/s per user | `performance.output_throughput_tok_s` | Total output tokens / total decode time (= 1 / TPOT). |
| Task latency | `performance.avg_e2e_latency_s`, `p50_…`, `p99_…` | Task `wall_time_s` (agent-session start to stop) over every Task, whatever its status. Grading is excluded. |
| Tokens/task | `agentic.avg_total_input_tokens`, `avg_total_output_tokens` | Per-Task sums of engine-reported prompt and completion tokens (reasoning included), averaged over Tasks. |
| Tool calls/task | `agentic.avg_tool_call_count` | Tool calls the model issued, summed per Task and averaged. |
| Task success | `quality.acc` | Solved / N. N is always the full Problem selection, so Tasks that errored, were not graded (`grader_error`) or never ran count as not Solved. |

Percentiles use linear interpolation between closest ranks (`statistics.quantiles`, `method="inclusive"`), as Phase 1 does. Every definition is in `metadata_….json` under `metric_definitions`.

## Putnam-specific additions

These fields are only **added**. No Phase 1 field is renamed, repurposed or replaced, and the Phase 1 sections keep exactly their Phase 1 fields.

- `metrics_….putnambench`: N, Solved, task success, grader errors and reason counts, Task status counts (`completed`/`wall_clock_exhausted`/`token_cap_exhausted`/`error`), the request-kind split (`agent`/`compaction` requests and tokens), failed requests, Verifier-call latency (count, calls per Task, mean/p50/p99, timeouts), mean tool wait per Task, and requested, peak and average Task concurrency.
- `metadata_….putnambench`: Problem IDs, PutnamBench commit, prompt and harness-patch hashes, agent settings, grading summary and the full run config.
- `output-data` rows: `problem_id`, `status`, `solved`, `seed`, timestamps, cached tokens, the request-kind split, failed requests and, for answer-style Problems, `submitted_solution` and `reference_solution`.
- `detailed-results` rows: `request_kind`, HTTP status, timestamps, request latency and the other proxy fields (see [deepseek_harness.md](deepseek_harness.md#recording-proxy)).

Verifier-call latency comes from `verifier-calls.jsonl`. The Lean MCP tool appends one line per `verify_lean` call that reaches the Verifier, with its concurrency `slot`, and each call is assigned to the Task of that slot that was running when it started. Runs from before this log existed get `verifier_calls: null`.

## Concurrency

Three fields in `metrics_….putnambench`, all new (no Phase 1 field is replaced):

| Field | Definition |
|---|---|
| `requested_concurrency` | The run config's `concurrency`: the most Tasks the runner lets run at once. |
| `peak_task_concurrency` | The most Tasks running at once, from each Task's `started_at`/`ended_at`. A Task that starts as another ends does not overlap it. This is the reported operating point. It is also Phase 1's `system_environment.observed_max_concurrency` in `metadata_`. |
| `average_task_concurrency` | Sum of Task latencies ÷ Run wall time (`e2e_s`), clamped to at least 1, and 1 when it cannot be derived. Cost and energy are divided across Tasks by this value. Ported from TEASBench (`6b98e27`, `postprocessing/agentic_cost_metrics/compute_agentic_cost.py::achieved_concurrency`). |

`peak_simultaneous_model_requests` (also `observed_max_simultaneous_llm_requests` in `metadata_`) is the most Model requests in flight at once.

## Run-config labels

`engine_version`, `precision`, `cpu_type` and `num_cpus` are optional run-config fields (default `null`). They are only recorded in the Phase 1 files: in `system_environment.<engine>_version`, `model_config.precision`, `hardware.cpu_type`/`num_cpus`, and `metrics_….hardware.<engine>_version`.

## Not yet produced

Cost (tasks/$), energy (tasks/kJ, decode tokens/J) and GPU/CPU utilization. The utilization fields are empty strings, as in Phase 1.

## Testing

`tests/test_phase1_metrics.py` checks the formulas on synthetic records and compares the four files' keys and value types against a trimmed Phase 1 sample in `tests/fixtures/phase1_sample/`.
