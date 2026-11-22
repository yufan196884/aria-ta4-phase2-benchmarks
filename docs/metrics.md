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

- `metrics_….putnambench`: N, Solved, task success, grader errors and reason counts, Task status counts (`completed`/`wall_clock_exhausted`/`token_cap_exhausted`/`error`), the request-kind split (`agent`/`compaction` requests and tokens), failed requests, Verifier-call latency (count, calls per Task, mean/p50/p99, timeouts), mean tool wait per Task, requested, peak and average Task concurrency, and the retries: `retry_count` (re-runs of errored Tasks over all resumes), `retried_problem_ids` and `resumes` (how many times the Run was resumed).
- `metadata_….putnambench`: Problem IDs, PutnamBench commit, prompt and harness-patch hashes, agent settings, grading summary, the full run config, `retry_count`, `retried_problem_ids` and the `resumes` entries.
- `output-data` rows: `problem_id`, `status`, `solved`, `seed`, timestamps, cached tokens, the request-kind split, failed requests, `retries` and, for answer-style Problems, `submitted_solution` and `reference_solution`.

**Resumed Runs.** A [resume](deepseek_harness.md#resuming-a-run) re-runs only errored and never-started Tasks and moves the discarded attempts' records, model requests and Verifier calls to `superseded/`, so every metric covers the last attempt of each Task only. Task success stays Solved / N. `e2e_s` is the sum of the runner sessions' wall times (`run_summary.json`), so average task concurrency, cost and energy exclude the time between sessions. Peak task concurrency is computed over all the last attempts' intervals, so it never counts Tasks from different sessions together. A resume clears the grading and moves the old Phase 1 files aside; grading again regenerates them.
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

## Cost and energy

Two new top-level sections in `metrics_…json`, `cost` and `energy`. No Phase 1 field is replaced. The formulas and hardware catalog are in `src/aria_ta4_phase2/metrics/cost_energy.py`. They are **ported** from TEASBench (`6b98e27`: `postprocessing/agentic_cost_metrics/compute_agentic_cost.py` and `postprocessing/moe_cost_metrics/hardware_catalog.py`), and nothing imports TEASBench.

**Hardware catalog.** The run config's `accelerator` label selects the entry, ignoring case and punctuation (`H100`, `h-100` → `h100`; `RTX 6000` → `rtx6000`). `accelerator_count` is N. Each entry carries the GPU price and TDP, the host CPUs and their price and TDP, all with source URLs. For example, `h100` is $27,000, 700 W, with 2× Xeon Platinum 8468 ($7,214, 350 W each). Values TEASBench lacks are `null` placeholders with a note, never invented numbers: B100 and RTX 6000 entirely, and the idle draw of every part. Any figure that depends on a placeholder is `null`. A label that is not catalogued gives `cost.buy: null` and null energy.

**Time split.** For each Task, LLM-active time is the sum of its model requests' `request_latency_s`, capped at the Task's latency. Tool wait is the rest. Both are measured by the recording proxy; TEASBench estimates them from TTFT and TPOT because its files have no per-request timing. Their means over Tasks are `cost.avg_llm_active_s` and `cost.avg_tool_wait_s`. `C` below is `average_task_concurrency`.

| Field | Definition |
|---|---|
| `cost.buy.tasks_per_usd` | 1 / `cost_per_task_usd`. TEASBench `active_resource` mode: `(gpu_$/h × llm_active_s + cpu_$/h × tool_wait_s) / 3600 / C`, where `gpu_$/h = price × N × 1.2 / lifetime_h + TDP × N / 1000 × $0.15/kWh` and `cpu_$/h` is the same for the host CPUs. For datacentre parts, `lifetime_h` is 5 years × 0.9 utilisation (39,420 h); for workstation parts it is 3 years × 0.4. The GPU and CPU parts and both hourly rates are reported. |
| `cost.rent.tasks_per_usd` | 1 / `cost_per_task_usd`, where `cost_per_task_usd = avg_e2e_latency_s × rent_usd_per_gpu_hour × N / 3600 / C` (TEASBench lumped rent). `rent_usd_per_gpu_hour` is a run-config field (default `null`, which leaves rent cost `null`). It is recorded in `cost.rent.price_per_gpu_hour_usd`. |
| `energy.joules_per_task` | **Estimate** (`is_estimate: true`, `basis: "nameplate"`): `((GPU TDP × N + host CPU TDP × M) × llm_active_s + idle draw × N × tool_wait_s) / C`. This follows the TEASBench site's method: nameplate TDP at full draw, no measured power. |
| `energy.tasks_per_kj` | 1000 / `joules_per_task`. |
| `energy.decode_tokens_per_joule` | `agentic.avg_total_output_tokens` / `joules_per_task` (reasoning tokens included). |

Because idle draw is a placeholder for every part, the three energy figures are `null` until an idle-draw value is sourced in `GPU_IDLE_DRAW_W`. `cost.hardware_label`, `catalog_key` and `num_gpus` record which entry was used. The definitions are also in `metadata_….json` under `metric_definitions` (`buy_cost`, `rent_cost`, `energy`, `hardware_catalog`).

## Serving-engine telemetry

**Extra data only.** Every metric above comes from the recording proxy; nothing here changes a Phase 1 field. The code is in `src/aria_ta4_phase2/serving/engine_telemetry.py`.

**Snapshots.** If the run config sets `engine_metrics_url` (e.g. `http://localhost:8000/metrics`), the runner scrapes it at the start and end of each runner session (the Run and each resume), and every `engine_metrics_interval_s` seconds in between if that is set. Each scrape is saved raw in `engine-metrics/<session>-<seq>-<label>.prom` (label `before`, `interval` or `after`) and indexed in `engine-metrics/snapshots.jsonl` (session, sequence number, label, time, file, error). A failed scrape is logged there with its error and never fails the Run. With no `engine_metrics_url`, nothing is scraped and `engine_telemetry` is `null` everywhere.

**Adapters.** A serving-engine telemetry adapter, chosen by the run config's `engine` (case-insensitive), knows the engine's metric names and how it reports its context length. Only `vllm` exists so far. To add one (e.g. SGLang), define an `EngineTelemetryAdapter` with that engine's metric names (overriding `context_length` if it is not in `/v1/models`) and `register_adapter` it; the runner does not change. For an engine with no adapter, raw snapshots are still saved, but no headline values or context length are extracted.

**Context length.** `metadata.json.engine_telemetry` (and `metadata_….putnambench.engine_telemetry`) records the adapter, the metrics URL and interval, and `engine_context_length`: for vLLM, `max_model_len` of the served model from `GET <llm_base_url>/models` (`null` if unavailable). `context_window_matches` says whether it equals the run config's `context_window`. It is only queried when `engine_metrics_url` is set.

**`metrics_….engine_telemetry`** (new top-level section): snapshot and failed-scrape counts, and per runner session (`sessions`) and summed over them (`total`):

| Field | vLLM metric | Value |
|---|---|---|
| `counters.prompt_tokens`, `generation_tokens` | `vllm:prompt_tokens_total`, `vllm:generation_tokens_total` | last − first snapshot |
| `counters.requests_finished` | `vllm:request_success_total` (all finish reasons) | last − first |
| `counters.preemptions` | `vllm:num_preemptions_total` | last − first |
| `counters.prefix_cache_queries`, `prefix_cache_hits` | `vllm:prefix_cache_queries_total`, `…_hits_total` | last − first |
| `histograms.time_to_first_token_s` | `vllm:time_to_first_token_seconds` | count, sum, mean and cumulative buckets, last − first |
| `histograms.inter_token_latency_s`, `e2e_request_latency_s` | `vllm:inter_token_latency_seconds` (older: `time_per_output_token_seconds`), `vllm:e2e_request_latency_seconds` | as above |
| `gauges_peak.requests_running`, `requests_waiting`, `kv_cache_usage` | `vllm:num_requests_running`, `…_waiting`, `vllm:kv_cache_usage_perc` | highest value in any of the session's snapshots |

A session runs from its first to its last saved snapshot (`after`, or the last `interval` one if it was interrupted). Series are summed over label sets (e.g. data-parallel engines), except KV-cache usage, which takes the highest. A metric the engine does not expose is `null`. If a counter went down (the engine restarted mid-session) it is `null` and listed in `counter_resets`. `total` is `null` unless every session has values. These values are **engine-wide**: they include any other client's requests and the requests of Task attempts a resume later superseded, so they need not match the recording-proxy metrics.

## Not yet produced

GPU/CPU utilization. The utilization fields are empty strings, as in Phase 1.

## Testing

`tests/test_engine_telemetry.py` checks the snapshots, the vLLM adapter and a plugged-in second adapter against a fake engine. `tests/test_cost_energy.py` reproduces a hand-calculated 8×H100 cost and energy example. `tests/test_phase1_metrics.py` checks the formulas on synthetic records and compares the four files' keys and value types against a trimmed Phase 1 sample in `tests/fixtures/phase1_sample/`.
