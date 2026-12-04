# DeepSeek Harness integration: CPU-agent pilot

This integration uses a three-part architecture (on EIDF, see the [deployment recipes](../deploy/eidf/README.md)):

1. **GPU model service**: GLM-5.3-Flash on vLLM/SGLang with an OpenAI-compatible `/v1` endpoint.
2. **CPU Lean service**: Kimina 4.33.1 `/verify` endpoint.
3. **CPU benchmark Job**: Python runner launches a reusable DeepSeek Harness SDK runtime. Its single Lean MCP tool runs as a local stdio subprocess, forwarding code to Kimina over HTTP.

**Current scope:** the runner loads the official PutnamBench Lean 4 Problems from the pinned submodule and runs one Task per Problem. It does **not** grade final submissions or aggregate metrics: the separate [Grader](grader.md) does both after the Run (see [docs/metrics.md](metrics.md)). It records each Task's status, start and end timestamps, final response, finish reason and wall time, and one `detailed-results` row per model request (see [Recording proxy](#recording-proxy)). Successful Lean compilation in a `verify_lean` call is **not** a solve.

## Install

From the ARIA repository root, in an isolated CPU container or virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[harness]'
python -m unittest discover -s tests -v
```

The Python SDK is optional; ordinary users of this repository do not need it.

## Run config

A Run is described by one YAML run config, e.g. [`configs/runs/putnambench_lean4.yaml`](../configs/runs/putnambench_lean4.yaml): Language, `n`, served model ID, model endpoint (`llm_base_url`), Verifier endpoint (`verifier_url`), serving-engine name, hardware label and count, requested concurrency, context window and results root. Any field can be overridden with the matching CLI flag (`--n`, `--llm-base-url`, `--accelerator-count`, …). Unknown fields are rejected.

The runner only takes endpoint URLs and a serving-engine name. It never calls Kubernetes or relies on cluster DNS; use port forwards or the host's addresses. It passes the endpoints and agent settings to the harness patch through environment variables (`LLM_BASE_URL`, which is the recording proxy, `LLM_MODEL_ID`, `LLM_CONTEXT_WINDOW`, `LEAN_SERVER_URL`, `LEAN_TOOL_TIMEOUT_S`, `ARIA_PRESERVE_THINKING`, `ARIA_COMPACTION_*`, `ARIA_VERIFIER_CALL_LOG`, the Run's `verifier-calls.jsonl`, and `ARIA_TASK_SLOT`, the runtime's concurrency slot). These are passed to each Harness runtime's own environment, not set process-wide. Set `ARIA_PYTHON_BIN` only if the MCP Lean tool must use a different interpreter (default: the runner's).

Only `lean4` is implemented. `isabelle` and `coq` are accepted as Language values but fail immediately with a "not implemented" error.

### Requested concurrency

`concurrency` (default `1`) is the requested concurrency: the most Tasks the runner runs at once. It is part of the results path (`concurrency-<c>/`). The runner starts `min(concurrency, n)` slots. Each slot has its own Harness runtime (its own subprocess and MCP Lean tool, session store `dsh-home/slot-<k>/`) and its own recording-proxy route, and takes the next Problem, in problem-ID order, as soon as its previous Task ends. The agents share the serving engine and the Verifier.

Each Task keeps its own Task budget and status under concurrency. Its clock starts when its own session starts, its tokens are counted only from its slot's requests, and stopping it at a cap closes only its slot's runtime, so the other Tasks carry on. `tasks.jsonl` records each Task's `slot` and is sorted by task index when the Run ends, since Tasks end out of order. Seeds stay `seed_base + task index` whatever the slot.

The metrics report two achieved values next to the requested one (see [metrics.md](metrics.md#concurrency)): **peak task concurrency**, the most Tasks running at once (the operating point), and **average task concurrency**, the sum of Task latencies ÷ Run wall time, at least 1 (used for cost and energy).

### Task budget and Task status

`wall_clock_cap_s` (default `3600`) is the per-Task wall-clock cap. The clock starts when the Task's agent session starts, not while the Task waits for a concurrency slot or for the Harness runtime to start. It includes model time, tool wait (Verifier calls) and compaction, and excludes grading. When the cap is hit, the runner stops the session at once: the SDK has no per-session cancel, so it closes the Task's slot's Harness runtime (its subprocess and MCP tool) and starts a fresh one for that slot's next Task. The agent gets no extra "submit now" turn, so the Task is not Solved. The cap is saved in `metadata.json` under `config` and `agent_settings.task_budget`.

`token_cap` (default `null`, no cap) is the per-Task cap on generated tokens: the engine-reported `completion_tokens` (reasoning included) summed over all the Task's successful model requests, compaction requests included. Prompt tokens are not counted, since compaction re-sends history. The [recording proxy](#recording-proxy) counts them. Engines report usage at the end of a request, so the cap is checked as each request ends: the proxy signals the runner before passing that end to the Harness, and the runner stops the session at once, as at the wall-clock cap, with no grace turn. A Task can therefore end above the cap by at most the request that reached it (≤ `max_output_tokens_per_request`). A Task whose tokens reach the cap is `token_cap_exhausted` even if the agent finished in that same request. The cap is saved in `metadata.json` under `config` and `agent_settings.task_budget`.

Every Task ends with exactly one `status`:

| Status | Meaning |
|---|---|
| `completed` | The agent finished on its own. Only these Tasks have a final submission for the Grader. |
| `wall_clock_exhausted` | The wall-clock cap stopped the Task. |
| `token_cap_exhausted` | The Task's generated tokens reached the token cap. |
| `context_exhausted` | The Harness ended the session because the history no longer fit the context window (runtime error `CONTEXT_WINDOW_EXCEEDED`). A model/harness limitation, so a resume never re-runs it. See [compaction.md](compaction.md). |
| `error` | An infrastructure failure, not a model failure: an exception from the Harness (crash, runtime that will not start, transport error) or a session the Harness ended with finish reason `error` (e.g. the serving engine kept returning 5xx, or the Verifier was unreachable). `error_type` and `error` hold the exception type and message (`HarnessFinishError` and the Harness diagnostic for a finish reason `error`). After an error the runtime is restarted for the next Task. |

A model request still in flight when its Task was stopped is counted, if it completes at all, toward the stopped Task's usage, never toward the next Task's. Its `detailed-results` row is flagged `finished_after_task_end`. The record's `usage` is a snapshot taken when the Task stopped, so it leaves such a request out, and nothing is counted twice. See [token accounting](metrics.md#token-accounting) for how cancelled requests count toward the token cap.

Each record also has `limitation` (`null` when none). `max_tokens_finish` means the Harness ended a `completed` session because the last model request hit `max_output_tokens_per_request`. The pinned SDK then returns the truncated text and does not continue. `context_window_clamped` is the same ending, but the Harness had lowered that request's output limit because the history nearly filled the window. `context_window_exceeded` goes with status `context_exhausted`. See [compaction.md](compaction.md) for the observed SDK behaviour.

### Agent settings

Every agent-side setting is a run-config field with a documented default. All of them are saved in `metadata.json` under `config`. The derived values are saved under `agent_settings`: the per-Task seed rule, the compaction threshold in tokens, the turn limit (none) and the thinking settings.

| Field | Default | Effect |
|---|---|---|
| `verify_lean_timeout_s` | `120` | Compilation seconds across cold header and body on the pinned verifier. HTTP allows another 30 s for queueing and transfer. MCP allows another 30 s beyond HTTP. |
| `verify_lean_infotree` | `false` | Request original information trees for diagnostic runs. Full responses go in the call artifacts. |
| `temperature` | `1.0` | Sampling temperature (Phase 1 default). |
| `top_p` | `null` | Unset by default, which leaves the serving engine's default. Set it per model if the model recommends one. |
| `seed_base` | `42` | The seed for the Task at index `i` is `seed_base + i`. It is recorded in each `tasks.jsonl` record. |
| `context_window` | `1048576` | Passed to the Harness model definition (`contextWindow`). It sets the per-request limit and the compaction threshold. |
| `max_output_tokens_per_request` | `8192` | Output cap per model request; reasoning tokens count toward it. |
| `thinking` | `true` | GLM thinking mode: Harness reasoning effort `high`, sent as `chat_template_kwargs.enable_thinking`. `false` selects `off`. |
| `preserve_thinking` | `true` | Keeps earlier reasoning in multi-turn history: `clear_thinking: false`, with earlier reasoning replayed as `reasoning_content`. |
| `compaction_threshold_ratio` | `0.8` | `dsh-compaction-basic` `thresholdRatio`. |
| `compaction_headroom_tokens` | `65536` | `dsh-compaction-basic` `headroomTokens`. |
| `compaction_retain_ratio` | `0.16` | `dsh-compaction-basic` `retainRatio`. |
| `max_tokens_continuations` | `0` | After a `max-tokens` finish, send a fixed continuation message in the same session up to this many times, inside the Task budget ([compaction.md](compaction.md)). `0` keeps the baseline protocol. |
| `continuous_usage_stats` | `false` | Ask the engine for cumulative usage on every streamed chunk, so cancelled requests' tokens are measured rather than estimated ([token accounting](metrics.md#token-accounting)). |
| `deployment_manifest` | `null` | Deployment manifest (image digests, serving args, model revision) recorded in `metadata.json` `provenance`, e.g. `deploy/eidf/pins.yaml`. |

Compaction is configured on (`auto: true`), but with the pinned SDK it was **not observed to trigger** in the [diagnostic](compaction.md). Near the window the runtime lowers the output limit instead. Configured, it starts at `min(threshold_ratio × context_window, context_window − max_output_tokens_per_request − headroom_tokens)`, which is 838,860 tokens with the defaults. The Harness agent loop has no turn or step limit, and the patch does not add one.

**Sampling.** DeepSeek Harness has no setting for temperature, `top_p` or seed. The runner's [recording proxy](#recording-proxy) (`src/aria_ta4_phase2/serving/recording_proxy.py`), which the Harness calls instead of `llm_base_url`, adds them. The proxy writes the Run's `temperature`, `top_p` (removed when unset) and the current Task's seed into every `/chat/completions` request, compaction requests included, and forwards everything else unchanged. It also copies a replayed assistant message's `reasoning` field to `reasoning_content` (the field GLM chat templates read) when that field is empty. Per Task, it adds up the engine-reported `usage` of successful requests into the record's `usage` field: `output_tokens` is `completion_tokens`, which on vLLM and SGLang includes reasoning tokens.

### Recording proxy

The Harness owns the model requests, so per-request telemetry is captured in transit by a thin OpenAI-compatible proxy on `127.0.0.1` (`src/aria_ta4_phase2/serving/recording_proxy.py`; the row logic is in `request_telemetry.py`). It behaves the same for vLLM and SGLang and on any Platform. Besides adding the sampling settings, it sets `stream_options.include_usage` on every streaming request so the engine reports usage (the Harness's `openai-completions` adapter already asks for it by default), and relays responses unmodified, line by line for streams, so streaming, tool calls and reasoning content reach the Harness exactly as sent.

Each `/chat/completions` request made during a Task produces one row in `detailed-results_putnambench-<language>_<YYYYMMDD_HHMMSS>.jsonl`, appended and flushed when the request ends. A request belongs to the Task that was active on its slot when it started, even if that Task was stopped at the wall-clock cap meanwhile. Other requests (e.g. `/models`) are not recorded.

Phase 1 fields, with Phase 1 definitions:

| Field | Value |
|---|---|
| `example_index` | Task index |
| `request_index` | 0, 1, … within the Task, in order of request start |
| `input_tokens`, `output_tokens` | Engine-reported `prompt_tokens`, `completion_tokens` (reasoning included) |
| `cached_tokens` | Engine-reported `prompt_tokens_details.cached_tokens` (0 if not reported) |
| `prefill_time_s` | First streamed token (first chunk with content, reasoning or a tool call) − request start |
| `decode_time_s` | Stream end − first streamed token |
| `tpot_s` | `decode_time_s / output_tokens` |
| `output_throughput_tok_s` | `output_tokens / decode_time_s` |
| `has_tool_calls`, `num_tool_calls` | Tool calls in the response (streamed fragments of one call count once) |

The timing fields are `null` when no token was streamed (a non-streaming or failed request).

New fields: `problem_id`, `request_kind` (`agent` or `compaction`), `http_status` (502 if the engine was unreachable, with `error`), `streamed`, `request_started_at`, `first_token_at`, `request_ended_at` (UTC, ISO 8601), `request_latency_s`, `reasoning_tokens` (null if not reported), `usage_reported`, `finish_reason`, `client_disconnected` (the Harness dropped the connection, e.g. at the wall-clock cap), and the token-accounting fields `request_outcome`, `usage_status`, `estimated_output_tokens`, `cached_tokens_reported`, `requested_max_tokens` and `finished_after_task_end` ([token accounting](metrics.md#token-accounting)). A cancelled request's tokens are kept apart from completed requests' tokens in the Task's `usage`, as `cancelled_output_tokens_measured` or `cancelled_output_tokens_estimated`. A request is `compaction` when its final user message is the `dsh-compaction-basic` summarisation directive ("You are now acting as a compaction engine…"); compaction requests count toward TTFT but are tagged.

Each concurrency slot calls the proxy on its own route, `http://127.0.0.1:<port>/slot/<k>/v1`, and the proxy holds one active Task per slot. So with several Tasks running at once, every request is still attributed to its own Task, gets that Task's seed and counts toward that Task's token cap only.

## Smoke run (N = 1)

Make sure the benchmark host can reach both services and the serving engine supports correct GLM tool calling. For the Lean pod, use the proven `LEAN_SERVER_MAX_REPL_MEM=64G` (virtual memory) and `LEAN_SERVER_MAX_REPLS=1` with an independent actual RAM limit for the initial test.

```bash
python -m aria_ta4_phase2.runners.run_putnambench \
  --config configs/runs/putnambench_lean4.yaml \
  --n 1 \
  --llm-base-url http://localhost:8000/v1 \
  --verifier-url http://localhost:8001
```

The Problem selection is the first `n` of the 672 Lean 4 Problems sorted by problem ID (non-problem files such as `lakefile.lean` are excluded). Each Task's message is the versioned system prompt (`src/aria_ta4_phase2/tasks/putnambench_prompt.py`) followed by the Problem file exactly as it is, including the docstring and reference-answer comment. Nothing from `informal/putnam.json` is added. The SDK has no documented per-run system-prompt parameter, so the system prompt is placed at the start of the Task message.

Results go to `results/<model>/putnambench-<language>/<accelerator>-x-<count>/<engine>/concurrency-<c>/<timestamp>/`. The runner refuses to overwrite an existing Run directory. Outputs:

- `metadata.json`: fully resolved config, derived agent settings, PutnamBench commit, prompt version and hash, harness patch hash, Problem IDs, and `provenance`: code commit, Lean toolchain and Mathlib revision, Harness SDK and MCP versions, the engine-reported version and served model (`GET /version`, `/v1/models`), and the deployment manifest. Unavailable values are recorded with the reason (see [deploy/eidf/README.md](../deploy/eidf/README.md#pinned-artifacts-and-run-provenance))
- `tasks.jsonl`: one record per Task, in task-index order (problem ID, seed, concurrency `slot`, status `completed`/`wall_clock_exhausted`/`token_cap_exhausted`/`error`, `started_at` and `ended_at` (UTC, ISO 8601), wall time, `error_type` and `error` for `error`, final response and finish reason when the session returned, engine-reported token usage; `solved` is null until the [Grader](grader.md) adds `solved`, `eval_passed`, `eval_score` and `eval_details`)
- `detailed-results_putnambench-<language>_<YYYYMMDD_HHMMSS>.jsonl`: one row per model request (see [Recording proxy](#recording-proxy)); its name is also in `metadata.json` as `detailed_results_file`
- `verifier-calls.jsonl`: one line per `verify_lean` call that reached the Verifier (start time, latency, tool status), written by the Lean MCP tool; its name is in `metadata.json` as `verifier_call_log`
- `run_summary.json`: Task count, requested concurrency, count per status and Run wall time
- `engine-metrics/` (only if `engine_metrics_url` is set): raw Prometheus snapshots of the serving engine, `<session>-<seq>-<label>.prom`, indexed in `snapshots.jsonl` (see [Serving-engine telemetry](metrics.md#serving-engine-telemetry))
- after grading: the Phase 1 `metadata_`, `metrics_` and `output-data_` files (see [docs/metrics.md](metrics.md))
- `workspace/`, `dsh-home/slot-<k>/sessions/`: the harness workdir (shared by the slots) and each slot's durable agent session traces

## Resuming a Run

If the runner was interrupted, or some Tasks ended with status `error`, resume the Run:

```bash
python -m aria_ta4_phase2.runners.resume_putnambench <run_dir> \
  [--llm-base-url http://localhost:8000/v1] [--verifier-url http://localhost:8001] \
  [--engine-metrics-url http://localhost:8000/metrics]
```

A resume re-runs, from scratch, only the Tasks whose status is `error` and the Tasks that never ended (no record in `tasks.jsonl`). `completed`, `wall_clock_exhausted` and `token_cap_exhausted` Tasks are never re-run, so a model failure is never retried and every Task is still pass@1. A re-run Task keeps its task index, seed and prompt, and runs under the Run's own config: only the endpoints (model, Verifier and, if used, engine metrics) may be given again, in case the services moved. The resume refuses to start if the Problem selection, the prompt, the harness patch or the PutnamBench commit differ from what `metadata.json` recorded. It does nothing if the Run finished and no Task errored.

What changes in the Run directory:

- Whatever the discarded attempts left behind (their `tasks.jsonl` records, `detailed-results` rows and Verifier calls, and any line cut off by a kill) moves to `superseded/resume-<k>/`, together with `run_summary.json`, `grading.json` and the Phase 1 `metadata_`, `metrics_` and `output-data_` files, which no longer describe the Run. The live files keep only the data of the Tasks that stand, so every metric uses the last attempt of each Task.
- A retried Task's new record has `retries` (how many times it was re-run) and `previous_errors` (`error_type`, `error`, timestamps and slot of each attempt it replaces).
- `metadata.json` gets one `resumes` entry per resume (the retried Tasks with their previous error, the never-started Problem IDs, the endpoints, the wall time and status counts of the re-run Tasks), plus `retry_count` (re-runs of errored Tasks over all resumes) and `retried_problem_ids`. Its grading is cleared (`graded: false`).
- `run_summary.json` is rewritten over all Tasks, with one `sessions` entry per runner session (the original run and each resume). The Run's wall time is the sum of the sessions' wall times; the time between sessions is excluded. The wall time of a session that was interrupted is estimated from the last timestamp it left (a Task end, a model-request end or a Verifier-call end) and marked `wall_time_estimated`.
- Session stores of the resumed slots are under `dsh-home/resume-<k>/slot-<s>/`.
- With `engine_metrics_url` set, the resume takes its own engine snapshots (session `resume-<k>`); earlier snapshots are kept.

Then grade the Run again. The Grader re-grades every Task and rewrites the Phase 1 files, which report the retries (see [metrics.md](metrics.md#putnam-specific-additions)). Task success is still out of N. If Tasks error again, fix the cause and resume again.

## Plugin profile

`configs/deepseek_harness/glm_openai.patch.yml` is an overlay on the official `sdk-minimal` profile. It:

- Disables the default DeepSeek adapter, DeepSeek session-log upload, default persistent shell, and filesystem tool.
- Adds a custom `openai-completions` provider pointing at the model service (through the runner's recording proxy), declares GLM as a reasoning model, and sets the GLM chat-template thinking kwargs.
- Replaces the `sdk-minimal` compaction row with an explicit `dsh-compaction-basic` configuration taken from the run config.
- Registers an MCP **stdio** client that launches `python -m aria_ta4_phase2.tools.lean_mcp_server`. No additional Kubernetes MCP deployment is needed.
- Enables one `verify_lean(code)` tool with the run config's timeout. Its result is feedback only, with conservative rejection flags for `sorry` and obviously prohibited constructs.

**Security:** DeepSeek Harness explicitly describes itself as developer-preview software. Run it in a restricted CPU pod without unrelated credentials, with a dedicated writable workdir and appropriate network restrictions. Disabling user-facing shell tools is not equivalent to full OS isolation. Check plugin config against the installed SDK version because Cordis row replacements are not recursive merges. The MCP adapter's executable Python interpreter must have this ARIA package installed.

## Important benchmark limitations

The runner itself does not check the theorem statement: an agent can change it in its `verify_lean` calls, and even `no_reported_errors` from Kimina does **not** establish an official solve. Only the separate [Grader](grader.md) decides Solved, against the original statement on its own Verifier instance.

The Grader pass writes the Run-level Phase 1 metrics files (TTFT, TPOT, tokens/s, latency, tokens and tool calls per Task, task success, Verifier-call latency; see [docs/metrics.md](metrics.md)). They also carry cost (tasks/$, buy and rent) and energy estimates; GPU utilization is **not** currently produced.

## Source references

- [DeepSeek Harness Python SDK](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/guide/python-sdk.md)
- [DeepSeek Harness MCP client](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/mcp/mcp-client/README.md)
- [DeepSeek Harness OpenAI-compatible adapters](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/llm/llm-pi-ai/README.md)
- [Safety notice](https://github.com/deepseek-ai/deepseek-harness/blob/master/SAFETY.md)
