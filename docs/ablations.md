# PutnamBench diagnostics and harness ablations (#46)

**Status: tooling ready, no Run performed yet.** Every number below that comes from a Run is still to be measured. The resource figures are upper bounds derived from the caps, not measurements. Running these needs GLM-5.3-Flash on the EIDF 8×H100 vLLM deployment, and that was not available when this was written.

The question: can GLM-5.3-Flash with the improved DeepSeek Harness solve nontrivial PutnamBench Problems under a generous diagnostic budget? And what does each harness change contribute, before a final benchmark protocol is frozen?
[nearai/putnambench-deepseek](https://github.com/nearai/putnambench-deepseek) motivates the study. It is not a comparable baseline: different model, harness, budget and grading.

## Files

| File | Purpose |
|---|---|
| `configs/runs/putnambench_lean4_diagnostic.yaml` | Diagnostic run config: the settings below |
| `configs/ablations/putnambench_diagnostic.yaml` | Variants A–E, their factor levels, frozen Problem sets, grading policy |
| `scripts/plan_ablations.py` | Writes one run config per variant and `plan.json` (commands, config hashes, resolved Problem IDs); refuses confounded plans |
| `scripts/summarize_ablations.py` | Compares graded Runs; every value carries its source, and missing telemetry is reported as unavailable |

## Diagnostic settings (not final benchmark defaults)

`n=1`, `concurrency=1`, `wall_clock_cap_s=14400`, `token_cap=2000000`, `verify_lean_timeout_s=120`, `max_output_tokens_per_request=262144`, `context_window=1048576`, `compaction_threshold_ratio=0.8`, `compaction_headroom_tokens=65536`, `compaction_retain_ratio=0.16`, `thinking=true`, `preserve_thinking=true`. Sampling uses the Phase 1 defaults (temperature 1.0, seed 42 + task index).

With these values compaction triggers at min(0.8 × 1,048,576, 1,048,576 − 262,144 − 65,536) = **720,896** prompt tokens. The headroom term binds, not the ratio. The output limit was not reduced: #43 (max-token recovery) has landed, and `max_tokens_continuations` stays at its default of 0, so the Harness behaves as in the original runs.

Before the first Run, validate the limits and record the effective values. `scripts/probe_usage_schema.py` and the engine telemetry record vLLM's reported `max_model_len`. A 262,144-token request must be accepted by the deployed engine (`--max-model-len 1048576`). If vLLM caps it, record the cap, set it in the config, and note that the diagnostic deviates from the plan. The Run metadata already stores the resolved config, agent settings and provenance.

## Variants

| | Name | Code | Verifier | Mode | Factors vs compared variant |
|---|---|---|---|---|---|
| A | original | `e20dd7e`, the last commit before the verifier fixes (#49) | unpatched `aria-kimina-lean:4.33.1` | full source | (reference) |
| B | verifier fixes | HEAD | `…-verifier-v1` | `full-source-v1` | vs A: verifier (#32–#36 client and image fixes) |
| C | persistent files | HEAD | `…-verifier-v1` | `file-edit-v1` | vs B: workspace |
| D | Mathlib discovery | HEAD | `…-verifier-v1` | `file-edit-v2` | vs C: discovery **and** submission policy |
| E | incremental Lean (optional) | HEAD | `…-verifier-v1` + `incremental_lean_server` | `file-edit-v2` + `lean_incremental_url` | vs D: incremental |

Submission and termination policy is a separate, recorded factor. `file-edit-v2` bundles the Mathlib tools with trusted pre-cap submission (`trusted-pre-cap-v1`). C → D therefore changes two factors and is **not** a clean discovery-only comparison. The manifest declares both, and the planner refuses a plan that hides either one. A discovery-only variant would need the Mathlib tools without trusted submission, which the code does not offer. B → C also changes the final-submission format (a fenced final reply vs a `SUBMIT` snapshot of `solution.lean`). That change is inherent to the workspace factor.

E is optional. Run it only if the incremental service is deployed (see [incremental_lean.md](incremental_lean.md)). Otherwise report it as unavailable: the summarizer says so explicitly.

Variant A uses its own checkout. Its run config schema predates later fields, so the planner drops them. A's results are comparable to B's only if A also runs on the same model, hardware, seeds and budget. A run from before this study (for example from an earlier deployment) is a **historic, non-comparable** Run. Report it separately and do not put it in an A column.

## Problem sets

The runner always takes the first N Problems by ID, so a frozen set is N plus the IDs it must resolve to at PutnamBench `a635813`. The planner checks that they still match.

- **diagnostic**: N = 1, `putnam_1962_a1` (geometry: a convex quadrilateral among five points; nontrivial in Mathlib).
- **ablation**: N = 10, `putnam_1962_a1` … `putnam_1962_b5`.

## Procedure

1. Deploy as in [deploy/eidf/README.md](../deploy/eidf/README.md), with a fresh verifier Job per comparable Run. Pin the images (`deployment_manifest`). For D and E, also deploy the clean submission verifier and mount the read-only Mathlib checkout ([trusted_file_edit.md](trusted_file_edit.md)). For E, deploy the incremental service.
2. Plan:
   ```bash
   python scripts/plan_ablations.py configs/ablations/putnambench_diagnostic.yaml --stage diagnostic \
       --out ablation-plan/diagnostic --set llm_base_url=http://… --set verifier_url=http://… \
       --set mathlib_revision=<40-char sha> --set submission_verifier_url=http://… \
       [--set lean_incremental_url=http://…] [--set deployment_manifest=deploy/eidf/pins.yaml]
   ```
3. **Single-Task diagnostic first:** run B with the diagnostic stage. Grade it independently with the Grader. Keep the whole Run directory: verifier artifacts, attempts and Phase 1 files. A failure, a cap exhaustion or a `limitation` is a result too. Record the status and termination reason.
4. Run the other variants on the same deployment, in the same order for every stage. For A, use the `checkout` command from `plan.json`.
5. Grade every Run with the Grader at `grader_ref`, using its mode's versioned policy. Grade A with its own checkout as well. If the two verdicts differ, report A as not comparable.
6. Summarize:
   ```bash
   python scripts/summarize_ablations.py --plan ablation-plan/diagnostic/plan.json \
       A=<run> B=<run> C=<run> D=<run> [E=<run>] --out ablation-plan/diagnostic/summary
   ```
   The summarizer flags a Run whose config drifted from the plan, a code commit other than the planned ref, and shared settings that differ from the compared variant.
7. Only then repeat with `--stage ablation`.

## Recorded metrics and where they come from

| Metric | Source | Unavailable when |
|---|---|---|
| Success, Solved | `metrics_.quality.acc`, `.putnambench.solved` | the Run is not graded |
| Status, termination reason, limitation | `tasks.jsonl` | n/a |
| Output tokens (exact, cancelled measured/estimated) | `metrics_.putnambench.token_accounting` | n/a |
| Reasoning tokens | `detailed-results` `reasoning_tokens` | the engine omits `completion_tokens_details.reasoning_tokens` |
| Cache hit ratio | `token_accounting.cached_tokens.hit_rate_over_reported_requests` | no request reported cached tokens |
| TTFT, decode tokens/s per user | `metrics_.performance` | n/a |
| Compaction requests | `metrics_.putnambench.requests_by_kind.compaction` | n/a |
| Lean calls, compile timeouts, Lean time, verifier wait, verify latency | `verifier-calls.jsonl` | pre-#34 Runs (A) have no call log; the unpatched image reports no queue time |
| Discovery and submission calls | `attempts/*/{discovery,submission}-calls.jsonl` | modes without those tools |
| Task latency, tool wait, Run wall time | `metrics_.performance`, `.putnambench.avg_tool_wait_s` | n/a |
| GPU-hours (reserved) | `e2e_s × accelerator_count / 3600` | n/a |
| CPU/GPU utilization | **not collected by the runner** | always, unless taken from the Platform's monitoring (DCGM, node exporter) for the Run's interval |
| Engine counters (prefix cache, queue) | `metrics_.engine_telemetry` | `engine_metrics_url` not set |

## Resource requirements (upper bounds from the caps)

| Stage | Per variant | All 5 variants |
|---|---|---|
| diagnostic (N=1) | ≤ 4 h wall, ≤ 32 H100-hours, ≤ 2 M generated tokens | ≤ 20 h, ≤ 160 H100-hours |
| ablation (N=10, concurrency 1) | ≤ 40 h wall, ≤ 320 H100-hours, ≤ 20 M generated tokens | ≤ 200 h, ≤ 1,600 H100-hours |

The Verifier side needs one REPL per concurrent Task: about 7 GB resident, mostly the memory-mapped Mathlib `.olean` files, plus 8 CPUs as in the EIDF recipe. Variant E adds one incremental session per concurrent Task (see the measured overhead in [incremental_lean.md](incremental_lean.md)). Raising concurrency would shorten wall time at the same GPU reservation, but it changes the operating point. Keep it identical within a stage.

## Recommended frozen harness settings

**To be decided after the diagnostic and ablation stages.** Write the recommendation here, citing the summary file it rests on. Until then, the defaults in `configs/runs/putnambench_lean4.yaml` stay unchanged. They require these decisions:

- whether the diagnostic budget (4 h, 2 M tokens) or a smaller one is the benchmark budget, from where Solved Tasks finished;
- the agent mode (B, C or D), from success and cost per Solved Task;
- whether `max_output_tokens_per_request` can come down from 262,144, from the observed `length_finishes` and `limitation` counts;
- whether E is enabled, by the decision criteria in [incremental_lean.md](incremental_lean.md#decision).
