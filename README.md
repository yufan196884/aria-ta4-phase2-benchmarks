# ARIA TA4 Phase 2 — PutnamBench and Math


## Planned scope

- **Model:** GLM-5.3-Flash
- **Tasks:** IMO AnswerBench v2 (100 problems) and PutnamBench (100 problems; Lean environment where applicable)
- **Serving engines:** vLLM and SGLang
- **Accelerators to evaluate:** NVIDIA A100, H100, H200, B100, B200, B300, RTX 6000; AMD MI355X
- **Initial token-budget assumptions:** 50,000 tokens per IMO problem. PutnamBench has no fixed per-problem token budget (see below).
- **First milestone:** PutnamBench (Lean 4) with DeepSeek Harness on GLM-5.3-Flash, served by vLLM on 8×H100 (EIDF Kubernetes). It is done when a graded run with `N = 100` at concurrency 1 has produced Phase-1-compatible result files, after a successful `N = 1` smoke run. SGLang, Isabelle, Coq and shell-platform recipes are designed for but not built in this milestone. The code is kept independent of serving engine and platform, so it can be extended to SGLang and to non-Kubernetes hosts such as vast.ai shell instances.

These are experiment-planning assumptions, not measured token counts or guaranteed compatibility of every model/engine/hardware combination.

## PutnamBench run protocol

- **Language:** one of `lean4`, `isabelle`, `coq` per run. Only `lean4` is implemented in the first milestone; the other two are reserved until their verifiers exist.
- **Problem selection:** problems in the chosen language sorted by problem ID (`putnam_1962_a1`, `putnam_1962_a2`, …); a run takes the first `N`. Because the languages cover different problems (Lean 672, Isabelle 640, Coq 412), the first `N` differ across languages. `N` is a run parameter (expected `N = 100`, not yet confirmed).
- **Attempts:** pass@1, one agent session per problem, no retries.
- **Task budget:** the benchmark runner enforces a per-task wall-clock cap (`wall_clock_cap_s`, default 1 hour) and a per-task token cap, both run parameters. The clock starts when the task's agent session starts (not while it is queued) and includes model time, tool wait and compaction, but not grading. The token cap (`token_cap`, default off) counts generated tokens (reasoning and visible output) across all of the task's model requests, compaction included, but not prompt tokens, since compaction re-sends history. At either cap the task stops at once, with no extra "submit now" turn, and gets status `wall_clock_exhausted` or `token_cap_exhausted`. Every task ends with one status: `completed`, `wall_clock_exhausted`, `token_cap_exhausted` or `error`. Harness context compaction is on, so the context window limits each request rather than the whole task. The context window is a run parameter (currently 1,048,576 tokens, matching vLLM `--max-model-len`). All three are recorded in the run metadata.
- **No turn limit;** GLM thinking mode on (`thinking`), with earlier reasoning kept in multi-turn history (`preserve_thinking`), and reasoning tokens counted as output tokens. Compaction settings (`compaction_*`) are run parameters too, and all agent settings are recorded in the run metadata (see [docs/deepseek_harness.md](docs/deepseek_harness.md#agent-settings)).
- **Prompt:** the PutnamBench problem file exactly as it is (including its docstring and any reference-answer comment), plus a fixed, versioned system prompt describing the tool and the submission format. No text from `informal/putnam.json` is added. Seeing the answer is a known property of formal benchmarks: the model only has to prove the answer, not find it.
- **Final submission:** one fenced `lean` block containing the complete file, in the agent's last message. The grader checks that every theorem statement matches the original (after normalising whitespace); `*_solution` bodies, proofs and new helper lemmas may differ. Banned constructs (`sorry`, `admit`, new axioms, `native_decide`, …) are a versioned grader config. Answers are not checked against the reference (as in the PutnamBench protocol), but each solved answer-style task logs its submitted `*_solution` next to the reference for manual review.
- **Lean tool timeout:** each `verify_lean` call has a shared header/body compilation budget (`verify_lean_timeout_s`, default 120 s in the patched verifier image). A timeout is returned to the agent as a tool error, and the Task continues.
- **Requested concurrency:** a run parameter (default 1): that many Tasks run in parallel against the serving engine and Verifier, each with its own Harness runtime, wall-clock cap, token cap and status. Both peak task concurrency (the operating point) and average task concurrency (sum of Task latencies ÷ Run wall time, at least 1; used in cost and energy) are reported.
- **Grading** is a separate pass after the run, on its own Verifier instance, and is excluded from task latency (unlike Phase 1, whose latency included the LLM judge).
- **Infrastructure errors** (serving engine, harness or Verifier failures) mark a task `error`. The run can be resumed (`python -m aria_ta4_phase2.runners.resume_putnambench <run_dir>`) to re-run, from scratch, only those tasks and any that never started; `completed`, cap-exhausted and `context_exhausted` tasks are never re-run. Known non-clean endings (a final reply truncated at its output limit, a full context window) are recorded as a task `limitation` (see [docs/compaction.md](docs/compaction.md)). The retry count and retried problem IDs are recorded in the metadata and metrics. Task success is always out of `N`. See [docs/deepseek_harness.md](docs/deepseek_harness.md#resuming-a-run).
- **Sampling:** Phase 1 defaults (temperature 1.0, seed = 42 + task index, `top_p` unset), all configurable per model (`temperature`, `top_p`, `seed_base`). The Harness cannot set these itself, so the runner's local recording proxy adds them to every model request.
- **Task success:** decided only by the Grader outside the agent, from the agent's final submission alone. The Grader checks that the submission keeps the original, unmodified PutnamBench statement (and the commands it depends on), compiles it in the pinned Lean/Mathlib environment, and rejects `sorry`, `admit`, new axioms (checked with `#print axioms`), banned constructs, or any change to the statement. A missing or unparsable final submission is not solved. The agent's `verify_lean` results are feedback only. See [docs/grader.md](docs/grader.md).
- **Configuration:** one YAML run config per run; any field can be overridden on the CLI. The fully resolved config is saved with the results.
- **Portability:** the benchmark runner only takes endpoint URLs and a serving-engine name. Platform-specific deployment recipes are kept separately under `deploy/<platform>/`: EIDF Kubernetes in [deploy/eidf/](deploy/eidf/README.md); shell hosts such as vast.ai later.
- **Metrics:** the same agentic metrics as Phase 1 (TEASBench): task latency, TTFT, TPOT, tokens/s per user, achieved task concurrency, tokens/task, tool calls/task, task success, tasks/$ (buy and rent), tasks/kJ and decode token/joule. Per-request timing and tokens come from a recording proxy between the harness and the serving engine; serving-engine telemetry is extra data: if `engine_metrics_url` is set, raw Prometheus snapshots of the engine are saved with the Run and a few headline counters (via a per-engine adapter, `vllm` so far) go into a supplementary section, along with the engine-reported max model length (see [docs/metrics.md](docs/metrics.md#serving-engine-telemetry)). TTFT is the mean over all model requests, and compaction requests count but are tagged. Cancelled requests stay in the logs, with measured or estimated tokens kept apart from exact ones, and unknown prefix-cache counts are never read as zero (see [docs/metrics.md](docs/metrics.md#token-accounting)). Each Run's metadata records the resolved versions of the code, dataset, harness, engine and deployment images (see [deploy/eidf/README.md](deploy/eidf/README.md#pinned-artifacts-and-run-provenance)). Output files keep Phase 1's file and field names, with new fields only added, never replacing existing ones; the energy estimates are new fields. Cost uses the TEASBench hardware catalog and formulas (ported, not a dependency); rent price is a run parameter. Values TEASBench lacks (e.g. idle draw, RTX 6000) are placeholders. Results go under `results/<model>/putnambench-<language>/<accelerator>-x-<count>/<engine>/concurrency-<c>/<timestamp>/`.

## Repository layout

```text
configs/                Benchmark-plan configuration (no deployment-specific secrets)
deploy/eidf/            EIDF Kubernetes recipes (vLLM, Verifiers, runner/Grader Jobs) and runbook
docs/                   Design notes and future integration guidance
scripts/                Launch and analysis scripts (to be implemented)
src/aria_ta4_phase2/    Python modules for runners, serving, and tasks (to be implemented)
tests/                  Tests (to be implemented)
results/                Small tracked metadata only; generated benchmark data excluded
third_party/PutnamBench/ Official PutnamBench repository (pinned Git submodule)
```

## PutnamBench third-party dependency

PutnamBench is included as a **Git submodule** at `third_party/PutnamBench`, pinned to upstream commit `a635813f5edf297d928f9bd5ef8324a26bdde09c`. Clone with `git clone --recurse-submodules <repo-url>`, or, in an existing clone, run:

```bash
git submodule update --init --recursive
```

Lean theorem sources are in `third_party/PutnamBench/lean4/src/`; the informal problem metadata is in `third_party/PutnamBench/informal/putnam.json`. This submodule only provides the upstream dataset; the runner selects Problems from it and the Grader checks submissions against it. See [docs/putnambench_dependency.md](docs/putnambench_dependency.md) for version pinning, EIDF setup, and safe updates.

## First steps

1. Check `configs/benchmark_plan.yaml` and fill in any model-specific or environment-specific details before running experiments.
2. Add engine-specific launchers to `src/aria_ta4_phase2/serving/` and workload code to `src/aria_ta4_phase2/tasks/`.
3. Keep benchmark execution outputs, model weights, datasets, credentials, and large logs outside Git; commit only reproducible scripts, safe configurations, and curated small summaries.
4. Add tests and concise run instructions as the experiments mature.

## Integration into the eventual main repository

This repository is **not** a fork: the main repository does not yet exist. See `docs/integration.md` for options to bring this work into that repository later. Avoid depending on repository-specific absolute paths so the code can move without major changes.

## Status

Lean verification HTTP adapter and a PutnamBench runner: one YAML run config (`configs/runs/putnambench_lean4.yaml`, CLI-overridable) drives a Lean 4 Run through DeepSeek Harness over the first N Problems, running up to the requested concurrency of Tasks at once. A local recording proxy writes one Phase-1-format `detailed-results` row per model request (Task, request kind, timestamps, engine-reported tokens). An interrupted or partly failed Run can be resumed, re-running only its `error` and never-started Tasks. A separate Grader pass (`python -m aria_ta4_phase2.runners.grade_putnambench <run_dir> --verifier-url …`) decides Solved for each Task on its own Verifier instance; see [docs/grader.md](docs/grader.md). The Grader pass then writes the four Phase 1 files (`metadata_`, `metrics_`, `detailed-results_`, `output-data_`) with the aggregated agentic metrics; see [docs/metrics.md](docs/metrics.md), including tasks/$ (buy and rent) and the nameplate-based energy estimates. Deployment recipes for EIDF Kubernetes (vLLM on 8×H100, the agent and Grader Verifiers, and CPU runner and Grader Jobs writing to a results PVC) are in [deploy/eidf/](deploy/eidf/README.md), with a runbook from deploying the services to collecting a graded smoke Run.

## Lean 4 proof verification (PutnamBench)

The PutnamBench runner uses a separate CPU-based Kimina Lean verification service, pinned to PutnamBench's Lean/Mathlib 4.33.1 environment. See [docs/lean_server.md](docs/lean_server.md) for Docker setup, verification requests, Kubernetes guidance and integrity checks. Profiling of repeated elaboration and the optional, off-by-default incremental `verify_file` backend are in [docs/incremental_lean.md](docs/incremental_lean.md). The adapter is in `src/aria_ta4_phase2/serving/lean_client.py`, and the transport smoke test is `scripts/smoke_lean.py`.

## Running PutnamBench with DeepSeek Harness

The CPU-side runner uses DeepSeek Harness with a custom model provider for vLLM/SGLang and a single MCP Lean tool forwarded to Kimina: see [docs/deepseek_harness.md](docs/deepseek_harness.md). Install `pip install -e '.[harness]'`, run `python -m unittest discover -s tests -v`, and follow the smoke-run walkthrough. Grade the finished Run with the [Grader](docs/grader.md), which also writes the [Phase 1 metrics files](docs/metrics.md), with cost and energy (see [docs/metrics.md](docs/metrics.md#cost-and-energy)).

## Diagnostics and ablations

The diagnostic run config (`configs/runs/putnambench_lean4_diagnostic.yaml`) and the A–E harness ablation plan (`configs/ablations/putnambench_diagnostic.yaml`, `scripts/plan_ablations.py`, `scripts/summarize_ablations.py`) are described in [docs/ablations.md](docs/ablations.md). No diagnostic or ablation Run has been performed yet; the frozen benchmark settings will be recorded there once they have.
