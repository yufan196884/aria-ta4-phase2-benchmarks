# ARIA TA4 Phase 2 — Personal Benchmarking Work

Personal development repository for the next phase of ARIA TA4 / TEASBench benchmarking. It is deliberately independent of the future project-wide repository and is designed to be integrated later.

## Planned scope

- **Model:** GLM-5.3-Flash
- **Tasks:** IMO AnswerBench v2 (100 problems) and PutnamBench (100 problems; Lean environment where applicable)
- **Serving engines:** vLLM and SGLang
- **Accelerators to evaluate:** NVIDIA A100, H100, H200, B100, B200, B300, RTX 6000; AMD MI355X
- **Initial token-budget assumptions:** 50,000 tokens per IMO problem; 100,000 tokens per Putnam problem

These are experiment-planning assumptions, not measured token counts or guaranteed compatibility of every model/engine/hardware combination.

## Repository layout

```text
configs/                Benchmark-plan configuration (no deployment-specific secrets)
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

Lean theorem sources are in `third_party/PutnamBench/lean4/src/`; the informal problem metadata is in `third_party/PutnamBench/informal/putnam.json`. This submodule only provides the upstream dataset; the official dataset loader, trusted grading, and full benchmark execution are still TODO. See [docs/putnambench_dependency.md](docs/putnambench_dependency.md) for version pinning, EIDF setup, and safe updates.

## First steps

1. Check `configs/benchmark_plan.yaml` and fill in any model-specific or environment-specific details before running experiments.
2. Add engine-specific launchers to `src/aria_ta4_phase2/serving/` and workload code to `src/aria_ta4_phase2/tasks/`.
3. Keep benchmark execution outputs, model weights, datasets, credentials, and large logs outside Git; commit only reproducible scripts, safe configurations, and curated small summaries.
4. Add tests and concise run instructions as the experiments mature.

## Integration into the eventual main repository

This repository is **not** a fork: the main repository does not yet exist. See `docs/integration.md` for options to bring this work into that repository later. Avoid depending on repository-specific absolute paths so the code can move without major changes.

## Status

Scaffold plus Lean verification HTTP adapter and optional DeepSeek Harness integration pilot. GPU serving deployment, official PutnamBench grading, and benchmark throughput instrumentation are not yet implemented.

## Lean 4 proof verification (PutnamBench)

The PutnamBench runner uses a separate CPU-based Kimina Lean verification service, pinned to PutnamBench's Lean/Mathlib 4.33.1 environment. See [docs/lean_server.md](docs/lean_server.md) for Docker setup, verification requests, Kubernetes guidance and integrity checks. The adapter is in `src/aria_ta4_phase2/serving/lean_client.py`, and the transport smoke test is `scripts/smoke_lean.py`.

## Optional DeepSeek Harness agent pilot

A separate, CPU-side DeepSeek Harness backend is available as a **pilot** (not yet a full PutnamBench evaluation): [docs/deepseek_harness.md](docs/deepseek_harness.md). It connects a custom model provider to vLLM/SGLang and forwards a single MCP Lean tool to Kimina. Install `pip install -e '.[harness]'`, run `python -m unittest discover -s tests -v`, and follow the pilot walkthrough. Formal proof grading and GPU throughput metrics are **not yet implemented**.
