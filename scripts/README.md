# Scripts

Small helper scripts (e.g. `smoke_lean.py`). Platform deployment recipes, such as the EIDF Kubernetes manifests and runbook, live under [`deploy/`](../deploy/eidf/README.md).

- `probe_usage_schema.py`: live check of the serving engine's usage report (cached and reasoning token details, continuous usage stats, `/version`); unavailable fields are reported as such, never as zero. See [docs/metrics.md](../docs/metrics.md#token-accounting).
- `diagnose_compaction.py`: runs the pinned DeepSeek Harness SDK against a scripted fake engine to observe compaction and max-token finishes. See [docs/compaction.md](../docs/compaction.md).
- `profile_lean_incremental.py`: replays candidate revision histories (fixtures in `lean_profile_histories/` or a Run's `verifier-artifacts`) in the verifier image and compares stateless and incremental Lean checks; `lean/CommandSpans.lean` gives it real Lean command boundaries. See [docs/incremental_lean.md](../docs/incremental_lean.md).
- `plan_ablations.py` / `summarize_ablations.py`: write comparable per-variant run configs for the PutnamBench ablations and summarize graded Runs with metric provenance. See [docs/ablations.md](../docs/ablations.md).
