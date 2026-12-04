# Scripts

Small helper scripts (e.g. `smoke_lean.py`). Platform deployment recipes, such as the EIDF Kubernetes manifests and runbook, live under [`deploy/`](../deploy/eidf/README.md).

- `probe_usage_schema.py`: live check of the serving engine's usage report (cached and reasoning token details, continuous usage stats, `/version`); unavailable fields are reported as such, never as zero. See [docs/metrics.md](../docs/metrics.md#token-accounting).
- `diagnose_compaction.py`: runs the pinned DeepSeek Harness SDK against a scripted fake engine to observe compaction and max-token finishes. See [docs/compaction.md](../docs/compaction.md).
