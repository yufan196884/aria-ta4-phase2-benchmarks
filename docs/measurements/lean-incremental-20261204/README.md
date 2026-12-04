# Lean incremental profiling, 2026-12-04

Reviewed outputs of `scripts/profile_lean_incremental.py` used in [docs/incremental_lean.md](../../incremental_lean.md).
Host: local Docker on WSL2, AMD Ryzen 9 8940HX (32 threads), no container limits; image
`aria-kimina-lean:4.33.1` (REPL `v1.4.0_lean-toolchain-v4.33.1`, Mathlib v4.33.1). Every row
has a UTC timestamp (`at`); `meta` rows give the settings.

| Files | Command (inside the image, repository at /work) |
|---|---|
| `profile.*` | `scripts/profile_lean_incremental.py --history-root scripts/lean_profile_histories --repeats 3 --out profile.jsonl` |
| `timeout-6s.*` | `... --history scripts/lean_profile_histories/expensive_helper --repeats 1 --timeout 6 --out timeout-6s.jsonl` |
| `memory.*` | `... --history .../putnam_1986_a1 --history .../expensive_helper --memory-checks 120 --no-spans --out memory.jsonl` |
