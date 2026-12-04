# Incremental Lean verification: profiling (#44) and optional backend (#45)

**Decision (2026-12-04): keep stateless Kimina as the default Verifier. Ship `incremental-repl-v1` as an optional, off-by-default backend behind `verify_file`. Enable it by default only if EIDF Runs meet the [criteria below](#decision).** Kimina and the DeepSeek Harness stay the baseline. Grading and trusted submission never use the incremental backend.

## What happens today

Kimina keeps the `import Mathlib` header loaded per REPL (`env 0`). It sends every candidate body as one `{"cmd": body, "env": 0}` command, with no reuse between calls. So every `verify_file` re-elaborates every helper lemma in the file, even when the agent only changed the main proof. The REPL pinned in the verifier image (LeanInteract's fork, tag `v1.4.0_lean-toolchain-v4.33.1`) already has an `incrementality` option. It passes the closest earlier input to Lean 4.33's own `Lean.Language.Lean.processCommands`, the snapshot-reuse machinery the Lean language server uses. Lean computes the first changed byte and keeps every command whose syntax, including the lookahead after it, ends before that byte. It re-elaborates the rest. Kimina never sets the option.

## Profiling method (`scripts/profile_lean_incremental.py`)

The script runs inside the verifier image and replays revision histories: ordered full candidate files. A history is either a fixture directory or every attempt of a Run's `verifier-artifacts` in call order (`--run-dir`, for the EIDF traces). For each history and repeat, in separate REPL processes and alternating mode order between repeats, it measures:

- **stateless**: the Kimina-equivalent check, with the same header split, `env: 0`, and a warm header;
- **prefix**: the stateless cost of only the commands unchanged from the previous revision. Real command boundaries come from Lean's own frontend (`scripts/lean/CommandSpans.lean`), not from line splitting. Stateless minus prefix is the changed-suffix cost;
- **incremental**: one Task-scoped REPL with `incrementality: true`, compared message by message (severity, position, text) and `sorry` by `sorry` with stateless.

It records wall time, REPL CPU time (Lean elaborates in parallel threads), resident and peak memory, and restarts. `--memory-checks N` replays a history cyclically to measure checkpoint memory growth.

```bash
docker run --rm -v "$PWD:/work" -w /work -e PYTHONPATH=/work/src --entrypoint python3 \
    aria-kimina-lean:4.33.1-verifier-v1 scripts/profile_lean_incremental.py \
    --history-root scripts/lean_profile_histories --repeats 3 --out profile.jsonl
# real traces: --run-dir results/<model>/.../<timestamp>   timeouts: --timeout 6   memory: --memory-checks 120
```

**Histories** (`scripts/lean_profile_histories/`). No archived EIDF file-mode traces existed when this was measured, so these are agent-style histories written to be representative, not recorded agent behaviour:

| History | What changes |
|---|---|
| `putnam_1988_b1` | helpers added, the main proof fails and is fixed, then an early helper is edited |
| `putnam_1986_a1` | answer filled in, `nlinarith` helpers added, the main proof tried and fixed, the first helper rewritten |
| `expensive_helper` (putnam_2001_a1) | an early ~8 s `simp` unrolling lemma stays unchanged while the main proof is edited; then a comment above it is edited and reverted |
| `scoped_state` | correctness probe: notation, namespace, `set_option`, `sorry`, command boundaries, section variables, imports |

## Results

Measured 2026-12-04 on a local Docker host: WSL2, AMD Ryzen 9 8940HX (32 threads), no container CPU or memory limit, image `aria-kimina-lean:4.33.1` (same REPL and Mathlib as the verifier image; the verifier patch only changes Kimina's Python server). Medians of 3 repeats. Revision 0 includes a cold or warm header in both modes and is excluded from the totals. Raw rows and summaries are in [`measurements/lean-incremental-20261204/`](measurements/lean-incremental-20261204/).

| History | Stateless total (s) | Incremental total (s) | Saving | Unchanged-prefix share of stateless | Agreement |
|---|---|---|---|---|---|
| expensive_helper | 48.6 | 16.4 | 66% (32.2 s) | 68% | 21/21 |
| putnam_1986_a1 | 3.23 | 2.07 | 36% (1.16 s) | 60% | 21/21 |
| putnam_1988_b1 | 1.39 | 1.21 | 13% (0.19 s) | 75% | 21/21 |
| scoped_state | 2.89 | 2.48 | 14% (0.41 s) | 56% | 45/45 |

Per check (wall time, median):

- **Expensive tactic.** Stateless costs 7.7–8.7 s on every revision. Incremental costs **0.17–0.19 s** when only the main proof changes, a 45× reduction for that check, and 0.08–0.11 s of CPU instead of 8.3–8.8 s.
- **Typical files** cost 0.16–0.70 s stateless. Incremental saves 0.05–0.52 s per check, down to a floor of about 0.15 s (REPL round trip plus message and `sorry` collection).
- **Header**: 3.8–4.2 s with a warm page cache. The first cold import on this host took 36–47 s. Both modes pay it once per REPL, and again after any restart.
- **Correctness**: incremental and stateless output agreed on all 36 revisions × 3 repeats. That covers errors and `sorry`s inside reused commands (they are still reported), notation and namespace changes, `set_option maxHeartbeats 1` before later proofs, glued and split command boundaries, a removed section `variable`, and an import change (a new header restarts the session).

What Lean actually reuses (observed):

- Edits **below** a command keep it. Editing only the main theorem kept the expensive lemma (revisions 2–4, 6).
- An edit **anywhere above** a command, even inside a comment or blank lines, re-elaborates it, because positions shift (revision 5: 8.0 s).
- An edit **directly after** a command, such as appending a new helper right after it, also re-elaborates that command. Lean's reuse needs the token after the command unchanged (expensive_helper revision 1, putnam_1986_a1 revision 2). The prefix cost above counts commands ending before the first change, so it slightly overstates what Lean can keep when a helper is inserted.
- **Timeouts** (`--timeout 6`, below the 8 s lemma): every check timed out in both modes. A timeout kills the REPL before any checkpoint of the expensive command exists. The next check then also pays the header reload inside its budget. Incremental mode does not rescue a file whose prefix alone exceeds the budget.

### Memory and checkpoint overhead

A REPL with Mathlib loaded is 6.5–7.9 GiB resident after the header, in both modes. Most of that is the memory-mapped Mathlib `.olean` files, which are file-backed pages shared between REPL processes on the same node. One session therefore costs about one Kimina REPL, not more. Replaying each history cyclically for 120 checks (`--memory-checks 120`):

| History | Mode | Resident after header → after 120 checks | Growth per check | Median check |
|---|---|---|---|---|
| putnam_1986_a1 | stateless | 6.49 → 6.80 GiB | 2.65 MiB | 0.68 s |
| putnam_1986_a1 | incremental | 6.49 → 6.52 GiB | 0.25 MiB | 0.15 s |
| expensive_helper | stateless | 7.94 → 9.11 GiB | 10.1 MiB | 7.44 s |
| expensive_helper | incremental | 7.88 → 7.91 GiB | 0.21 MiB | 0.18 s |

The checkpoint overhead of incremental mode is under 0.3 MiB per check, about 30 MiB over 120 checks, because reused snapshots share the environment they extend. The cyclic replay repeats identical files, so its median times show full reuse, not edit latency. The larger finding concerns the **current stateless path**. The REPL keeps every check's resulting environment, and this REPL fork has no `gc` option: Kimina sends `"gc": true`, and the REPL silently ignores it. So a pooled Kimina REPL grows by roughly 3–10 MiB per check for as long as it lives (`LEAN_SERVER_MAX_REPL_USES=-1`). For long Tasks or many Runs on one verifier pod, bound it with `LEAN_SERVER_MAX_REPL_USES` (a restart reloads the header) or restart the verifier per Run, as [lean_server.md](lean_server.md#verifier-deadlines-readiness-and-replay) already recommends. The incremental service's `--max-checks` (default 200) and `--max-rss-gb` bound its sessions the same way.

## Existing infrastructure compared

| Option | Interface | Reuse | Lean 4.33.1 / Mathlib | State isolation | Deployment and recovery | Verdict |
|---|---|---|---|---|---|---|
| Kimina (current) | HTTP `/verify`, whole file | header only (`env 0`) | pinned, in production | REPLs pooled across Tasks; each body runs from `env 0` | in place; timeout kills and replaces the REPL | baseline, kept |
| Kimina + pinned env IDs (`add_declarations(parent_env_id)`) | REPL `env` chaining | declarations we split off ourselves | same REPL | needs per-Task REPL affinity; Kimina pools REPLs | Kimina server changes, plus our own splitting of commands (scopes, notation, `variable`) | rejected: requires declaration splitting; `incrementality` makes Lean find the boundary instead |
| **REPL `incrementality` (LeanInteract fork)**, this PoC | whole file per check | Lean's own snapshot reuse, unchanged leading commands | the same pinned binary Kimina already runs | one REPL process per Task session; killed on close | small stdlib service in the verifier image; restart = clean full check | **selected for the PoC** |
| LeanInteract (Python library) | `LeanServer`/`AutoLeanServer`, same REPL | same mechanism (`incrementality`, pickling) | maintains this REPL fork; v4.33.1 tag exists | per server instance | adds a Python dependency and its own process management to the image | equivalent mechanism; not adopted, to keep the image unchanged; reconsider if pickled checkpoints are needed |
| Lean language server (`lake serve`) | LSP `didOpen`/`didChange` on a file | same snapshot machinery, also inside tactic blocks | ships with Lean | one file worker per document | needs an LSP client, diagnostic-completion waiting, cancellation; no structured `sorry`/goal output; one Mathlib-loaded worker per open file | not measured; the natural fit for persistent files but a larger build, so revisit only if REPL reuse proves insufficient |
| LeanDojo | traced repo, tactic-level proof states | per-tactic state, not files | needs tracing Mathlib for 4.33.1; support not verified | per Dojo | heavy (tracing, container), built for step-wise search | not suited to the file-based protocol |

Only the first and third rows were run here. The rest is from their documentation and the pinned sources, not from measurements.

## Decision

Measured benefit: a large saving when an unchanged prefix contains an expensive tactic (66% over the history; 8 s to 0.2 s per check). For typical helper-plus-proof files it is real but small in absolute terms: 0.2–1.2 s over a 6-revision history, against model turns that take minutes. Whether it matters for the benchmark depends on how much of a Task's wall time is Lean time, and that needs real traces.

Proceed to enable incremental verification by default only if, on file-mode EIDF Runs (#46 variants C/D, replayed with `--run-dir` and compared as variant E):

1. Lean verify latency is at least 10% of Task wall time (`verifier-calls.jsonl` vs `tasks.jsonl`), and
2. incremental reduces the median `verify_file` latency by at least 30% on the replayed traces, and
3. there are zero disagreements between incremental and stateless output across all replayed revisions, and
4. peak resident memory per session stays within the verifier pod's memory limit at the intended concurrency, with no new timeouts.

Otherwise keep it off. The backend costs nothing when unused.

## Optional backend `incremental-repl-v1` (#45)

- `serving/lean_repl.py`: the stdio REPL driver and `IncrementalLeanSession`. Each check sends the complete file body with `incrementality: true` on `env 0`. The import-header split is Kimina's own, reproduced exactly, and message lines are shifted back to file lines as Kimina does. Environment IDs never leave the session. The session restarts, losing every checkpoint, when the header changes, after a timeout or crash, above `--max-rss-gb`, or after `--max-checks`. A restarted check is a clean full check.
- `serving/incremental_lean_server.py`: a standard-library HTTP service with one session (one REPL process) per Task attempt. Session IDs are random. Checks within a session are serialized. Sessions are bounded by `--max-sessions` (429, the Kimina pool-unavailable error, when full) and closed after `--idle-ttl-s`. Closing a session kills its REPL, so no elaboration state crosses Tasks.
- `serving/lean_client.py` `IncrementalLeanClient`: the same `verify(code, custom_id)` contract and Kimina-shaped response, so `inspect_verification`, artifacts and the agent-visible result are unchanged. It opens its session lazily and closes it when the MCP server exits. An evicted session is replaced once, which is a clean full check. If the service is unavailable, the call falls back to stateless Kimina, and the response's `verifier_stats.fallback` says so. Compile timeouts are results, never retried.
- Run config `lean_incremental_url` (default null) enables it for `verify_file` in `file-edit-v1`/`v2`. The other Lean tools (`verify_lean`, `check_declaration`, `submit_solution`) and the Grader stay stateless. The metadata records `agent_settings.verify_lean.backend`, and each `verifier-calls.jsonl` row gets `verifier_backend`, `verifier_fallback`, `restart_reason`, `cpu_s` and `rss_bytes` (only when the backend is used; Kimina rows are unchanged).

Run it in the verifier image, which has the REPL and Mathlib, with this repository mounted or copied at the Run's code ref:

```bash
docker run --rm -p 127.0.0.1:8002:8002 -v "$PWD:/work:ro" -e PYTHONPATH=/work/src \
    --cpus=8 --memory=16g --entrypoint python3 aria-kimina-lean:4.33.1-verifier-v1 \
    -m aria_ta4_phase2.serving.incremental_lean_server --port 8002 --max-sessions 1 --max-rss-gb 12
# run config: agent_mode: file-edit-v1|v2, lean_incremental_url: http://localhost:8002
```

**Sessions are pod-local.** On Kubernetes, run one pod (or address pods individually). A load-balanced multi-replica Service would send a Task's checks to a pod that does not hold its session; the client would then open a new session there, which is a clean full check, correct but without reuse. Size it like the Kimina verifier: one REPL per concurrent Task, `--max-sessions` ≥ requested concurrency. No EIDF manifest is provided yet, because the backend is off by default.

**Tests.** `tests/test_incremental_lean.py` runs offline against a fake REPL: reuse, header change, timeout, crash, `max_checks` restarts, line offsets, session isolation and the pool limit, eviction, fallback, call-log fields and config validation. `tests/test_incremental_lean_live.py` runs against the real REPL inside the image (`ARIA_LIVE_LEAN_REPL=1`): agreement on every fixture revision, reuse and invalidation, no leakage between sessions, timeout recovery, and the HTTP service end to end.

**Limitations.** No intra-proof reuse is exposed beyond what Lean's command snapshots give. Checkpoints are in-process only: no pickling, so a restart loses them. The measurements come from fixture histories on one host, not EIDF traces. Latency, CPU and memory against stateless checking at the intended concurrency must be measured (variant E in [ablations.md](ablations.md)) before any default change.
