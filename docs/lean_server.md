# Lean 4 verifier for PutnamBench

## Architecture

The Python benchmark runner talks to an HTTP Lean verification service. vLLM and SGLang use **the same** verifier URL and Lean/Mathlib versions. Do not run a fresh Lean install in each tool call.

Recommended implementation: [Kimina Lean Server](https://github.com/project-numina/kimina-lean-server), deployed on a CPU node or local Linux Docker host. This repository holds only the client code and setup documentation; it does not vendor Kimina.

## Version pinning (checked November 2026)

[PutnamBench](https://github.com/trishullab/PutnamBench) currently uses **Lean v4.33.1** (`lean4/lean-toolchain`) and **Mathlib v4.33.1** (`lean4/lakefile.lean`). Pin the actual PutnamBench commit as well as the Lean and Mathlib versions in every benchmark result. Do not silently use the prebuilt Kimina 2.0.0 image: its default Lean version is v4.26.0.

The upstream Lean REPL does not expose a `v4.33.1` revision, but the [LeanInteract-maintained REPL fork](https://github.com/augustepoiroux/repl) does have the tag `v1.4.0_lean-toolchain-v4.33.1`.

## Dockerfile prerequisite: stable Node.js for Prisma

Before building, open the upstream Kimina `Dockerfile` and add `nodejs npm` to the existing `apt-get install -y` package list (which currently includes `ca-certificates curl git build-essential unzip jq`):

```dockerfile
RUN apt-get update && apt-get install -y \
      ca-certificates curl git build-essential unzip jq \
      nodejs npm \
    && node --version && npm --version \
    && apt-get clean && rm -rf /var/lib/apt/lists/*
```

This avoids a known build failure where Prisma's `nodeenv` attempts to parse a prerelease Node version such as `27.0.0-alpha.0.1.1` and raises `ValueError: invalid literal for int() with base 10: '0-alpha'`. Prisma Client Python will prefer a sufficiently recent globally installed `node` and `npm` by default.

## 1. Build a PutnamBench-compatible image (Linux + Docker)

```bash
git clone https://github.com/project-numina/kimina-lean-server.git
cd kimina-lean-server

docker build \
  --build-arg LEAN_SERVER_LEAN_VERSION=v4.33.1 \
  --build-arg REPL_REPO_URL=https://github.com/augustepoiroux/repl.git \
  --build-arg REPL_BRANCH=v1.4.0_lean-toolchain-v4.33.1 \
  --build-arg MATHLIB_BRANCH=v4.33.1 \
  -t aria-kimina-lean:4.33.1 .
```

**Important:** This is a targeted build configuration based on the published Dockerfile/setup.sh and an existing REPL version tag, not a claim of a tested end-to-end build. If Kimina has changed its REPL interface, check the compatibility of this particular combination before the actual benchmark.

## 2. Run the interactive verifier

Build the separate image used by the verifier Job from the benchmark repository root:

```bash
bash scripts/build_lean_verifier.sh
```

The script checks out Kimina `fb2393de3461db35eda4c714e3fd21187e92ec90`, applies the verifier patch and pins the same Lean, Mathlib and REPL versions as the grader.

```bash
docker run --rm --name aria-lean-server \
  -p 127.0.0.1:8000:8000 \
  --cpus=8 --memory=16g --pids-limit=256 \
  --cap-drop=ALL --security-opt=no-new-privileges \
  -e LEAN_SERVER_MAX_REPLS=1 \
  -e LEAN_SERVER_MAX_REPL_MEM=64G \
  -e LEAN_SERVER_MAX_WAIT=10 \
  -e 'LEAN_SERVER_INIT_REPLS={"import Mathlib":1}' \
  aria-kimina-lean:4.33.1-verifier-v1
```

The service listens at `http://127.0.0.1:8000`. Restrict access to your own worker pods or trusted local clients; Lean source is untrusted code. The resource values above are starting points, not throughput estimates.

**Locally validated (2026-11-20):** The initial `LEAN_SERVER_MAX_REPL_MEM=3G` caused a Kimina `Failed to run header on REPL` response. Direct REPL execution with `ulimit -v 3145728` failed with `libc++abi: ... failed to create thread`. Changing the runtime setting to `LEAN_SERVER_MAX_REPL_MEM=64G` and `LEAN_SERVER_MAX_REPLS=1` (with Docker `--memory=16g`) allowed `/verify` to check `import Mathlib; theorem test_addition : 1 + 1 = 2 := by norm_num`, producing `{"results":[{"custom_id":"test_valid","response":{"env":1,"time":0.074237}}]}`. This is a tested local configuration, **not** a multi-worker/Kubernetes performance guarantee. Kimina uses `RLIMIT_AS` for its per-REPL memory setting, which limits *virtual address space*, whereas Docker/Kubernetes memory limits control actual usage. For Kubernetes smoke testing, start with the same REPL settings and scale only after load testing.

## 3. Verify the HTTP endpoint

From another terminal:

```bash
curl -sS -X POST http://127.0.0.1:8000/verify \
  -H "Content-Type: application/json" \
  -d '{"codes":[{"custom_id":"smoke","proof":"import Mathlib\ntheorem smoke : 1 + 1 = 2 := by norm_num"}]}'
```

For the runner in this repo:

```bash
python -m pip install -e .
python scripts/smoke_lean.py
```

The `/verify` response gives diagnostics; do not equate HTTP 200 with a successful proof. Inspect the per-proof errors and unfinished proof markers.

## 4. Check the official PutnamBench environment independently

```bash
git clone https://github.com/trishullab/PutnamBench.git
cd PutnamBench/lean4
git rev-parse HEAD
cat lean-toolchain
lake exe cache get
lake env lean --version
```

Use the **identical** Lean/Mathlib environment in the verifier and the selected problem files. Avoid running `lake update` during experiments because that can change dependencies.

## 5. Integrate with the benchmark runner

Set:

```bash
export LEAN_SERVER_URL=http://127.0.0.1:8000
```

Call `KiminaLeanClient.verify(code, custom_id)` from `src/aria_ta4_phase2/serving/lean_client.py` for each candidate. Your LLM loop should send Lean diagnostics back as tool feedback and record wall-clock verification latency separately from GPU token generation.

Important: the prompt/agent must **only fill permitted placeholders** in the fixed benchmark statement. For scoring, reject `sorry`, `admit`, `sorryAx`, unauthorized axioms and modified statements. Distinguish Lean elaboration success, proof completeness, tool error, and request timeout. A theorem that still contains `sorry` may compile with warnings and must NOT count as solved. For rigorous evaluation, run a separate final compilation/checker with the selected original theorem and examine its axioms; a raw code-string check alone is not proof-integrity validation.

## 6. Kubernetes deployment

For EIDF, run this image as a separate **CPU-only Kueue Job and ClusterIP Service**; do not put it inside each GPU inference pod. The recipes are [`deploy/eidf/kimina-verifier.yaml`](../deploy/eidf/kimina-verifier.yaml) (agent tool calls, with how to size it for the requested concurrency) and [`deploy/eidf/kimina-grader.yaml`](../deploy/eidf/kimina-grader.yaml) (the Grader's own instance); see the [EIDF runbook](../deploy/eidf/README.md). Allocate CPU/memory limits, cap REPL concurrency, do not expose the service publicly, and use a namespace network policy. Change `LEAN_SERVER_URL` to your internal service address (for example `http://lean-server:8000`). Record CPU utilization, Lean queue/wait time, requests, errors, timeouts, and total verification time separately from GPU inference metrics.

## Verifier deadlines, readiness and replay

The diagnostic settings allow 10 s for pool acquisition, 120 s total for starting a REPL, loading its header and executing the candidate, 150 s for the HTTP client and 180 s for MCP. The verifier image patch starts a monotonic compilation deadline after acquisition. On a body or header timeout Kimina removes the worker from the pool, wakes a waiter and schedules the old process for closure. The next call can therefore include a cold Mathlib reload. Disconnecting a legacy `/verify` client does not itself cancel compilation. Server deadlines still apply after a disconnect.

Use a freshly started verifier Job for each comparable run. Set the Mathlib count in `LEAN_SERVER_INIT_REPLS` equal to the per-pod pool size. Startup awaits header initialization (60 s per parallel import) before serving `/health`. An initialization failure fails startup. Successful responses carry the pool wait setting, configured headers and measured startup duration in `verifier_stats` in the raw artifact. The pod logs also report warm-up separately. A different import header or a timeout can require a replacement after readiness.

Each Task attempt gets a fresh Harness runtime on its slot and a unique `attempt_id` in `tasks.jsonl`. Call summaries in `verifier-calls.jsonl` link to UTF-8 source, raw response when received and normalized diagnostics under `verifier-artifacts/<attempt_id>/<call_index>/`. Paths are relative to the original Run root, including when resume archives a summary. The model only has the verify tool. Keep the results volume off the verifier pod, where candidate Lean code runs. Match `call_id` to Kimina's snippet ID in server logs. An unavailable timing, including serialization time, is null.

From the benchmark checkout with the package installed, run the following against a dedicated single-REPL pod with a 10 s pool wait. The probe prints one JSON record per call, including raw response, response body bytes and wall time. It forces a cold header, occupies the worker to exercise pool saturation, and immediately checks a valid proof after a compilation timeout. It then compares identical valid, failing and sorry proofs with trees off and on in alternating order. Use the recovery row's latency as the observation for that pod. If the deadline is missed, retain the JSONL and pod logs, correlate the call IDs and check the header reload, pod memory and initialization before using that pod for benchmarking.

```bash
python scripts/probe_lean_verifier.py --url http://localhost:8001 > verifier-probe.jsonl
python scripts/probe_lean_verifier.py --url http://localhost:8001 \
    --replay "$RUN/verifier-artifacts/$ATTEMPT/$CALL/candidate.lean" --timeout 120
```

The client contract tests run offline. Live response-size, latency and recovery measurements require the built verifier image.
