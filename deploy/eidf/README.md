# EIDF Kubernetes deployment recipes

Recipes and a runbook for running PutnamBench (Lean 4) on the EIDF GPU service, namespace `eidf230ns`. Everything EIDF-specific lives here: namespace, Kueue queue, PVCs, in-cluster Service names and image locations. The benchmark runner (`src/aria_ta4_phase2/`) only takes endpoint URLs and a serving-engine name, so another Platform (such as a vast.ai shell host) gets its own folder under `deploy/` and needs no runner change.

| File | What it runs |
|---|---|
| [`vllm-glm53-flash.yaml`](vllm-glm53-flash.yaml) | GLM-5.3-Flash on vLLM, 8 × H100 on one node, 1,048,576-token context. Service `vllm-glm53-flash:18083` |
| [`kimina-verifier.yaml`](kimina-verifier.yaml) | Kimina Lean 4.33.1 Verifier for the agents' `verify_lean` calls, sized for the requested concurrency. Service `kimina-verifier:8000` |
| [`kimina-grader.yaml`](kimina-grader.yaml) | A second Kimina instance used only by the Grader. Service `kimina-grader:8000` |
| [`results-pvc.yaml`](results-pvc.yaml) | `aria-results-pvc`, where the runner writes Run directories (`/results`) |
| [`runs/putnambench_lean4_smoke.yaml`](runs/putnambench_lean4_smoke.yaml) | N = 1 smoke run config with the in-cluster URLs |
| [`runner-job.yaml`](runner-job.yaml) | CPU Job that checks out this repo, takes the run config and runs (or resumes) a Run |
| [`grader-job.yaml`](grader-job.yaml) | CPU Job that grades a finished Run and writes the Phase 1 files |
| [`results-shell.yaml`](results-shell.yaml) | Short-lived shell on the results PVC, used to copy Runs out |
| [`pins.yaml`](pins.yaml) | Deployment manifest: the image digests, vLLM arguments, model and Lean versions of every recipe above (see [Pinned artifacts](#pinned-artifacts-and-run-provenance)) |

All long-running services are Kueue-admitted Jobs (like the earlier GPT-OSS server), not Deployments. They are created with `generateName`, so use `kubectl create -f`, not `apply`, and find them by their `app` label.

Throughout: `alias k='kubectl -n eidf230ns'`.

## 0. One-time setup

1. **Model weights** on `llm-cache-pvc` at `/llm-cache-pvc/models/zai-org/GLM-5.3-Flash` (~306 GiB of FP8).
2. **Kimina images.** For the independent grader, build `aria-kimina-lean:4.33.1` as in [docs/lean_server.md](../../docs/lean_server.md#1-build-a-putnambench-compatible-image-linux--docker), including the Node.js fix. Build the agent Verifier with `scripts/build_lean_verifier.sh`. Push both to a registry the cluster can pull from, then pin each pushed image by digest in its recipe and in [`pins.yaml`](pins.yaml):

   ```bash
   bash scripts/build_lean_verifier.sh ghcr.io/yufan196884/aria-kimina-lean:4.33.1-verifier-v1
   docker push ghcr.io/yufan196884/aria-kimina-lean:4.33.1-verifier-v1
   docker tag aria-kimina-lean:4.33.1 ghcr.io/yufan196884/aria-kimina-lean:4.33.1
   docker push ghcr.io/yufan196884/aria-kimina-lean:4.33.1
   ```

   Then resolve each digest (`docker inspect --format '{{index .RepoDigests 0}}' <image>`) and set `image: <tag>@sha256:<digest>` in the recipe and in `pins.yaml`. The tests keep the two in sync. If you use another registry, edit `image` in both `kimina-*.yaml` files. If the package is private, add an `imagePullSecrets` entry to both.
3. **GitHub token.** The runner and Grader Jobs fetch this private repo. Create a fine-grained token with read-only *Contents* access to this repository only:

   ```bash
   k create secret generic aria-github-token --from-literal=token=<github token>
   ```

   The token is sent only as a header on the one `git fetch` and is not written to the checkout.
4. **Results PVC:**

   ```bash
   k create -f deploy/eidf/results-pvc.yaml
   ```

## 1. Deploy the services

```bash
k create -f deploy/eidf/vllm-glm53-flash.yaml
k create -f deploy/eidf/kimina-verifier.yaml
```

The Services are created alongside the Jobs. If a Service already exists from an earlier deploy, `create` reports `AlreadyExists` for it and still creates the Job. That is expected.

**vLLM** can take a long time to load (weights and CUDA graphs; the Job allows up to 2 h to become ready). Follow it, then check the API through a port forward:

```bash
k get pods -l app=vllm-glm53-flash
k logs -f -l app=vllm-glm53-flash          # wait for "Application startup complete"
k port-forward svc/vllm-glm53-flash 18083:18083 &
curl -s localhost:18083/v1/models | python -m json.tool   # id glm-5.3-flash, max_model_len 1048576
```

Then confirm the usage schema the Run will rely on: prefix-cache counts must be reported (`--enable-prompt-tokens-details`), not merely assumed zero:

```bash
python scripts/probe_usage_schema.py --llm-base-url http://localhost:18083/v1 --model glm-5.3-flash \
  --out usage-schema.json
```

Keep `usage-schema.json` with the Run. `cached_tokens.repeated_prefix.available` should be `true`. If a field is `"available": false`, the Run's metrics report that count as unavailable rather than zero ([docs/metrics.md](../../docs/metrics.md#token-accounting)).

If vLLM cannot reserve KV cache for 1,048,576 tokens, lower `--max-model-len` in the recipe **and** `context_window` in the run config to the same value, then redeploy.

**Verifier.** The first request loads Mathlib, so allow it a minute:

```bash
k port-forward svc/kimina-verifier 8001:8000 &
curl -sS -X POST localhost:8001/verify -H 'Content-Type: application/json' \
  -d '{"codes":[{"custom_id":"smoke","proof":"import Mathlib\ntheorem smoke : 1 + 1 = 2 := by norm_num"}],"infotree_type":"original"}'
```

The response should have `"env"` and no `"messages"` with `"severity":"error"`. With the port forward up, `LEAN_SERVER_URL=http://localhost:8001 python scripts/smoke_lean.py` runs the repo's transport smoke test from your machine.

## 2. Launch the N = 1 smoke Run

Load the run config and start the runner:

```bash
k create configmap aria-run-config --from-file=run.yaml=deploy/eidf/runs/putnambench_lean4_smoke.yaml
k create -f deploy/eidf/runner-job.yaml
k logs -f -l app=aria-putnambench-run
```

`ARIA_REPO_REF` in `runner-job.yaml` selects the code (default `main`). For a Run you will report, set it to a commit SHA or tag and use the same ref to resume and grade. The log prints the commit it checked out, then `[1/1] putnam_1962_a1: <status>`, then `Run written to /results/glm-5.3-flash/putnambench-lean4/H100-x-8/vllm/concurrency-1/<timestamp>`. Note that path.

To change the run config, recreate the ConfigMap (`k delete configmap aria-run-config` first). The Job never retries itself (`backoffLimit: 0`), because a retry would start a second Run directory. If the runner pod dies, or Tasks end with status `error`, **resume** the Run instead: in `runner-job.yaml` set `ARIA_RUNNER` to `resume_putnambench` and `ARIA_ARGS` to the Run directory, then `k create -f deploy/eidf/runner-job.yaml` again. See [Resuming a Run](../../docs/deepseek_harness.md#resuming-a-run).

## 3. Grade the Run

```bash
k create -f deploy/eidf/kimina-grader.yaml
k get pods -l app=kimina-grader              # wait for Running and Ready
```

In `grader-job.yaml`, set `RUN_DIR` to the path from the runner log and `ARIA_REPO_REF` to the Run's ref. Then:

```bash
k create -f deploy/eidf/grader-job.yaml
k logs -f -l app=aria-putnambench-grade      # ends with "Solved <s>/<N> (putnambench-lean4-grader-v1)"
```

A failed Grader Job means a Verifier failure (`grader_error`). That verdict is not final, so create the Job again. Grading is idempotent. See [docs/grader.md](../../docs/grader.md).

## 4. Collect the results

```bash
k create -f deploy/eidf/results-shell.yaml
pod=$(k get pods -l app=aria-results-shell --field-selector=status.phase=Running -o name | head -1)
k exec "$pod" -- find /results -name run_summary.json
run=glm-5.3-flash/putnambench-lean4/H100-x-8/vllm/concurrency-1/<timestamp>
mkdir -p "results/$run"
k cp "${pod#pod/}:/results/$run" "results/$run"
```

Check that the copy holds `metadata.json`, `tasks.jsonl`, `run_summary.json`, `grading.json`, the `detailed-results_`, `metadata_`, `metrics_` and `output-data_` files, `verifier-calls.jsonl` and `engine-metrics/`. `results/` is git-ignored apart from its README; see [docs/metrics.md](../../docs/metrics.md) for what each file holds. The shell ends by itself after an hour.

## Pinned artifacts and Run provenance

Every recipe that takes part in a Run names an immutable image, and [`pins.yaml`](pins.yaml) lists them all. `tests/test_deploy_recipes.py` fails if a recipe and the manifest disagree, if an image has neither a digest nor a documented pending reason, or if a recipe re-pulls a mutable tag.

| Component | Pinned to | Status |
|---|---|---|
| vLLM | `vllm/vllm-openai:nightly-3d7020db…@sha256:4d062f86…` (the nightly of 2026-12-03) | Resolved 2026-12-04. **Not yet smoke-validated**: earlier Runs pulled the mutable `nightly` tag, whose digest was not recorded. Run the N = 1 smoke Run on it and set `smoke_validated: true`. If it fails, pin the `imageID` of a pod that worked (`k get pod <pod> -o jsonpath='{.status.containerStatuses[0].imageID}'`). |
| vLLM arguments | as before, plus `--enable-prompt-tokens-details` | Needed for prefix-cache token counts (issue #35). Every other argument is unchanged, so the baseline GLM/H100 configuration is preserved. |
| Grader Verifier | `ghcr.io/yufan196884/aria-kimina-lean:4.33.1@sha256:4addde70…` | Resolved from GHCR; independent grading uses this pinned image. |
| Agent Verifier | `…:4.33.1-verifier-v1` | **Digest pending**: the tag was not on GHCR on 2026-12-04. Push it (step 0.2), then pin it. |
| Runner and Grader Jobs | `python:3.12-bookworm@sha256:5f0cc9bc…` | Resolved 2026-12-04. The code itself is `ARIA_REPO_REF`: use a commit SHA for a reported Run. |
| Model | `zai-org/GLM-5.3-Flash` on the PVC | Revision **unavailable** (not recorded when the weights were copied). Fill in `model.revision` in `pins.yaml` before reporting. |
| Lean / Mathlib / REPL / Kimina | `v4.33.1` / `0df444a3…` / `v1.4.0_lean-toolchain-v4.33.1` / `fb2393de…` | Same as the PutnamBench pin (checked by the tests). |

To change any of them, update the recipe and `pins.yaml` together, rerun the tests and the smoke Run, and record the change. Keep the old values in Git history so the baseline stays available for controlled ablations.

**Run provenance.** The smoke run config sets `deployment_manifest: deploy/eidf/pins.yaml`. Each Run's `metadata.json` then has a `provenance` section, and each resume entry its own. It holds the manifest verbatim with its SHA-256, the repo commit (and whether the checkout was modified), the PutnamBench commit with the Lean toolchain and Mathlib revision it pins, the Harness SDK and MCP versions, the prompt, patch and grader hashes, and what vLLM itself reports (`GET /version`, and the served model's root and `max_model_len`). A value the runner cannot resolve is recorded as `{"value": null, "unavailable": "<reason>"}`. With `engine_version: null` in the run config, the engine-reported version fills Phase 1's `vllm_version`.

## 5. Tear down

The services hold GPUs and CPUs until their Jobs are deleted:

```bash
k delete job -l app=vllm-glm53-flash
k delete job -l app=kimina-verifier
k delete job -l app=kimina-grader
k delete job -l app=aria-putnambench-run
k delete job -l app=aria-putnambench-grade
k delete job -l app=aria-results-shell
```

The Services, ConfigMap, Secret and `aria-results-pvc` (with the results) remain for the next Run.

## Scaling beyond the smoke Run

- **N = 100:** copy the smoke config and set `n: 100`. `engine_version` can stay `null`, because the version vLLM reports is recorded. Recreate the ConfigMap from that file.
- **Requested concurrency c:** set `concurrency: c` in the run config and size the agent Verifier so that `replicas × LEAN_SERVER_MAX_REPLS ≥ c`, with the per-pod CPU and memory given in [`kimina-verifier.yaml`](kimina-verifier.yaml). vLLM runs at most 16 sequences at once (`--max-num-seqs 16`), so raise that before going above c = 16. Set the `import Mathlib` count in `LEAN_SERVER_INIT_REPLS` to the per-pod pool size. Give the runner Job about 1 CPU per 4 slots beyond the default 4. The Grader instance stays at one REPL.
- **Another Platform:** add `deploy/<platform>/` with its own recipes and a run config pointing at that Platform's endpoints. Nothing in `src/` changes.
