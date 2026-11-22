# DeepSeek Harness integration: CPU-agent pilot

This integration retains the three-part EIDF architecture:

1. **GPU model service**: GLM-5.3-Flash on vLLM/SGLang with an OpenAI-compatible `/v1` endpoint.
2. **CPU Lean service**: Kimina 4.33.1 `/verify` endpoint.
3. **CPU benchmark Job**: Python runner launches a reusable DeepSeek Harness SDK runtime. Its single Lean MCP tool runs as a local stdio subprocess, forwarding code to Kimina over HTTP.

**Current scope:** the runner loads the official PutnamBench Lean 4 Problems from the pinned submodule and runs one Task per Problem, but it does **not** grade final submissions or collect GPU tokens/s, TTFT or TPOT. It records each Task's final response, finish status and wall time. Successful Lean compilation in a `verify_lean` call is **not** a solve.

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

The runner only takes endpoint URLs and a serving-engine name. It never calls Kubernetes or relies on cluster DNS; use port forwards or the host's addresses. It passes the endpoints to the harness patch through `LLM_BASE_URL`, `LLM_MODEL_ID`, `LLM_CONTEXT_WINDOW` and `LEAN_SERVER_URL`. Set `ARIA_PYTHON_BIN` only if the MCP Lean tool must use a different interpreter (default: the runner's).

Only `lean4` is implemented. `isabelle` and `coq` are accepted as Language values but fail immediately with a "not implemented" error. Only requested concurrency 1 is implemented.

Make sure the benchmark host can reach both services and the serving engine supports correct GLM tool calling. For the Lean pod, use the proven `LEAN_SERVER_MAX_REPL_MEM=64G` (virtual memory) and `LEAN_SERVER_MAX_REPLS=1` with an independent actual RAM limit for the initial test.

## Smoke run (N = 1)

```bash
python -m aria_ta4_phase2.runners.run_putnambench \
  --config configs/runs/putnambench_lean4.yaml \
  --n 1 \
  --llm-base-url http://localhost:8000/v1 \
  --verifier-url http://localhost:8001
```

The Problem selection is the first `n` of the 672 Lean 4 Problems sorted by problem ID (non-problem files such as `lakefile.lean` are excluded). Each Task's message is the versioned system prompt (`src/aria_ta4_phase2/tasks/putnambench_prompt.py`) followed by the Problem file exactly as it is, including the docstring and reference-answer comment. Nothing from `informal/putnam.json` is added. The SDK has no documented per-run system-prompt parameter, so the system prompt is placed at the start of the Task message.

Results go to `results/<model>/putnambench-<language>/<accelerator>-x-<count>/<engine>/concurrency-<c>/<timestamp>/`. The runner refuses to overwrite an existing Run directory. Outputs:

- `metadata.json`: fully resolved config, PutnamBench commit, prompt version and hash, harness patch hash, Problem IDs
- `tasks.jsonl`: one record per Task (problem ID, status `completed`/`error`, final response, finish reason, wall time; `solved` is null until grading)
- `run_summary.json`: Task count and Run wall time
- `workspace/`, `dsh-home/sessions/`: the harness workdir and durable agent session traces

## Plugin profile

`configs/deepseek_harness/eidf.patch.yml` is an overlay on the official `sdk-minimal` profile. It:

- Disables the default DeepSeek adapter, DeepSeek session-log upload, default persistent shell, and filesystem tool.
- Adds a custom `openai-completions` provider pointing at the model service.
- Registers an MCP **stdio** client that launches `python -m aria_ta4_phase2.tools.lean_mcp_server`. No additional Kubernetes MCP deployment is needed.
- Enables one `verify_lean(code)` tool. Its result is feedback only, with conservative rejection flags for `sorry` and obviously prohibited constructs.

**Security:** DeepSeek Harness explicitly describes itself as developer-preview software. Run it in a restricted CPU pod without unrelated credentials, with a dedicated writable workdir and appropriate network restrictions. Disabling user-facing shell tools is not equivalent to full OS isolation. Check plugin config against the installed SDK version because Cordis row replacements are not recursive merges. The MCP adapter's executable Python interpreter must have this ARIA package installed.

## Important benchmark limitations

The current pilot does **not** enforce a fixed PutnamBench theorem statement or prevent an agent from changing the theorem in a submitted source. Even `no_reported_errors` from Kimina does **not** establish an official solve: your trusted grader must assemble the fixed statement and candidate proof, reject axioms/sorries, and verify no unauthorized assumptions.

Similarly, output tokens/sec, per-request TTFT/TPOT, GPU utilization, GPU-hours per solved problem, and Lean-call latency aggregation are **not** currently produced. Add a collector using Harness session usage/timestamp records and/or serving-engine metrics, and sample GPU resource usage separately.

## Source references

- [DeepSeek Harness Python SDK](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/guide/python-sdk.md)
- [DeepSeek Harness MCP client](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/mcp/mcp-client/README.md)
- [DeepSeek Harness OpenAI-compatible adapters](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/llm/llm-pi-ai/README.md)
- [Safety notice](https://github.com/deepseek-ai/deepseek-harness/blob/master/SAFETY.md)
