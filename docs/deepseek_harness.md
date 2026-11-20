# DeepSeek Harness integration: CPU-agent pilot

This integration retains the three-part EIDF architecture:

1. **GPU model service**: GLM-5.3-Flash on vLLM/SGLang with an OpenAI-compatible `/v1` endpoint.
2. **CPU Lean service**: Kimina 4.33.1 `/verify` endpoint.
3. **CPU benchmark Job**: Python runner launches a reusable DeepSeek Harness SDK runtime. Its single Lean MCP tool runs as a local stdio subprocess, forwarding code to Kimina over HTTP.

**Current scope is an integration pilot, not an official PutnamBench benchmark.** The JSONL runner does not load official PutnamBench theorem files, grade final proofs, or collect GPU tokens/s and TTFT/TPOT. It reports agent finish status and task elapsed time only. Successful Lean compilation is **not** an official proof success signal.

## Install

From the ARIA repository root, in an isolated CPU container or virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[harness]'
python -m unittest discover -s tests -v
```

The Python SDK is optional; ordinary users of this repository do not need it.

## Set model and Lean service endpoints

```bash
export LLM_BASE_URL=http://llm-server:8000/v1
export LLM_MODEL_ID=glm-local     # replace with exact id from /v1/models
export LLM_CONTEXT_WINDOW=131072 # replace with tested serving context
export LEAN_SERVER_URL=http://lean-server:8000
export ARIA_PYTHON_BIN="$(command -v python)"
```

Make sure the CPU benchmark pod can reach both services and the serving engine supports correct GLM tool calling. For local port forwards, change the URLs accordingly. For the Lean pod, use the proven `LEAN_SERVER_MAX_REPL_MEM=64G` (virtual memory) and `LEAN_SERVER_MAX_REPLS=1` with an independent actual RAM limit for the initial test.

## Pilot: one simple theorem

```bash
python -m aria_ta4_phase2.runners.run_putnambench \
  --tasks examples/putnam_pilot.jsonl \
  --limit 1 \
  --workspace /tmp/aria-harness-workspace \
  --run-dir /tmp/aria-harness-run-001 \
  --model "$LLM_MODEL_ID"
```

The run directory must not already exist. Outputs are:

- `metadata.json`: task/patch hashes, model identity, and experimental scope
- `tasks.jsonl`: agent responses and task wall times (not verified proof successes)
- `metrics.json`: provisional task elapsed time/throughput, explicit null fields for unimplemented metrics
- `dsh-home/sessions/`: the harness's durable agent session traces

To run a new test, use a new run directory. The controller keeps one SDK runtime for all tasks in the manifest and assigns a distinct session to each problem.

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
