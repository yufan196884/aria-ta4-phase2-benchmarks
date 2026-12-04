# Context compaction and max-token finishes

How the pinned DeepSeek Harness SDK (`deepseek-harness-sdk==0.2.3a3`, with `configs/deepseek_harness/glm_openai.patch.yml`) behaves when a Task's history approaches the context window or a model request hits its output limit, and how the runner classifies each case (issue #43).

## Diagnostic

`scripts/diagnose_compaction.py` runs the **real pinned SDK** in `file-edit-v1` mode, through the recording proxy, against a scripted OpenAI-compatible engine on 127.0.0.1. No GPU, model or Verifier is involved. The engine behaves like vLLM: it counts about 4 characters per token, rejects a prompt plus output reservation above the window with vLLM's 400 error, and truncates its reply with `finish_reason: length` when the requested output limit is too small.

```bash
pip install -e '.[harness]'
python scripts/diagnose_compaction.py --scenario compaction --out compaction.json   # 8,192-token window
python scripts/diagnose_compaction.py --scenario length --out length.json
python scripts/diagnose_compaction.py --scenario length --continuations 1 --out length-cont.json
```

The report lists every request the engine received (kind, message roles, `max_tokens`, sampling, `chat_template_kwargs`, tools) and the proxy's rows. `tests/test_compaction_recovery.py` (`PinnedSdkTests`) runs the same scenarios whenever the SDK is installed.

## Observed behaviour (SDK 0.2.3a3, 2026-12-04)

**Max-token finish.** When a model request ends with `finish_reason: length` and no tool call, the Harness **ends the session**. Its finish reason is `max-tokens` and the final response is the truncated text. It does **not** continue on its own.

**Continuation.** Sending another message in the same session (`runtime.run(..., session_id=<same>)`) continues correctly. The truncated assistant turn stays in the history, the continuation message follows it, and the next request completes normally.

**Compaction did not trigger.** The test used an artificially small window of 8,192 tokens, with a threshold of 6,553 tokens and 0 headroom. The `write_file` tool call put the history at about 7,300 engine tokens: above the threshold and below the window. Every probe gave the same result, with history between the threshold and the window, across several turns of one session and in later turns:

- no compaction request was sent (`dsh-compaction-basic`'s directive never appeared);
- the runtime **clamped the next request's `max_completion_tokens`** to fit the window (down to 1);
- the model's reply was truncated (`length`) and the session ended with `max-tokens`;
- if a fake engine reports more prompt tokens than the window, the runtime ends the turn with `CONTEXT_WINDOW_EXCEEDED` ("pi-ai detected context overflow").

The composed profile does contain the `compaction-basic` row with our settings (`dsh --profile sdk-minimal --patch … --dump-config`), and the config validates against the SDK's schema. We have not determined why auto-compaction does not run (it may need a trigger the SDK profile lacks), so **compaction cannot be relied on with this SDK**. Proof state is still preserved: `solution.lean` held the proof written before the clamp, so a file-mode Task's work survives in its workspace.

Thinking and sampling are preserved on every request: the proxy sets temperature, `top_p` and seed, and `chat_template_kwargs` (`enable_thinking`, `clear_thinking: false`) passes through unchanged, compaction requests included (tested in `ProxyCompactionTests`).

## How the runner classifies these endings

Nothing ends silently as a clean success:

| Harness ending | Task status | `limitation` |
|---|---|---|
| `max-tokens`, last request's output limit = `max_output_tokens_per_request` | `completed` | `max_tokens_finish` |
| `max-tokens`, last request's output limit lowered by the Harness (`requested_max_tokens` below the configured limit) | `completed` | `context_window_clamped` |
| `error` with runtime code `CONTEXT_WINDOW_EXCEEDED` | `context_exhausted` | `context_window_exceeded` |
| any other `error` | `error` (infrastructure; resumable) | — |

`completed` with a limitation keeps the Grader's usual handling: the truncated final response is graded as it stands, and in `file-edit-v2` the trusted submission record decides. `context_exhausted` is a model/harness limitation, so a resume never re-runs it. `metrics_….putnambench.limitation_counts` counts each limitation, and `output-data` rows carry `limitation`.

**Continuations** (`max_tokens_continuations`, default `0`): after a `max-tokens` finish the runner can send `CONTINUATION_MESSAGE` in the same session, up to this many times, inside the Task's wall-clock and token budget. Each continuation's model requests count toward both caps like any other. This helps when a single reply was long. It does **not** help a `context_window_clamped` Task, because the window is still full. The default stays `0` so the baseline protocol is unchanged, and the setting and message hash are recorded under `agent_settings.max_tokens_finish`. Per-request output limits are not lowered: `max_output_tokens_per_request` must stay below `context_window` and is recorded as configured.

## Expenditure

Compaction requests, if any, are tagged `request_kind: compaction` and count exactly once toward every token metric and the token cap. `metrics_….putnambench.requests_by_kind` reports their requests, input and output tokens, request latency, failed and cancelled requests and estimated tokens. Each Task record's `usage` has `compaction_requests`, `length_finishes` and `last_requested_max_tokens`. The wall-clock cap applies during a compaction request like any other (tested).

## Follow-up

- Re-run the diagnostic after any SDK upgrade and update this page.
- With a 1,048,576-token window the clamp is far away. A live diagnostic on the real deployment (a long Task with `context_window` set lower in the run config **and** on vLLM) would confirm whether compaction triggers there.
