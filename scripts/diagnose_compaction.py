"""Diagnose DeepSeek Harness compaction and max-token finishes against a scripted fake engine.

Runs the *pinned* DeepSeek Harness SDK (``pip install -e '.[harness]'``) with the
repository's harness patch, in ``file-edit-v1`` mode, through the recording
proxy, against a scripted OpenAI-compatible engine on 127.0.0.1. No GPU, model
or Verifier is needed (the script never calls a verify tool).

Scenario ``compaction`` (artificially small context window):

1. the agent writes a proof marker into ``solution.lean`` (``write_file``);
2. the engine reports a prompt size above the compaction threshold, so the
   Harness should send a compaction request (detected by its directive);
3. after compaction the agent reads ``solution.lean`` back (``read_file``),
   which shows whether tools still work and the proof is rediscovered from the
   workspace rather than from history;
4. the agent answers ``SUBMIT``.

Scenario ``length``: the first agent turn ends with ``finish_reason: length``
(truncated, no tool call). The report shows whether the Harness continues with
another request or ends the session, and with which finish reason.

    python scripts/diagnose_compaction.py --scenario compaction --out report.json

The report lists every request the engine saw (kind, message roles, sampling,
``max_tokens``, ``chat_template_kwargs``), the proxy's ``detailed-results`` rows,
the session's finish reason and the final ``solution.lean``.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any

from aria_ta4_phase2.agents.deepseek_harness_agent import DeepSeekHarness, DeepSeekHarnessAgent
from aria_ta4_phase2.runners.run_config import resolve_config
from aria_ta4_phase2.runners.run_putnambench import HARNESS_PROVIDER, harness_environment, reasoning_effort
from aria_ta4_phase2.serving.recording_proxy import RecordingProxy, Sampling
from aria_ta4_phase2.serving.request_telemetry import COMPACTION, request_kind
from aria_ta4_phase2.tools.task_workspace import initialize_workspace

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "configs/deepseek_harness/glm_openai.patch.yml"
PROOF_MARKER = "-- ARIA-DIAGNOSTIC-PROOF-STATE"
ORIGINAL = "theorem diag : True :=\n  sorry\n"
PROOF = f"{PROOF_MARKER}\ntheorem diag : True :=\n  trivial\n"
TOOL = "mcp__lean__"  # the Harness prefixes MCP tools with mcp__<serverName>__
SUMMARY = ("Summary: the proof of `diag` was written to solution.lean with write_file; "
           "read solution.lean to recover it, then answer SUBMIT.")


def _sse(chunks: list[dict[str, Any]], usage: dict[str, Any]) -> bytes:
    events = chunks + [{"choices": [], "usage": usage}]
    return b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in events) + b"data: [DONE]\n\n"


def _tool_chunks(call_id: str, name: str, arguments: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "reasoning": "planning"}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": call_id, "type": "function",
                                                              "function": {"name": name, "arguments": ""}}]}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {
            "arguments": json.dumps(arguments)}}]}, "finish_reason": "tool_calls"}]},
    ]


def _text_chunks(text: str, finish_reason: str) -> list[dict[str, Any]]:
    return [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "reasoning": "thinking"}}]},
        {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish_reason}]},
    ]


class ScriptedEngine:
    """Answers each chat-completions request from the scenario script and records it."""

    def __init__(self, scenario: str, huge_prompt_tokens: int, window: int):
        self.scenario = scenario
        self.window = window
        # Pad the proof so the write_file call alone puts the history above the threshold.
        self.proof = PROOF + "-- " + ("lemma step holds " * 20000)[:min(90_000, int(huge_prompt_tokens * 4.3))] + "\n"
        self.huge = huge_prompt_tokens
        self.requests: list[dict[str, Any]] = []
        self.agent_turns = 0
        self.compactions = 0
        engine = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                self._send(b'{"data": [{"id": "diag"}]}', "application/json")

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                overflow = engine.overflow(body)
                if overflow is not None:
                    self._send(json.dumps(overflow).encode(), "application/json", status=400)
                    return
                chunks, usage = engine.answer(body)
                self._send(_sse(chunks, usage), "text/event-stream")

            def _send(self, data: bytes, content_type: str, status: int = 200) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def prompt_tokens(self, body: dict[str, Any]) -> int:
        """A stand-in tokenizer: about 4 characters per token."""
        return max(1, len(json.dumps(body.get("messages") or [])) // 4)

    def overflow(self, body: dict[str, Any]) -> dict[str, Any] | None:
        """vLLM's 400 for a prompt plus output reservation above the window, or None."""
        prompt = self.prompt_tokens(body)
        out = body.get("max_completion_tokens") or body.get("max_tokens") or 0
        if prompt + out <= self.window:
            return None
        self.requests.append({"kind": "rejected_overflow", "prompt_tokens": prompt, "max_tokens": out,
                              "n_messages": len(body.get("messages") or [])})
        return {"error": {"message": f"This model's maximum context length is {self.window} tokens. However, "
                                     f"you requested {prompt + out} tokens ({prompt} in the messages, {out} in "
                                     "the completion). Please reduce the length of the messages or completion.",
                          "type": "BadRequestError", "param": None, "code": 400}}

    def answer(self, body: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        kind = request_kind(body)
        messages = body.get("messages") or []
        self.requests.append({
            "kind": kind, "roles": [m.get("role") for m in messages], "n_messages": len(messages),
            "max_tokens": body.get("max_tokens", body.get("max_completion_tokens")),
            "temperature": body.get("temperature"), "seed": body.get("seed"),
            "chat_template_kwargs": body.get("chat_template_kwargs"),
            "tools": sorted(t.get("function", {}).get("name") for t in body.get("tools") or []),
            "message_chars": len(json.dumps(messages)),
            "tail": [str(m.get("content"))[:200] for m in messages[-2:]],
        })
        small = {"prompt_tokens": self.prompt_tokens(body), "completion_tokens": 20,
                 "prompt_tokens_details": {"cached_tokens": 0}}
        if kind == COMPACTION:
            self.compactions += 1
            return _text_chunks(SUMMARY, "stop"), small
        self.agent_turns += 1
        turn = self.agent_turns
        limit = body.get("max_completion_tokens") or body.get("max_tokens")
        if limit is not None and limit < small["completion_tokens"]:
            # Like a real engine, honour the output limit: too small for a tool call, so truncated.
            self.requests[-1]["truncated"] = True
            return _text_chunks("Trunc", "length"), {**small, "completion_tokens": limit}
        if self.scenario == "length":
            if turn == 1:
                return _text_chunks("Partial reasoning cut off at the output lim", "length"), \
                    {**small, "completion_tokens": 64}
            return _text_chunks("SUBMIT", "stop"), small
        # compaction scenario
        if turn == 1:
            return _tool_chunks("call_w", TOOL + "write_file", {"path": "solution.lean", "content": self.proof}), \
                small
        if self.compactions == 0 and turn < 6:
            # Keep reporting a context above the threshold until the Harness compacts.
            return _tool_chunks(f"call_l{turn}", TOOL + "list_files", {}), small
        if not any(r.get("after_read") for r in self.requests[:-1]):
            self.requests[-1]["after_read"] = True
            return _tool_chunks("call_r", TOOL + "read_file", {"path": "solution.lean", "start_line": 1, "end_line": 3}), small
        return _text_chunks("SUBMIT", "stop"), small

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def run(scenario: str, context_window: int, max_output: int, cap_s: float = 120.0,
        continuations: int = 0) -> dict[str, Any]:
    if DeepSeekHarness is None:
        raise SystemExit("DeepSeek Harness SDK not installed: pip install -e '.[harness]'")
    config = resolve_config({
        "language": "lean4", "n": 1, "model": "diag", "llm_base_url": "http://127.0.0.1:1/v1",
        "verifier_url": "http://127.0.0.1:9", "engine": "vllm", "accelerator": "none",
        "accelerator_count": 1, "context_window": context_window,
        "max_output_tokens_per_request": max_output, "compaction_headroom_tokens": 0,
        "agent_mode": "file-edit-v1", "harness_patch": str(PATCH), "max_tokens_continuations": continuations,
    }, {})
    threshold = config.compaction_threshold_tokens()
    engine = ScriptedEngine(scenario, huge_prompt_tokens=threshold + 10, window=context_window)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        rows_path = tmp_path / "detailed-results_diag.jsonl"
        attempt = tmp_path / "attempt"
        workspace = initialize_workspace(attempt, ORIGINAL)
        result: dict[str, Any] = {}
        with RecordingProxy(engine.base_url, detailed_results_path=rows_path) as proxy:
            env = harness_environment(config, proxy.base_url_for(0), tmp_path / "verifier-calls.jsonl",
                                      task_id="diag", attempt="diag", workspace=workspace)
            env.setdefault("LLM_API_KEY", "EMPTY")  # the provider requires a key; the engine ignores it
            agent = DeepSeekHarnessAgent(provider=HARNESS_PROVIDER, model=config.model, workspace=workspace,
                                         dsh_home=attempt / "dsh-home", patch=PATCH, max_tokens=max_output,
                                         reasoning_effort=reasoning_effort(config), env=env,
                                         max_tokens_continuations=continuations)
            proxy.begin_task(Sampling(config.temperature, config.top_p, 42), example_index=0, problem_id="diag")
            tic = time.perf_counter()
            try:
                with agent:
                    outcome = agent.solve("diag", "Prove diag in solution.lean, then answer SUBMIT.")
                result = {"finish_reason": outcome.finish_reason, "final_response": outcome.final_response,
                          "event_count": outcome.event_count, "continuations": outcome.continuations,
                          "finish_reasons": list(outcome.finish_reasons), "error_code": outcome.error_code}
            except Exception as exc:  # report, do not hide
                result = {"exception": f"{type(exc).__name__}: {exc}"}
            result["wall_time_s"] = time.perf_counter() - tic
            usage = proxy.end_task()
        rows = [json.loads(line) for line in rows_path.read_text().splitlines()] if rows_path.exists() else []
        solution = (workspace / "solution.lean").read_text()
    engine.close()
    read_after_compaction = [r for r in engine.requests if r["kind"] != COMPACTION]
    return {
        "scenario": scenario,
        "sdk": _sdk_version(),
        "context_window": context_window,
        "max_output_tokens_per_request": max_output,
        "compaction_threshold_tokens": threshold,
        "session": result,
        "engine_requests": engine.requests,
        "compaction_requests": engine.compactions,
        "agent_requests": len(read_after_compaction),
        "proxy_rows": [{k: r.get(k) for k in ("request_index", "request_kind", "input_tokens", "output_tokens",
                                                "requested_max_tokens", "finish_reason", "usage_status",
                                                "http_status")} for r in rows],
        "proxy_task_usage": vars(usage),
        "solution_has_proof": PROOF_MARKER in solution,
    }


def _sdk_version() -> str | None:
    try:
        from importlib.metadata import version
        return version("deepseek-harness-sdk")
    except Exception:
        return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", choices=("compaction", "length"), default="compaction")
    parser.add_argument("--context-window", type=int, default=8192)
    parser.add_argument("--max-output-tokens", type=int, default=1024)
    parser.add_argument("--cap-s", type=float, default=120.0)
    parser.add_argument("--continuations", type=int, default=0,
                        help="max_tokens_continuations: continuation messages after a max-tokens finish")
    parser.add_argument("--out", type=Path, help="Write the JSON report here (default: stdout)")
    args = parser.parse_args(argv)
    report = run(args.scenario, args.context_window, args.max_output_tokens, args.cap_s, args.continuations)
    text = json.dumps(report, indent=2, default=str)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
