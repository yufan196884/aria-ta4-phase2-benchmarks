"""MCP stdio bridge to the existing Kimina Lean HTTP verification server.

This is an interactive feedback tool, NOT an authoritative PutnamBench grader.
Only a trusted controller may decide whether the original theorem was proved.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import os
import json
import subprocess
import re
import time
from typing import Any, Optional

from aria_ta4_phase2.serving.lean_client import IncrementalLeanClient, KiminaLeanClient, LeanServerError
from aria_ta4_phase2.tools.verifier_artifacts import begin_call, finish_call
from aria_ta4_phase2.tools.task_workspace import WorkspaceFiles

MAX_CODE_CHARS = int(os.getenv("LEAN_TOOL_MAX_CODE_CHARS", "100000"))
DEFAULT_TIMEOUT_S = 120.0
MAX_DIAGNOSTIC_CHARS = 16000
UNTRUSTED_CONSTRUCTS = re.compile(r"\b(?:sorry|admit|sorryAx|axiom|unsafe)\b")


def inspect_verification(code: str, response: dict[str, Any]) -> dict[str, Any]:
    """Summarize feedback without certifying the proof or changing the statement."""
    results = response.get("results")
    if not isinstance(results, list) or len(results) != 1:
        return {"status": "protocol_error", "detail": str(response)[:MAX_DIAGNOSTIC_CHARS]}
    entry = results[0]
    if not isinstance(entry, dict):
        return {"status": "protocol_error", "detail": str(entry)[:MAX_DIAGNOSTIC_CHARS]}
    data = entry.get("response")
    stats = entry.get("verifier_stats") or {}
    timing = {"lean_time_s": entry.get("time", data.get("time") if isinstance(data, dict) else None)}
    if isinstance(stats, dict):
        timing.update({k: stats.get(k) for k in ("queue_time_s", "header_time_s", "repl_id", "repl_reused")})
    if entry.get("error"):
        detail = str(entry["error"])[:MAX_DIAGNOSTIC_CHARS]
        timed_out = re.match(r"Lean REPL (?:header )?command timed out\b", detail)
        return {**timing, "status": "tool_error",
                "error_type": "compile_timeout" if timed_out else "infrastructure_error", "detail": detail}
    if not isinstance(data, dict):
        return {"status": "protocol_error", "detail": str(entry)[:MAX_DIAGNOSTIC_CHARS]}
    if data.get("message"):
        return {**timing, "status": "tool_error", "error_type": "infrastructure_error",
                "detail": str(data["message"])[:MAX_DIAGNOSTIC_CHARS]}
    messages = data.get("messages") or []
    sorries = data.get("sorries") or []
    if not isinstance(messages, list) or not isinstance(sorries, list):
        return {"status": "protocol_error", "detail": "Invalid messages/sorries type"}
    errors = [
        m for m in messages
        if isinstance(m, dict) and str(m.get("severity", "")).lower() == "error"
    ]
    prohibited = bool(UNTRUSTED_CONSTRUCTS.search(code))
    status = "lean_errors" if errors else ("incomplete" if sorries or prohibited else "no_reported_errors")
    return {
        "status": status,
        "messages": str(messages)[:MAX_DIAGNOSTIC_CHARS],
        "sorries": str(sorries)[:MAX_DIAGNOSTIC_CHARS],
        "contains_prohibited_construct": prohibited,
        **timing,
        "error_type": "lean_error" if errors else None,
        "note": (
            "Diagnostic feedback only; no_reported_errors is NOT a verified PutnamBench pass. "
            "The trusted grader must fix the original theorem and reject unauthorized axioms."
        ),
    }


def tool_timeout_s() -> float:
    """The verify_lean timeout the runner passes in LEAN_TOOL_TIMEOUT_S (default 120 s)."""
    value = float(os.getenv("LEAN_TOOL_TIMEOUT_S", str(DEFAULT_TIMEOUT_S)))
    if value <= 0:
        raise ValueError("LEAN_TOOL_TIMEOUT_S must be positive")
    return value


def verifier_call_log() -> Optional[str]:
    """The Run's Verifier-call log the runner passes in ARIA_VERIFIER_CALL_LOG (None: not logged)."""
    return os.getenv("ARIA_VERIFIER_CALL_LOG") or None


def verify_lean_code(code: str, client: KiminaLeanClient | None = None,
                     call_log: Optional[str] = None) -> dict[str, Any]:
    """Compile ``code`` on the Verifier; a call that reaches it is logged to ``call_log`` when given."""
    if not isinstance(code, str) or not code.strip():
        return {"status": "invalid_input", "detail": "Lean source must be nonempty"}
    if len(code) > MAX_CODE_CHARS:
        return {"status": "invalid_input", "detail": f"Lean source exceeds {MAX_CODE_CHARS} characters"}
    started_at, tic = datetime.now(timezone.utc), time.perf_counter()
    call_id = uuid4().hex
    log = Path(call_log) if call_log else None
    record = begin_call(log, code, call_id, started_at) if log else None
    raw = None
    try:
        if client is None:
            compile_s = tool_timeout_s()
            client = KiminaLeanClient(timeout=compile_s,
                                      http_timeout=float(os.getenv("LEAN_HTTP_TIMEOUT_S", compile_s + 30)),
                                      debug_infotree=os.getenv("LEAN_DEBUG_INFOTREE") == "true")
        raw = client.verify(code, custom_id=call_id)
        result = inspect_verification(code, raw)
        if result["status"] == "protocol_error":
            result["error_type"] = "protocol_error"
    except (LeanServerError, OSError) as exc:
        raw = getattr(exc, "raw", None)
        result = {"status": "tool_error", "error_type": getattr(exc, "error_type", "infrastructure_error"),
                  "detail": str(exc)[:MAX_DIAGNOSTIC_CHARS]}
    if record is not None:
        finish_call(log, record, result, raw, time.perf_counter() - tic)
    if record is not None:
        result = {**result, "call_id": call_id, "code_sha256": record["code_sha256"]}
    return result


def incremental_client() -> Optional[IncrementalLeanClient]:
    """The attempt's incremental session client when ARIA_LEAN_INCREMENTAL_URL is set (else None).

    Falls back to the stateless Kimina verifier at LEAN_SERVER_URL if the service is unavailable.
    """
    url = os.getenv("ARIA_LEAN_INCREMENTAL_URL")
    if not url:
        return None
    compile_s = tool_timeout_s()
    http_s = float(os.getenv("LEAN_HTTP_TIMEOUT_S", compile_s + 30))
    return IncrementalLeanClient(url, timeout=compile_s, http_timeout=http_s,
                                 fallback=KiminaLeanClient(timeout=compile_s, http_timeout=http_s))


def register_file_tools(server: Any, files: WorkspaceFiles, call_log: str,
                        client: KiminaLeanClient | IncrementalLeanClient | None = None) -> None:
    """Register only workspace-scoped tools; verification uses an immutable string snapshot."""
    def action(fn, *args):
        try:
            value = fn(*args)
            if os.getenv("ARIA_AGENT_MODE") == "file-edit-v2" and args and args[0] == "solution.lean" and fn in (files.write, files.replace, files.insert):
                from aria_ta4_phase2.tools.trusted_submission import SubmissionStore
                SubmissionStore(files.root.parent).candidate(files.read("solution.lean"))
            return {"status": "ok", **(value if isinstance(value, dict) else
                                      {"files": value} if isinstance(value, list) else {})}
        except (OSError, ValueError) as exc:
            return {"status": "invalid_input", "detail": str(exc)[:MAX_DIAGNOSTIC_CHARS]}

    @server.tool()
    def list_files() -> dict:
        """List the two editable Lean files with byte and line counts."""
        return action(files.list_files)

    @server.tool()
    def read_file(path: str, start_line: int = 1, end_line: int | None = None) -> dict:
        """Read a bounded inclusive 1-based line range; use smaller ranges for large files."""
        return action(files.read_lines, path, start_line, end_line)

    @server.tool()
    def write_file(path: str, content: str) -> dict:
        """Atomically replace solution.lean or scratch.lean with UTF-8 content."""
        return action(files.write, path, content)

    @server.tool()
    def replace_text(path: str, old_text: str, new_text: str) -> dict:
        """Replace exactly one occurrence of old_text, rejecting zero or multiple matches."""
        return action(files.replace, path, old_text, new_text)

    @server.tool()
    def insert_lines(path: str, line: int, content: str) -> dict:
        """Insert before the 1-based line; line count + 1 appends."""
        return action(files.insert, path, line, content)

    @server.tool()
    def verify_file(path: str = "solution.lean") -> dict:
        """Compile and archive an exact snapshot of the file; diagnostic feedback only."""
        try:
            code = files.read(path)
        except (OSError, ValueError) as exc:
            return {"status": "invalid_input", "detail": str(exc)[:MAX_DIAGNOSTIC_CHARS]}
        return verify_lean_code(code, client=client, call_log=call_log)


def register_trusted_tools(server, files):
    from aria_ta4_phase2.tools.mathlib_search import MathlibSource, declaration_code
    from aria_ta4_phase2.tools.trusted_submission import SubmissionStore
    store = SubmissionStore(files.root.parent)

    def logged(name, fn):
        tic = time.perf_counter()
        result = {"status": "tool_error"}
        try:
            result = fn()
            return {"status": "ok", **result}
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            result = {"status": "tool_error", "detail": str(exc)[:2000]}
            return result
        finally:
            with (files.root.parent / "discovery-calls.jsonl").open("a") as stream:
                stream.write(json.dumps({"tool": name, "latency_s": time.perf_counter()-tic,
                                         "status": result.get("status", "ok")}) + "\n")

    def source():
        return MathlibSource(os.environ["ARIA_MATHLIB_ROOT"], os.environ["ARIA_MATHLIB_REVISION"])

    @server.tool()
    def search_mathlib(query: str, max_results: int = 20) -> dict:
        """Search literal text in the pinned Mathlib source; returns modules and lines."""
        return logged("search_mathlib", lambda: source().search(query, max_results))

    @server.tool()
    def read_mathlib_source(module: str, start_line: int, end_line: int) -> dict:
        """Read up to 100 lines of a Mathlib module."""
        return logged("read_mathlib_source", lambda: source().read(module, start_line, end_line))

    @server.tool()
    def check_declaration(name: str) -> dict:
        """Ask Lean for the type of a qualified declaration."""
        return logged("check_declaration", lambda: verify_lean_code(declaration_code(name)))

    @server.tool()
    def submit_solution() -> dict:
        """Validate and freeze the exact solution.lean bytes using the trusted grader."""
        tic = time.perf_counter()
        result = {"status": "infrastructure_error"}
        try:
            result = store.submit(files.read("solution.lean"), os.environ["ARIA_TASK_ID"],
                                  os.environ["ARIA_GRADER_CONFIG"], os.environ["ARIA_SUBMISSION_VERIFIER"],
                                  tool_timeout_s())
            return result
        except (OSError, ValueError) as exc:
            result = {"status": "infrastructure_error", "detail": str(exc)[:2000]}
            return result
        finally:
            with (files.root.parent / "submission-calls.jsonl").open("a") as stream:
                stream.write(json.dumps({"tool": "submit_solution", "latency_s": time.perf_counter()-tic,
                                         "status": result["status"]}) + "\n")


def main() -> None:
    # Import lazily: the rest of this repository works without the optional MCP extra.
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("aria-lean")

    @server.tool()
    def verify_lean(code: str) -> dict[str, Any]:
        """Compile a proposed Lean 4 proof through Kimina and return diagnostics.

        Input must include imports and a complete candidate source. A successful
        compilation response is only feedback, never an official benchmark grade.
        """
        return verify_lean_code(code, call_log=verifier_call_log())

    if os.getenv("ARIA_AGENT_MODE") in ("file-edit-v1", "file-edit-v2"):
        workspace = os.environ["ARIA_TASK_WORKSPACE"]
        log = verifier_call_log()
        if not workspace or not log:
            raise ValueError("File tools require an attempt workspace and verifier log")
        files = WorkspaceFiles(Path(workspace))
        client = incremental_client()
        register_file_tools(server, files, log, client=client)
        if os.getenv("ARIA_AGENT_MODE") == "file-edit-v2":
            register_trusted_tools(server, files)
    else:
        client = None

    try:
        server.run(transport="stdio")
    finally:
        if client is not None:
            client.close()  # kill this attempt's REPL; idle eviction covers a hard kill


if __name__ == "__main__":
    main()
