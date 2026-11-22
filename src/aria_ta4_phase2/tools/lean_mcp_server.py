"""MCP stdio bridge to the existing Kimina Lean HTTP verification server.

This is an interactive feedback tool, NOT an authoritative PutnamBench grader.
Only a trusted controller may decide whether the original theorem was proved.
"""
from __future__ import annotations

import os
import re
from typing import Any

from aria_ta4_phase2.serving.lean_client import KiminaLeanClient, LeanServerError, LeanServerTimeout

MAX_CODE_CHARS = int(os.getenv("LEAN_TOOL_MAX_CODE_CHARS", "100000"))
DEFAULT_TIMEOUT_S = 60.0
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
    if entry.get("error"):
        return {"status": "tool_error", "detail": str(entry["error"])[:MAX_DIAGNOSTIC_CHARS]}
    data = entry.get("response")
    if not isinstance(data, dict):
        return {"status": "protocol_error", "detail": str(entry)[:MAX_DIAGNOSTIC_CHARS]}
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
        "lean_time_s": data.get("time"),
        "note": (
            "Diagnostic feedback only; no_reported_errors is NOT a verified PutnamBench pass. "
            "The trusted grader must fix the original theorem and reject unauthorized axioms."
        ),
    }


def tool_timeout_s() -> float:
    """The verify_lean timeout the runner passes in LEAN_TOOL_TIMEOUT_S (default 60 s)."""
    value = float(os.getenv("LEAN_TOOL_TIMEOUT_S", str(DEFAULT_TIMEOUT_S)))
    if value <= 0:
        raise ValueError("LEAN_TOOL_TIMEOUT_S must be positive")
    return value


def verify_lean_code(code: str, client: KiminaLeanClient | None = None) -> dict[str, Any]:
    if not isinstance(code, str) or not code.strip():
        return {"status": "invalid_input", "detail": "Lean source must be nonempty"}
    if len(code) > MAX_CODE_CHARS:
        return {"status": "invalid_input", "detail": f"Lean source exceeds {MAX_CODE_CHARS} characters"}
    try:
        result = (client or KiminaLeanClient(timeout=tool_timeout_s())).verify(code)
    except LeanServerTimeout as exc:
        # A timeout is an ordinary tool error: the agent sees it and the Task continues.
        return {"status": "tool_error", "error_type": "timeout", "detail": str(exc)[:MAX_DIAGNOSTIC_CHARS]}
    except (LeanServerError, OSError) as exc:
        return {"status": "tool_error", "detail": str(exc)[:MAX_DIAGNOSTIC_CHARS]}
    return inspect_verification(code, result)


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
        return verify_lean_code(code)

    server.run(transport="stdio")


if __name__ == "__main__":
    main()
