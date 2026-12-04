"""Optional DeepSeek Harness backend, independent of model serving and scoring."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

try:
    from deepseek_harness import DeepSeekHarness  # optional dependency: pip install -e '.[harness]'
except ImportError:  # pragma: no cover - exercised only without the SDK
    DeepSeekHarness = None


# Finish reasons the pinned SDK (0.2.3a3) gives when the session ended because a
# model request hit its output limit: it reports "max-tokens" and returns the
# truncated text, without continuing (scripts/diagnose_compaction.py).
MAX_TOKENS_FINISHES = frozenset({"max-tokens", "max_tokens", "length"})
# The turn-end error code the runtime reports when the history no longer fits the
# context window (pi-ai context-overflow detection).
CONTEXT_WINDOW_EXCEEDED = "CONTEXT_WINDOW_EXCEEDED"
# Sent, in the same session, after a max-tokens finish when continuations are enabled.
CONTINUATION_MESSAGE = ("Your previous response was cut off because it reached the output token limit. "
                        "Continue from exactly where you stopped.")


@dataclass(frozen=True)
class HarnessTaskResult:
    task_id: str
    final_response: str
    finish_reason: str
    session_id: str
    event_count: int
    continuations: int = 0  # continuation messages sent after max-tokens finishes
    finish_reasons: tuple[str, ...] = ()  # finish reason of each run in the session, in order
    error_code: Optional[str] = None  # the runtime's turn-end error code, when the session ended in error
    error_message: Optional[str] = None


def turn_end_error(events: Any) -> tuple[Optional[str], Optional[str]]:
    """(code, message) of the last ``turn/end`` event that ended in error, else (None, None)."""
    for event in reversed(list(events or [])):
        if not isinstance(event, dict) or event.get("type") != "turn/end":
            continue
        reason = (event.get("data") or {}).get("reason") or {}
        if reason.get("kind") != "error":
            return None, None
        error = reason.get("error") or {}
        return (str(error["code"]) if error.get("code") else None,
                str(error["message"])[:2000] if error.get("message") else None)
    return None, None


class DeepSeekHarnessAgent:
    """SDK runtime scoped to one task attempt by the benchmark runner."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        workspace: str | Path,
        dsh_home: str | Path,
        patch: str | Path,
        max_tokens: int = 8192,
        reasoning_effort: str | None = None,
        env: dict[str, str] | None = None,
        max_tokens_continuations: int = 0,
    ):
        """``env`` is added to the runtime subprocess's environment (on top of the caller's).

        ``max_tokens_continuations``: after a max-tokens finish, send ``CONTINUATION_MESSAGE``
        in the same session up to this many times (0: return the truncated result as it is).
        """
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if max_tokens_continuations < 0:
            raise ValueError("max_tokens_continuations must be non-negative")
        self.max_tokens_continuations = max_tokens_continuations
        self.provider = provider
        self.model = model
        self.workspace = str(Path(workspace).resolve())
        self.dsh_home = str(Path(dsh_home).resolve())
        self.patch = str(Path(patch).resolve())
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.env = dict(env or {})
        self._runtime: Any = None

    def __enter__(self) -> "DeepSeekHarnessAgent":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def start(self) -> None:
        """Start the SDK runtime if it is not running (idempotent; restarts after ``abort``)."""
        if self._runtime is not None:
            return
        if DeepSeekHarness is None:
            raise RuntimeError("DeepSeek Harness SDK not installed: pip install -e '.[harness]'")
        Path(self.dsh_home).mkdir(parents=True, exist_ok=True)
        runtime = DeepSeekHarness(
            provider=self.provider,
            model=self.model,
            max_tokens=self.max_tokens,
            reasoning_effort=self.reasoning_effort,
            cwd=self.workspace,
            dsh_home=self.dsh_home,
            profile="sdk-minimal",
            patches=(self.patch,),
            env=dict(self.env),
        )
        runtime.__enter__()
        self._runtime = runtime

    def close(self) -> None:
        runtime, self._runtime = self._runtime, None
        if runtime is not None:
            runtime.__exit__(None, None, None)

    def abort(self) -> None:
        """Stop the in-flight session now, from any thread.

        The SDK has no per-session cancel, so this closes the runtime: the
        subprocess (and its MCP tool) is shut down or killed, and a blocked
        ``solve`` raises. Call ``start`` before the next Task.
        """
        self.close()

    def solve(self, task_id: str, prompt: str) -> HarnessTaskResult:
        runtime = self._runtime
        if runtime is None:
            raise RuntimeError("Agent runtime is not running: use it as a context manager or call start()")
        # Every task gets a distinct session. Callers must ensure unique IDs.
        session_id = "aria-putnam-" + task_id
        if self.env.get("ARIA_ATTEMPT_ID"):
            session_id += "-" + self.env["ARIA_ATTEMPT_ID"]
        result = runtime.run(prompt, session_id=session_id)
        reasons = [_reason(result)]
        events = len(getattr(result, "events", None) or [])
        continuations = 0
        # The pinned SDK does not continue after a max-tokens finish; optionally ask it to,
        # in the same session (still inside the caller's Task budget).
        while reasons[-1] in MAX_TOKENS_FINISHES and continuations < self.max_tokens_continuations:
            if self._runtime is None:
                raise RuntimeError("Agent runtime was stopped")
            continuations += 1
            result = runtime.run(CONTINUATION_MESSAGE, session_id=session_id)
            reasons.append(_reason(result))
            events += len(getattr(result, "events", None) or [])
        # No verified SDK continuation callback is assumed. The trusted record,
        # not the model's final text, determines success in file-edit-v2.
        code, message = turn_end_error(getattr(result, "events", None)) if reasons[-1] == "error" else (None, None)
        return HarnessTaskResult(
            task_id=task_id,
            final_response=str(getattr(result, "final_response", "")),
            finish_reason=reasons[-1],
            session_id=str(getattr(result, "session_id", session_id)),
            event_count=events,
            continuations=continuations,
            finish_reasons=tuple(reasons),
            error_code=code,
            error_message=message,
        )


def _reason(result: Any) -> str:
    raw = getattr(result, "finish_reason", None)
    return str(raw) if raw is not None else "unknown"
