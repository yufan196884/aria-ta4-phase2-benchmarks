"""Optional DeepSeek Harness backend, independent of model serving and scoring."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from deepseek_harness import DeepSeekHarness  # optional dependency: pip install -e '.[harness]'
except ImportError:  # pragma: no cover - exercised only without the SDK
    DeepSeekHarness = None


@dataclass(frozen=True)
class HarnessTaskResult:
    task_id: str
    final_response: str
    finish_reason: str
    session_id: str
    event_count: int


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
    ):
        """``env`` is added to the runtime subprocess's environment (on top of the caller's)."""
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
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
        # No verified SDK continuation callback is assumed. The trusted record,
        # not the model's final text, determines success in file-edit-v2.
        raw_reason = getattr(result, "finish_reason", None)
        reason = str(raw_reason) if raw_reason is not None else "unknown"
        events = getattr(result, "events", None)
        return HarnessTaskResult(
            task_id=task_id,
            final_response=str(getattr(result, "final_response", "")),
            finish_reason=reason,
            session_id=str(getattr(result, "session_id", session_id)),
            event_count=len(events) if events is not None else 0,
        )
