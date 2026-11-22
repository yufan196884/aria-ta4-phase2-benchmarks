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
    """Reuse one SDK runtime for multiple independent, persisted task sessions."""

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
    ):
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self.provider = provider
        self.model = model
        self.workspace = str(Path(workspace).resolve())
        self.dsh_home = str(Path(dsh_home).resolve())
        self.patch = str(Path(patch).resolve())
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self._runtime: Any = None

    def __enter__(self) -> "DeepSeekHarnessAgent":
        if DeepSeekHarness is None:
            raise RuntimeError("DeepSeek Harness SDK not installed: pip install -e '.[harness]'")
        Path(self.dsh_home).mkdir(parents=True, exist_ok=True)
        self._runtime = DeepSeekHarness(
            provider=self.provider,
            model=self.model,
            max_tokens=self.max_tokens,
            reasoning_effort=self.reasoning_effort,
            cwd=self.workspace,
            dsh_home=self.dsh_home,
            profile="sdk-minimal",
            patches=(self.patch,),
        )
        self._runtime.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._runtime is not None:
            try:
                self._runtime.__exit__(exc_type, exc, tb)
            finally:
                self._runtime = None

    def solve(self, task_id: str, prompt: str) -> HarnessTaskResult:
        if self._runtime is None:
            raise RuntimeError("Use DeepSeekHarnessAgent as a context manager")
        # Every task gets a distinct session. Callers must ensure unique IDs.
        session_id = "aria-putnam-" + task_id
        result = self._runtime.run(prompt, session_id=session_id)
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
