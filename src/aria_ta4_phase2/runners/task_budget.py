"""Task budget: run one Task under the wall-clock cap and give it exactly one status.

The clock starts when the Task's agent session starts and covers model time,
tool wait (Verifier calls) and compaction. Grading is not part of it. When the
cap is hit the session is stopped at once through ``abort``; the agent gets no
extra "submit now" turn, so the Task cannot be Solved.

Statuses:

- ``completed``: the agent finished on its own.
- ``wall_clock_exhausted``: the wall-clock cap stopped the Task.
- ``error``: an infrastructure failure (serving-engine 5xx, Harness crash,
  unreachable Verifier, ...), not a model failure. ``error_type`` and
  ``error`` say what went wrong.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import threading
import time
from typing import Any, Callable, Generic, Optional, TypeVar

COMPLETED = "completed"
WALL_CLOCK_EXHAUSTED = "wall_clock_exhausted"
ERROR = "error"
TASK_STATUSES = (COMPLETED, WALL_CLOCK_EXHAUSTED, ERROR)

# After an abort, how long to wait for the stopped session to unwind before moving on.
ABORT_GRACE_S = 30.0
_MAX_ERROR_CHARS = 2000

T = TypeVar("T")


@dataclass(frozen=True)
class TaskOutcome(Generic[T]):
    status: str
    started_at: datetime
    ended_at: datetime
    wall_time_s: float
    result: Optional[T] = None
    error_type: Optional[str] = None
    error: Optional[str] = None

    def record_fields(self) -> dict[str, Any]:
        """The fields every per-Task record carries (``result`` is added by the caller)."""
        fields: dict[str, Any] = {
            "status": self.status,
            "started_at": self.started_at.isoformat(),
            "ended_at": self.ended_at.isoformat(),
            "wall_time_s": self.wall_time_s,
        }
        if self.status == ERROR:
            fields["error_type"] = self.error_type
            fields["error"] = self.error
        return fields


def run_with_wall_clock_cap(
    solve: Callable[[], T],
    abort: Callable[[], None],
    cap_s: float,
    *,
    abort_grace_s: float = ABORT_GRACE_S,
) -> TaskOutcome[T]:
    """Run ``solve`` and return its outcome; call ``abort`` if it outlives ``cap_s``.

    ``solve`` runs in a worker thread so the cap holds however long a model
    request or tool call blocks. ``abort`` must stop the session and make
    ``solve`` return or raise soon. An exception from ``solve`` before the cap is
    an infrastructure failure, so the Task is ``error``. Exceptions raised by
    ``solve`` or ``abort`` after the cap are ignored: the Task is
    ``wall_clock_exhausted``.
    """
    if cap_s <= 0:
        raise ValueError("cap_s must be positive")
    box: dict[str, Any] = {}

    def worker() -> None:
        try:
            box["result"] = solve()
        except BaseException as exc:  # reported to the caller, never lost in the thread
            box["exc"] = exc

    started_at = datetime.now(timezone.utc)
    tic = time.perf_counter()
    thread = threading.Thread(target=worker, name="task-solve", daemon=True)
    thread.start()
    thread.join(cap_s)

    if thread.is_alive():
        try:
            abort()
        except Exception:
            pass  # the Task is over either way; the caller restarts the agent
        thread.join(abort_grace_s)
        return _outcome(WALL_CLOCK_EXHAUSTED, started_at, tic)

    if "exc" in box:
        exc = box["exc"]
        return _outcome(ERROR, started_at, tic, error_type=type(exc).__name__,
                        error=str(exc)[:_MAX_ERROR_CHARS])
    return _outcome(COMPLETED, started_at, tic, result=box.get("result"))


def error_outcome(exc: BaseException, started_at: datetime, tic: float) -> TaskOutcome[Any]:
    """An ``error`` outcome for a failure outside the session, e.g. a runtime that will not start."""
    return _outcome(ERROR, started_at, tic, error_type=type(exc).__name__, error=str(exc)[:_MAX_ERROR_CHARS])


def _outcome(status: str, started_at: datetime, tic: float, **kwargs: Any) -> TaskOutcome[Any]:
    wall_time_s = time.perf_counter() - tic
    return TaskOutcome(status=status, started_at=started_at, ended_at=datetime.now(timezone.utc),
                       wall_time_s=wall_time_s, **kwargs)
