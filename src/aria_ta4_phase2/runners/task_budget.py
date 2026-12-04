"""Task budget: run one Task under the wall-clock cap and the optional token cap,
and give it exactly one status.

The clock starts when the Task's agent session starts and covers model time,
tool wait (Verifier calls) and compaction. Grading is not part of it. The token
cap counts generated tokens (reasoning and visible output) of all the Task's
model requests, compaction requests included; the recording proxy counts them
and signals when the cap is reached. When either cap is hit the session is
stopped at once through ``abort``; the agent gets no extra "submit now" turn,
so the Task cannot be Solved.

Statuses:

- ``completed``: the agent finished on its own.
- ``wall_clock_exhausted``: the wall-clock cap stopped the Task.
- ``token_cap_exhausted``: the Task's generated tokens reached the token cap.
- ``context_exhausted``: the Harness ended the session because the history no
  longer fit the context window (runtime error ``CONTEXT_WINDOW_EXCEEDED``).
  A model/harness limitation, not an infrastructure failure, so never retried.
  Set by the runner from the Harness result, not by :func:`run_with_task_budget`.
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
TOKEN_CAP_EXHAUSTED = "token_cap_exhausted"
CONTEXT_EXHAUSTED = "context_exhausted"
ERROR = "error"
TASK_STATUSES = (COMPLETED, WALL_CLOCK_EXHAUSTED, TOKEN_CAP_EXHAUSTED, CONTEXT_EXHAUSTED, ERROR)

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


class TokenCapSignal:
    """Set through ``reach`` by the token counter (the recording proxy) when a
    Task's generated tokens reach the token cap; wakes ``run_with_task_budget`` at once."""

    def __init__(self) -> None:
        self.reached_at = None
        self._reached = threading.Event()
        self._wake = threading.Event()

    def reach(self) -> None:
        if self.reached_at is None:
            self.reached_at = time.monotonic()
        self._reached.set()
        self._wake.set()

    @property
    def reached(self) -> bool:
        return self._reached.is_set()


def run_with_task_budget(
    solve: Callable[[], T],
    abort: Callable[[], None],
    cap_s: float,
    *,
    token_cap: Optional[TokenCapSignal] = None,
    abort_grace_s: float = ABORT_GRACE_S,
) -> TaskOutcome[T]:
    """Run ``solve`` and return its outcome; call ``abort`` if it outlives ``cap_s``
    or ``token_cap`` is reached.

    ``solve`` runs in a worker thread so the caps hold however long a model
    request or tool call blocks. ``abort`` must stop the session and make
    ``solve`` return or raise soon. An exception from ``solve`` before a cap is
    an infrastructure failure, so the Task is ``error``. Exceptions raised by
    ``solve`` or ``abort`` after a cap are ignored.

    A Task whose ``token_cap`` is reached is ``token_cap_exhausted`` even if
    ``solve`` also finished: its tokens reached the cap, and the recording
    proxy raises the signal before the Harness receives the end of the request
    that reached it.
    """
    if cap_s <= 0:
        raise ValueError("cap_s must be positive")
    box: dict[str, Any] = {}
    signal = token_cap if token_cap is not None else TokenCapSignal()

    def worker() -> None:
        try:
            box["result"] = solve()
        except BaseException as exc:  # reported to the caller, never lost in the thread
            box["exc"] = exc
        finally:
            signal._wake.set()

    started_at = datetime.now(timezone.utc)
    tic = time.perf_counter()
    thread = threading.Thread(target=worker, name="task-solve", daemon=True)
    thread.start()
    signal._wake.wait(cap_s)  # the session ended, the token cap was reached, or the wall-clock cap
    finished = "result" in box or "exc" in box  # set before the worker wakes us

    if signal.reached:
        if not finished:
            _abort(abort)
            thread.join(abort_grace_s)
        return _outcome(TOKEN_CAP_EXHAUSTED, started_at, tic)

    if not finished:
        _abort(abort)
        thread.join(abort_grace_s)
        return _outcome(WALL_CLOCK_EXHAUSTED, started_at, tic)

    if "exc" in box:
        exc = box["exc"]
        return _outcome(ERROR, started_at, tic, error_type=type(exc).__name__,
                        error=str(exc)[:_MAX_ERROR_CHARS])
    return _outcome(COMPLETED, started_at, tic, result=box.get("result"))


def _abort(abort: Callable[[], None]) -> None:
    try:
        abort()
    except Exception:
        pass  # the Task is over either way; the caller restarts the agent


def error_outcome(exc: BaseException, started_at: datetime, tic: float) -> TaskOutcome[Any]:
    """An ``error`` outcome for a failure outside the session, e.g. a runtime that will not start."""
    return _outcome(ERROR, started_at, tic, error_type=type(exc).__name__, error=str(exc)[:_MAX_ERROR_CHARS])


def _outcome(status: str, started_at: datetime, tic: float, **kwargs: Any) -> TaskOutcome[Any]:
    wall_time_s = time.perf_counter() - tic
    return TaskOutcome(status=status, started_at=started_at, ended_at=datetime.now(timezone.utc),
                       wall_time_s=wall_time_s, **kwargs)
