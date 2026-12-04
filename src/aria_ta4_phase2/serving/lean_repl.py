"""Stdio driver for the pinned Lean REPL, and an optional Task-scoped incremental session.

The REPL is the LeanInteract fork pinned in the verifier image
(``v1.4.0_lean-toolchain-v4.33.1``). Its ``incrementality`` option hands Lean's own
snapshot reuse (``Lean.Language.Lean.processCommands`` with an old snapshot, the
mechanism the Lean language server uses) the closest earlier input. Lean computes
the first changed byte, keeps every command that ends before it, and re-elaborates
the changed command and everything after it. Nothing here splits Lean source into
declarations: the only split is Kimina's import-header split, reproduced exactly so
that the two backends see the same body.

This is interactive feedback only. Grading always uses a clean stateless verifier.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import selectors
import signal
import subprocess
import time
from typing import Any, Callable, Optional
from uuid import uuid4

from aria_ta4_phase2.serving.lean_client import LeanServerError, LeanServerTimeout

BACKEND_VERSION = "incremental-repl-v1"


class ReplCrashed(LeanServerError):
    """The REPL process exited or closed its pipes."""


class ReplTimeout(LeanServerTimeout):
    """The REPL did not answer within the deadline; the process has been killed."""

    error_type = "compile_timeout"


@dataclass(frozen=True)
class SplitSource:
    header: str
    body: str
    header_line_count: int


def split_header(code: str) -> SplitSource:
    """Kimina's ``split_snippet`` (pinned fb2393d): leading import/blank lines vs the rest."""
    lines = code.splitlines()
    i = 0
    while i < len(lines) and (lines[i].strip() == "" or lines[i].strip().startswith("import ")):
        i += 1
    imports, seen, has_mathlib = [], set(), False
    for line in (x.strip() for x in lines[:i]):
        if not line.startswith("import "):
            continue
        if line.startswith("import Mathlib"):
            has_mathlib = True
        elif line not in seen:
            seen.add(line)
            imports.append(line)
    header = "\n".join((["import Mathlib"] if has_mathlib else []) + imports)
    return SplitSource(header=header, body="\n".join(lines[i:]), header_line_count=i)


def shift_lines(response: dict[str, Any], offset: int) -> None:
    """Kimina's ``_apply_header_offset``: report positions in the original file's lines."""
    if offset <= 0:
        return
    for key in ("messages", "sorries"):
        for item in response.get(key) or []:
            for pos_key in ("pos", "endPos"):
                pos = item.get(pos_key)
                if isinstance(pos, dict) and isinstance(pos.get("line"), int):
                    pos["line"] += offset


class LeanRepl:
    """One REPL process; requests are JSON objects separated by a blank line."""

    def __init__(self, argv: list[str], *, cwd: Optional[str] = None,
                 env: Optional[dict[str, str]] = None):
        self.argv = list(argv)
        self.id = uuid4().hex
        self.proc = subprocess.Popen(
            self.argv, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, start_new_session=True)
        self._buffer = b""
        self.requests = 0

    @property
    def alive(self) -> bool:
        return self.proc.poll() is None

    def request(self, payload: dict[str, Any], timeout: float) -> tuple[dict[str, Any], float]:
        """Send one command; returns (parsed response, seconds). Kills the REPL on timeout."""
        if not self.alive:
            raise ReplCrashed(f"Lean REPL exited with {self.proc.returncode}")
        start = time.monotonic()
        try:
            self.proc.stdin.write((json.dumps(payload, ensure_ascii=False) + "\n\n").encode())
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            self.close()
            raise ReplCrashed(f"Lean REPL pipe closed: {exc}") from exc
        raw = self._read_until_blank_line(start + max(0.0, timeout), timeout)
        elapsed = time.monotonic() - start
        self.requests += 1
        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            error = LeanServerError(f"Invalid Lean REPL JSON: {exc}")
            error.raw = raw.decode("utf-8", errors="replace")[:4000]
            raise error from exc
        if not isinstance(parsed, dict):
            raise LeanServerError(f"Unexpected Lean REPL response: {parsed!r:.400}")
        return parsed, elapsed

    def _read_until_blank_line(self, deadline: float, timeout: float) -> bytes:
        fd = self.proc.stdout.fileno()
        with selectors.DefaultSelector() as selector:
            selector.register(fd, selectors.EVENT_READ)
            while True:
                # The REPL ends each response with an empty line; JSON escapes newlines in strings.
                stripped = self._buffer.lstrip(b"\n")
                end = stripped.find(b"\n\n")
                if end >= 0:
                    self._buffer = stripped[end + 2:]
                    return stripped[:end]
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.close()
                    raise ReplTimeout(f"Lean REPL command timed out in {timeout:g} seconds")
                if not selector.select(remaining):
                    continue
                chunk = os.read(fd, 1 << 16)
                if not chunk:
                    code = self.proc.wait(timeout=5)
                    self.close()
                    raise ReplCrashed(f"Lean REPL exited with {code} before answering")
                self._buffer += chunk

    def memory(self) -> dict[str, Optional[int]]:
        """Resident and peak resident bytes of the REPL process (Linux /proc; None elsewhere)."""
        values: dict[str, Optional[int]] = {"rss_bytes": None, "peak_rss_bytes": None}
        try:
            with open(f"/proc/{self.proc.pid}/status", encoding="ascii") as status:
                for line in status:
                    key, _, rest = line.partition(":")
                    if key in ("VmRSS", "VmHWM"):
                        values["rss_bytes" if key == "VmRSS" else "peak_rss_bytes"] = int(rest.split()[0]) * 1024
        except (OSError, ValueError, IndexError):
            pass
        return values

    def cpu_seconds(self) -> Optional[float]:
        """User + system CPU seconds used so far by the REPL process (Linux /proc; None elsewhere)."""
        try:
            with open(f"/proc/{self.proc.pid}/stat", encoding="ascii") as stat:
                fields = stat.read().rsplit(")", 1)[1].split()
            return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
        except (OSError, ValueError, IndexError):
            return None

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                self.proc.kill()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        for stream in (self.proc.stdin, self.proc.stdout):
            try:
                stream.close()
            except OSError:
                pass


def repl_factory_from_env() -> Callable[[], LeanRepl]:
    """REPL launcher configured like the Kimina image: ``LEAN_SERVER_REPL_PATH`` in the Mathlib project.

    ``LEAN_PATH`` is resolved once with ``lake env`` so the REPL is our direct child,
    which makes its memory readable and its process group killable.
    """
    repl = os.environ.get("LEAN_SERVER_REPL_PATH", "/repl/.lake/build/bin/repl")
    project = os.environ.get("LEAN_SERVER_PROJECT_DIR", "/mathlib4")
    lean_path = subprocess.run(["lake", "env", "printenv", "LEAN_PATH"], cwd=project, check=True,
                               capture_output=True, text=True).stdout.strip()
    env = {**os.environ, "LEAN_PATH": lean_path}
    return lambda: LeanRepl([repl], cwd=project, env=env)


class IncrementalLeanSession:
    """One Task attempt's private REPL, reusing Lean snapshots between full-file checks.

    Every check sends the complete current body; Lean decides what it can keep.
    The session restarts (losing all checkpoints) when the header changes, after a
    timeout or crash, or when it exceeds ``max_rss_bytes`` or ``max_checks``. A
    restarted check is a clean full check of that file. ``incremental=False`` gives
    the Kimina-equivalent stateless check on a warm header, for comparisons.
    """

    def __init__(self, factory: Callable[[], LeanRepl], *, incremental: bool = True,
                 max_rss_bytes: Optional[int] = None, max_checks: Optional[int] = None):
        self.factory = factory
        self.incremental = incremental
        self.max_rss_bytes = max_rss_bytes
        self.max_checks = max_checks
        self.repl: Optional[LeanRepl] = None
        self.header: Optional[str] = None
        self.checks_on_repl = 0
        self.restarts = 0
        self._restart_reason: Optional[str] = "new_session"

    def _discard(self, reason: str) -> None:
        if self.repl is not None:
            self.repl.close()
        self.repl, self.header, self.checks_on_repl = None, None, 0
        self._restart_reason = reason

    def close(self) -> None:
        self._discard("closed")

    def check(self, code: str, timeout: float, custom_id: str = "candidate") -> dict[str, Any]:
        """Return a Kimina-shaped ``/verify`` result entry for ``code``."""
        split = split_header(code)
        acquired = time.monotonic()
        deadline = acquired + timeout
        stats: dict[str, Any] = {"backend": BACKEND_VERSION if self.incremental else "stateless-repl",
                                 "queue_time_s": 0.0, "header_time_s": None}
        if self.repl is not None and (split.header != self.header or not self.repl.alive):
            self._discard("header_changed" if self.repl.alive else "repl_exited")
        stats["restart_reason"] = self._restart_reason if self.repl is None else None
        try:
            if self.repl is None:
                self.restarts += self._restart_reason != "new_session"
                self.repl = self.factory()
                header_response, _ = self.repl.request({"cmd": split.header}, timeout)
                stats["header_time_s"] = time.monotonic() - acquired
                if header_response.get("message") or _has_error(header_response) or "env" not in header_response:
                    self._discard("header_failed")
                    return {"custom_id": custom_id, "error": f"Failed to run header on REPL: {header_response}",
                            "time": stats["header_time_s"], "verifier_stats": stats}
                self.header = split.header
            stats["repl_id"], stats["repl_reused"] = self.repl.id, self.checks_on_repl > 0
            payload: dict[str, Any] = {"cmd": split.body, "env": 0}
            if self.incremental:
                payload["incrementality"] = True
            cpu_before = self.repl.cpu_seconds()
            response, elapsed = self.repl.request(payload, max(0.0, deadline - time.monotonic()))
            cpu_after = self.repl.cpu_seconds()
            if cpu_before is not None and cpu_after is not None:
                stats["cpu_s"] = cpu_after - cpu_before
        except ReplTimeout:
            self._discard("timeout")
            return {"custom_id": custom_id, "error": f"Lean REPL command timed out in {timeout:g} seconds",
                    "time": timeout, "verifier_stats": stats}
        except LeanServerError as exc:
            self._discard("crash")
            return {"custom_id": custom_id, "error": f"Lean REPL failed: {exc}",
                    "time": time.monotonic() - acquired, "verifier_stats": stats}
        self.checks_on_repl += 1
        self._restart_reason = None
        shift_lines(response, split.header_line_count)
        response["time"] = elapsed
        stats.update(self.repl.memory(), session_checks=self.checks_on_repl)
        if self.max_rss_bytes and (stats.get("rss_bytes") or 0) > self.max_rss_bytes:
            self._discard("memory_limit")
        elif self.max_checks and self.checks_on_repl >= self.max_checks:
            self._discard("max_checks")
        return {"custom_id": custom_id, "error": None, "time": elapsed, "response": response,
                "verifier_stats": stats}


def _has_error(response: dict[str, Any]) -> bool:
    return any(str(m.get("severity")) == "error" for m in response.get("messages") or [] if isinstance(m, dict))
