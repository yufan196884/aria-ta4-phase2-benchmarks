"""Controller-owned artifacts, outside the model's tool workspace."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

try:
    from fcntl import LOCK_EX, flock
except ImportError:  # Windows local files use a single append write.
    flock = None


def write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(f".{uuid4().hex}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def begin_call(log: Path, code: str, call_id: str, started: datetime) -> dict:
    attempt = os.getenv("ARIA_ATTEMPT_ID") or uuid4().hex
    root = log.parent / "verifier-artifacts" / attempt
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    # mkdir reserves the index even if two calls start simultaneously.
    index = 1 + max((int(p.name) for p in root.iterdir() if p.name.isdecimal()), default=0)
    while True:
        directory = root / str(index)
        try:
            directory.mkdir(mode=0o700)
            break
        except FileExistsError:
            index += 1
    source = code.encode("utf-8")
    (directory / "candidate.lean").write_bytes(source)
    relative = directory.relative_to(log.parent)
    record = dict(call_id=call_id, attempt_id=attempt, task_id=os.getenv("ARIA_TASK_ID"),
                  call_index=index, started_at=started.isoformat(), ended_at=None,
                  latency_s=None, status="in_progress", error_type=None,
                  code_chars=len(code), code_lines=len(code.splitlines()),
                  code_sha256=hashlib.sha256(source).hexdigest(),
                  source_path=str(relative / "candidate.lean"),
                  diagnostic_path=str(relative / "diagnostic.json"),
                  raw_path=None, queue_time_s=None, header_time_s=None, lean_time_s=None,
                  serialization_time_s=None, repl_id=None, repl_reused=None)
    slot = os.getenv("ARIA_TASK_SLOT", "")
    if slot.isdigit():
        record["slot"] = int(slot)
    write_json(directory / "diagnostic.json", record)
    return record


def finish_call(log: Path, record: dict, result: dict, raw: Any, elapsed: float) -> None:
    path = log.parent / record["diagnostic_path"]
    if raw is not None:
        raw_path = path.with_name("response.json")
        write_json(raw_path, raw)
        record["raw_path"] = str(raw_path.relative_to(log.parent))
    record.update(ended_at=datetime.now(timezone.utc).isoformat(), latency_s=elapsed,
                  status=result["status"], error_type=result.get("error_type"))
    for key in ("lean_time_s", "queue_time_s", "header_time_s", "repl_id", "repl_reused"):
        if key in result:
            record[key] = result[key]
    stats = _entry_stats(raw)
    if stats.get("backend") or stats.get("fallback"):
        # Additive fields, only for the optional incremental backend (stateless Kimina rows are unchanged).
        record.update(verifier_backend=stats.get("backend"), verifier_fallback=stats.get("fallback"),
                      restart_reason=stats.get("restart_reason"), cpu_s=stats.get("cpu_s"),
                      rss_bytes=stats.get("rss_bytes"))
    write_json(path, {**record, "diagnostics": result})
    # Emit a single O_APPEND write per summary, including across slot processes.
    with log.open("ab", buffering=0) as stream:
        if flock is not None:
            flock(stream, LOCK_EX)
        stream.write((json.dumps(record) + "\n").encode())


def _entry_stats(raw: Any) -> dict:
    results = raw.get("results") if isinstance(raw, dict) else None
    entry = results[0] if isinstance(results, list) and results and isinstance(results[0], dict) else {}
    stats = entry.get("verifier_stats")
    return stats if isinstance(stats, dict) else {}


def close_interrupted_calls(log: Path, attempt: str) -> None:
    """Called after the attempt's MCP subprocess has exited (e.g. Task budget abort)."""
    for path in (log.parent / "verifier-artifacts" / attempt).glob("*/diagnostic.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["status"] == "in_progress":
            elapsed = datetime.now(timezone.utc) - datetime.fromisoformat(record["started_at"])
            finish_call(log, record, {"status": "tool_error", "error_type": "interrupted"},
                        None, elapsed.total_seconds())
