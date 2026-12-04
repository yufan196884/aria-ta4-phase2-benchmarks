"""Optional incremental Lean verifier: one private REPL session per Task attempt.

Run inside the verifier image (it needs the pinned REPL and Mathlib project)::

    PYTHONPATH=/work/src python3 -m aria_ta4_phase2.serving.incremental_lean_server \
        --port 8002 --max-sessions 4 --max-rss-gb 12 --idle-ttl-s 900

API (JSON; standard library only, so nothing is installed into the image):

* ``POST /sessions`` -> ``{"session_id"}``; ``429 No available REPLs`` when full.
* ``POST /sessions/<id>/verify`` with ``{"code", "custom_id", "timeout"}`` -> the
  Kimina ``/verify`` shape ``{"results": [entry]}``; ``404`` if the session is gone.
* ``DELETE /sessions/<id>``; ``GET /health``.

Session IDs are random and never shared, each session owns its own REPL process,
and closing or evicting a session kills that process, so no elaboration state
crosses Tasks. Checks on one session are serialized. This is interactive
feedback only: grading and trusted submission keep using clean stateless verifiers.
"""
from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from typing import Any, Callable, Optional
from uuid import uuid4

from aria_ta4_phase2.serving.lean_repl import BACKEND_VERSION, IncrementalLeanSession, LeanRepl, repl_factory_from_env


class SessionPool:
    def __init__(self, factory: Callable[[], LeanRepl], *, max_sessions: int, idle_ttl_s: float,
                 max_rss_bytes: Optional[int], max_checks: Optional[int], max_timeout_s: float):
        self.factory = factory
        self.max_sessions = max_sessions
        self.idle_ttl_s = idle_ttl_s
        self.max_rss_bytes = max_rss_bytes
        self.max_checks = max_checks
        self.max_timeout_s = max_timeout_s
        self._lock = threading.Lock()
        self._sessions: dict[str, tuple[IncrementalLeanSession, threading.Lock]] = {}
        self._last_used: dict[str, float] = {}
        self.evicted = 0

    def create(self) -> Optional[str]:
        self.evict_idle()
        with self._lock:
            if len(self._sessions) >= self.max_sessions:
                return None
            session_id = uuid4().hex
            session = IncrementalLeanSession(self.factory, max_rss_bytes=self.max_rss_bytes,
                                             max_checks=self.max_checks)
            self._sessions[session_id] = (session, threading.Lock())
            self._last_used[session_id] = time.monotonic()
            return session_id

    def verify(self, session_id: str, code: str, custom_id: str, timeout: float) -> Optional[dict[str, Any]]:
        with self._lock:
            item = self._sessions.get(session_id)
        if item is None:
            return None
        session, lock = item
        queued = time.monotonic()
        with lock:
            waited = time.monotonic() - queued
            with self._lock:
                if session_id not in self._sessions:
                    return None
            entry = session.check(code, min(timeout, self.max_timeout_s), custom_id=custom_id)
            entry["verifier_stats"]["queue_time_s"] = waited
            with self._lock:
                self._last_used[session_id] = time.monotonic()
        return entry

    def close(self, session_id: str) -> bool:
        with self._lock:
            item = self._sessions.pop(session_id, None)
            self._last_used.pop(session_id, None)
        if item is None:
            return False
        session, lock = item
        with lock:  # wait for a running check; its REPL is then killed
            session.close()
        return True

    def evict_idle(self) -> None:
        now = time.monotonic()
        with self._lock:
            stale = [sid for sid, t in self._last_used.items() if now - t > self.idle_ttl_s]
        for sid in stale:
            if self.close(sid):
                self.evicted += 1

    def close_all(self) -> None:
        with self._lock:
            ids = list(self._sessions)
        for sid in ids:
            self.close(sid)

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {"status": "ok", "backend": BACKEND_VERSION, "sessions": len(self._sessions),
                    "max_sessions": self.max_sessions, "evicted_idle": self.evicted}


def make_handler(pool: SessionPool):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # keep candidate source out of access logs
            pass

        def _send(self, status: int, body: Any) -> None:
            data = (body if isinstance(body, str) else json.dumps(body)).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json" if not isinstance(body, str) else "text/plain")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _parts(self) -> list[str]:
            return [p for p in self.path.split("?")[0].split("/") if p]

        def _body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            data = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(data, dict):
                raise ValueError("JSON object expected")
            return data

        def do_GET(self):
            if self._parts() == ["health"]:
                return self._send(200, pool.health())
            self._send(404, {"detail": "Not found"})

        def do_POST(self):
            parts = self._parts()
            try:
                body = self._body()
            except ValueError as exc:
                return self._send(400, {"detail": str(exc)})
            if parts == ["sessions"]:
                session_id = pool.create()
                if session_id is None:
                    return self._send(429, "No available REPLs: incremental session limit reached")
                return self._send(201, {"session_id": session_id, "backend": BACKEND_VERSION})
            if len(parts) == 3 and parts[0] == "sessions" and parts[2] == "verify":
                code, timeout = body.get("code"), body.get("timeout", 120)
                if not isinstance(code, str) or not isinstance(timeout, (int, float)) or timeout <= 0:
                    return self._send(400, {"detail": "code (string) and positive timeout required"})
                entry = pool.verify(parts[1], code, str(body.get("custom_id", "candidate")), float(timeout))
                if entry is None:
                    return self._send(404, {"detail": "Unknown or evicted session"})
                return self._send(200, {"results": [entry]})
            self._send(404, {"detail": "Not found"})

        def do_DELETE(self):
            parts = self._parts()
            if len(parts) == 2 and parts[0] == "sessions":
                return self._send(200 if pool.close(parts[1]) else 404, {"closed": parts[1]})
            self._send(404, {"detail": "Not found"})

    return Handler


def serve(pool: SessionPool, host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(pool))
    server.daemon_threads = True

    def reaper():
        while True:
            time.sleep(min(60.0, max(1.0, pool.idle_ttl_s / 4)))
            pool.evict_idle()

    threading.Thread(target=reaper, daemon=True).start()
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--max-sessions", type=int, default=1, help="Concurrent Task sessions (one REPL each)")
    parser.add_argument("--idle-ttl-s", type=float, default=900.0, help="Close sessions idle this long")
    parser.add_argument("--max-rss-gb", type=float, default=12.0,
                        help="Restart a session's REPL (dropping checkpoints) above this resident size")
    parser.add_argument("--max-checks", type=int, default=200, help="Restart a session's REPL after this many checks")
    parser.add_argument("--max-timeout-s", type=float, default=600.0, help="Upper bound on a client's timeout")
    args = parser.parse_args()
    pool = SessionPool(repl_factory_from_env(), max_sessions=args.max_sessions, idle_ttl_s=args.idle_ttl_s,
                       max_rss_bytes=int(args.max_rss_gb * 2**30) if args.max_rss_gb else None,
                       max_checks=args.max_checks or None, max_timeout_s=args.max_timeout_s)
    server = serve(pool, args.host, args.port)
    print(json.dumps({"listening": f"{args.host}:{args.port}", **pool.health()}), flush=True)
    try:
        server.serve_forever()
    finally:
        pool.close_all()


if __name__ == "__main__":
    main()
