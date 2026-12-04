"""Minimal HTTP adapter for the Kimina Lean Server verification endpoint.

The response is intentionally returned without interpreting proof success; callers
must check full diagnostics, soundness, and benchmark-statement integrity.
"""
from __future__ import annotations

from http.client import HTTPException
import json
import os
import urllib.error
import urllib.request
from typing import Any


class LeanServerError(RuntimeError):
    """Verification service unavailable, timed out, or returned invalid JSON."""

    error_type = "infrastructure_error"
    raw: Any = None


class LeanPoolUnavailable(LeanServerError):
    error_type = "pool_unavailable"


class LeanServerTimeout(LeanServerError):
    """The verification request did not finish within the client timeout."""

    error_type = "http_timeout"


class KiminaLeanClient:
    def __init__(self, url: str | None = None, timeout: float = 180, http_timeout: float | None = None,
                 *, debug_infotree: bool = False):
        """``timeout`` is Kimina's compile limit; the HTTP wait is ``http_timeout`` (default: the same)."""
        self.url = (url or os.environ.get("LEAN_SERVER_URL", "http://127.0.0.1:8000")).rstrip("/")
        self.response_bytes: int | None = None
        self.debug_infotree = debug_infotree
        self.timeout = timeout
        self.http_timeout = http_timeout if http_timeout is not None else timeout

    def verify(self, code: str, custom_id: str = "candidate") -> dict[str, Any]:
        self.response_bytes = None
        payload = {
            "codes": [{"custom_id": custom_id, "proof": code}],
            # Kimina's own per-request limit, so Lean stops compiling when we stop waiting.
            "timeout": max(1, int(self.timeout)),
        }
        if self.debug_infotree:
            payload["infotree_type"] = "original"
        req = urllib.request.Request(
            self.url + "/verify",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.http_timeout) as response:
                body = response.read()
                self.response_bytes = len(body)
                parsed = json.loads(body)
        except TimeoutError as exc:
            raise LeanServerTimeout(f"Lean verifier timed out after {self.http_timeout:g} s") from exc
        except urllib.error.HTTPError as exc:
            with exc:
                body = exc.read().decode("utf-8", errors="replace")
            kind = LeanPoolUnavailable if exc.code == 429 and "No available REPLs" in body else LeanServerError
            error = kind(f"Lean verifier HTTP {exc.code}: {body[:2000]}")
            error.raw = {"http_status": exc.code, "body": body}
            raise error from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise LeanServerTimeout(f"Lean verifier timed out after {self.http_timeout:g} s") from exc
            raise LeanServerError(f"Lean verifier request failed: {exc}") from exc
        except HTTPException as exc:
            raise LeanServerError(f"Invalid HTTP response from Lean verifier: {exc}") from exc
        except ValueError as exc:
            error = LeanServerError(f"Invalid Lean verifier JSON: {exc}")
            error.raw = body.decode("utf-8", errors="replace")
            raise error from exc
        if not isinstance(parsed, dict):
            error = LeanServerError("Unexpected Lean verifier response; expected JSON object")
            error.raw = parsed
            raise error
        return parsed


def _post_json(url: str, payload: dict[str, Any] | None, timeout: float, method: str = "POST") -> tuple[int, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.status, json.loads(response.read() or b"null")
    except urllib.error.HTTPError as exc:
        with exc:
            body = exc.read().decode("utf-8", errors="replace")
        return exc.code, body
    except TimeoutError as exc:
        raise LeanServerTimeout(f"Lean verifier timed out after {timeout:g} s") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise LeanServerTimeout(f"Lean verifier timed out after {timeout:g} s") from exc
        raise LeanServerError(f"Lean verifier request failed: {exc}") from exc
    except (HTTPException, ValueError) as exc:
        raise LeanServerError(f"Invalid response from Lean verifier: {exc}") from exc


class IncrementalLeanClient:
    """Task-scoped client for ``incremental_lean_server``, same ``verify`` contract as Kimina.

    The session is opened on first use and closed by ``close()``. A session the
    server no longer knows (evicted, server restarted) is replaced once, which is a
    clean full check. When the incremental service is unavailable and a
    ``fallback`` client is given, the call goes to that stateless verifier instead;
    the response's ``verifier_stats.fallback`` records it. Lean timeouts are
    returned as results, never retried.
    """

    def __init__(self, url: str, timeout: float = 120, http_timeout: float | None = None,
                 fallback: KiminaLeanClient | None = None):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.http_timeout = http_timeout if http_timeout is not None else timeout + 30
        self.fallback = fallback
        self.session_id: str | None = None
        self.response_bytes: int | None = None

    def _open(self) -> str:
        status, body = _post_json(self.url + "/sessions", {}, 30)
        if status == 429:
            error = LeanPoolUnavailable(f"Lean verifier HTTP 429: {body}")
            error.raw = {"http_status": status, "body": body}
            raise error
        if status != 201 or not isinstance(body, dict) or not body.get("session_id"):
            raise LeanServerError(f"Could not open incremental Lean session: HTTP {status}: {str(body)[:500]}")
        self.session_id = body["session_id"]
        return self.session_id

    def _verify_incremental(self, code: str, custom_id: str) -> dict[str, Any]:
        payload = {"code": code, "custom_id": custom_id, "timeout": max(1, int(self.timeout))}
        for attempt in range(2):
            session = self.session_id or self._open()
            status, body = _post_json(f"{self.url}/sessions/{session}/verify", payload, self.http_timeout)
            if status == 404 and attempt == 0:
                self.session_id = None  # evicted: a new session is a clean full check
                continue
            if status != 200 or not isinstance(body, dict):
                error = LeanServerError(f"Lean verifier HTTP {status}: {str(body)[:2000]}")
                error.raw = {"http_status": status, "body": body}
                raise error
            self.response_bytes = len(json.dumps(body))
            return body
        raise LeanServerError("Incremental Lean session lost twice")

    def verify(self, code: str, custom_id: str = "candidate") -> dict[str, Any]:
        self.response_bytes = None
        try:
            return self._verify_incremental(code, custom_id)
        except LeanServerTimeout:
            raise
        except LeanServerError as exc:
            if self.fallback is None:
                raise
            raw = self.fallback.verify(code, custom_id)
            self.response_bytes = self.fallback.response_bytes
            for entry in raw.get("results") or []:
                if isinstance(entry, dict):
                    stats = entry.get("verifier_stats") if isinstance(entry.get("verifier_stats"), dict) else {}
                    entry["verifier_stats"] = {**stats, "fallback": f"stateless: {str(exc)[:200]}"}
            return raw

    def close(self) -> None:
        if self.session_id is None:
            return
        session, self.session_id = self.session_id, None
        try:
            _post_json(f"{self.url}/sessions/{session}", None, 10, method="DELETE")
        except LeanServerError:
            pass  # the server's idle eviction reclaims it
