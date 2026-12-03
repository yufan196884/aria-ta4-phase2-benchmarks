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
