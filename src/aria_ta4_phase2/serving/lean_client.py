"""Minimal HTTP adapter for the Kimina Lean Server verification endpoint.

The response is intentionally returned without interpreting proof success; callers
must check full diagnostics, soundness, and benchmark-statement integrity.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


class LeanServerError(RuntimeError):
    """Verification service unavailable, timed out, or returned invalid JSON."""


class LeanServerTimeout(LeanServerError):
    """The verification request did not finish within the client timeout."""


class KiminaLeanClient:
    def __init__(self, url: str | None = None, timeout: float = 180, http_timeout: float | None = None):
        """``timeout`` is Kimina's compile limit; the HTTP wait is ``http_timeout`` (default: the same)."""
        self.url = (url or os.environ.get("LEAN_SERVER_URL", "http://127.0.0.1:8000")).rstrip("/")
        self.timeout = timeout
        self.http_timeout = http_timeout if http_timeout is not None else timeout

    def verify(self, code: str, custom_id: str = "candidate") -> dict[str, Any]:
        payload = {
            "codes": [{"custom_id": custom_id, "proof": code}],
            "infotree_type": "original",
            # Kimina's own per-request limit, so Lean stops compiling when we stop waiting.
            "timeout": max(1, int(self.timeout)),
        }
        req = urllib.request.Request(
            self.url + "/verify",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.http_timeout) as response:
                parsed = json.load(response)
        except TimeoutError as exc:
            raise LeanServerTimeout(f"Lean verifier timed out after {self.http_timeout:g} s") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise LeanServerTimeout(f"Lean verifier timed out after {self.http_timeout:g} s") from exc
            raise LeanServerError(f"Lean verifier request failed: {exc}") from exc
        except ValueError as exc:
            raise LeanServerError(f"Lean verifier request failed: {exc}") from exc
        if not isinstance(parsed, dict):
            raise LeanServerError("Unexpected Lean verifier response; expected JSON object")
        return parsed
