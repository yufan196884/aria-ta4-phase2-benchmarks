"""Run provenance: the resolved identifiers of everything a Run depends on.

Recorded in ``metadata.json`` under ``provenance`` when a Run starts (and in
each resume entry), so cross-hardware and cross-engine comparisons can name
exactly what ran. Every value is either an actual resolved identifier or an
explicit ``{"value": null, "unavailable": "<why>"}``; nothing is guessed.

- ``code``: this repository's commit and whether the checkout was modified.
- ``dataset``: the PutnamBench commit, and the Lean toolchain and Mathlib
  revision its Lean 4 project pins (``lean-toolchain``, ``lake-manifest.json``).
- ``harness``: installed DeepSeek Harness SDK and MCP versions, the harness
  patch hash, the prompt version and hash, the online grader config hash.
- ``serving_engine``: what the engine itself reports: ``GET <root>/version``
  (vLLM) and the served model's root and ``max_model_len`` from ``/v1/models``.
- ``deployment``: the run config's ``deployment_manifest`` (image digests,
  serving arguments, model revision, Verifier images; see
  ``deploy/<platform>/pins.yaml``) verbatim, with its SHA-256. The runner cannot see
  another Platform's image digests, so these are the declared pins.

Nothing here talks to a Platform; the engine is queried over its HTTP API.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Callable, Optional
import urllib.parse
import urllib.request

import yaml

QUERY_TIMEOUT_S = 10.0
REPO_ROOT = Path(__file__).resolve().parents[3]

Fetch = Callable[[str, float], str]


def unavailable(reason: str) -> dict[str, Any]:
    return {"value": None, "unavailable": reason}


def _http_get(url: str, timeout: float = QUERY_TIMEOUT_S) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def _git(root: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True, timeout=30)
    return out.stdout.strip()


def code_provenance(root: Path = REPO_ROOT) -> dict[str, Any]:
    try:
        commit = _git(root, "rev-parse", "HEAD")
        dirty = bool(_git(root, "status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.SubprocessError) as exc:
        return {"commit": unavailable(f"not a git checkout: {exc}")}
    return {"commit": commit, "modified": dirty}


def dataset_provenance(putnambench_root: Path, putnambench_commit: Optional[str]) -> dict[str, Any]:
    lean_dir = Path(putnambench_root) / "lean4"
    out: dict[str, Any] = {"putnambench_commit": putnambench_commit or unavailable("not determined")}
    try:
        out["lean_toolchain"] = (lean_dir / "lean-toolchain").read_text(encoding="utf-8").strip()
    except OSError as exc:
        out["lean_toolchain"] = unavailable(str(exc))
    try:
        manifest = json.loads((lean_dir / "lake-manifest.json").read_text(encoding="utf-8"))
        mathlib = next(p for p in manifest.get("packages", []) if p.get("name") == "mathlib")
        out["mathlib"] = {"rev": mathlib.get("rev"), "input_rev": mathlib.get("inputRev")}
    except (OSError, ValueError, StopIteration) as exc:
        out["mathlib"] = unavailable(f"lake-manifest.json: {exc!r}")
    return out


def package_version(name: str) -> Any:
    try:
        from importlib.metadata import PackageNotFoundError, version
        return version(name)
    except PackageNotFoundError:
        return unavailable(f"{name} not installed")


def engine_root(llm_base_url: str) -> str:
    """``http://host:port`` of an OpenAI-compatible base URL (``.../v1``)."""
    parts = urllib.parse.urlsplit(llm_base_url)
    return f"{parts.scheme}://{parts.netloc}"


def engine_provenance(llm_base_url: str, model: str, fetch: Fetch = _http_get) -> dict[str, Any]:
    """What the serving engine reports about itself; unavailable values say why."""
    out: dict[str, Any] = {}
    try:
        reply = json.loads(fetch(engine_root(llm_base_url) + "/version", QUERY_TIMEOUT_S))
        out["version"] = reply.get("version") if isinstance(reply, dict) and reply.get("version") \
            else unavailable("/version has no version field")
    except Exception as exc:  # any failure is recorded, never fatal
        out["version"] = unavailable(f"GET /version failed: {type(exc).__name__}: {exc}")
    try:
        reply = json.loads(fetch(llm_base_url.rstrip("/") + "/models", QUERY_TIMEOUT_S))
        entries = reply.get("data") if isinstance(reply, dict) else None
        entry = next((m for m in entries or [] if isinstance(m, dict) and m.get("id") == model), None)
        if entry is None:
            out["served_model"] = unavailable(f"model {model!r} not listed by /models")
        else:
            out["served_model"] = {k: entry.get(k) for k in ("id", "root", "max_model_len", "owned_by")}
    except Exception as exc:
        out["served_model"] = unavailable(f"GET /models failed: {type(exc).__name__}: {exc}")
    return out


def deployment_provenance(manifest_path: Optional[str]) -> dict[str, Any]:
    if not manifest_path:
        return unavailable("run config has no deployment_manifest; image digests and model revision not recorded")
    path = Path(manifest_path)
    try:
        data = path.read_bytes()
        manifest = yaml.safe_load(data)
    except (OSError, yaml.YAMLError) as exc:
        return unavailable(f"cannot read deployment manifest {manifest_path}: {exc}")
    return {"path": str(manifest_path), "sha256": hashlib.sha256(data).hexdigest(), "manifest": manifest}


def collect(config: Any, *, putnambench_commit: Optional[str], prompt_version: str, prompt_sha256: str,
            harness_patch_sha256: str, online_grader_sha256: Optional[str],
            fetch: Fetch = _http_get) -> dict[str, Any]:
    """The ``provenance`` section of ``metadata.json`` for ``config`` (a RunConfig)."""
    return {
        "code": code_provenance(),
        "dataset": dataset_provenance(Path(config.putnambench_root), putnambench_commit),
        "harness": {
            "sdk": package_version("deepseek-harness-sdk"),
            "mcp": package_version("mcp"),
            "patch_sha256": harness_patch_sha256,
            "prompt_version": prompt_version,
            "prompt_sha256": prompt_sha256,
            "online_grader_sha256": online_grader_sha256,
        },
        "verifier": {
            "url": config.verifier_url,
            "mathlib_revision": config.mathlib_revision or unavailable("run config mathlib_revision not set"),
        },
        "serving_engine": {"name": config.engine, "label_version": config.engine_version,
                           **engine_provenance(config.llm_base_url, config.model, fetch)},
        "deployment": deployment_provenance(config.deployment_manifest),
    }


def observed_engine_version(provenance: Optional[dict[str, Any]]) -> Optional[str]:
    """The engine-reported version string in a ``provenance`` section, if any."""
    version = ((provenance or {}).get("serving_engine") or {}).get("version")
    return version if isinstance(version, str) else None
