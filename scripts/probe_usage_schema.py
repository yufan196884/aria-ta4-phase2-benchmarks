"""Live smoke check of the serving engine's usage schema (issue #35).

Sends two streaming chat-completions requests with the same long prompt prefix
(the second should hit the prefix cache) and reports, as JSON, which usage
fields the engine actually returns:

- ``include_usage``: whether a usage chunk arrives at all;
- ``prompt_tokens_details.cached_tokens``: present or not, and its value on the
  repeated request (vLLM needs ``--enable-prompt-tokens-details``);
- ``completion_tokens_details.reasoning_tokens``: present or not;
- ``continuous_usage_stats``: whether usage is repeated on every chunk;
- the engine version from ``GET /version``.

A field the engine does not return is reported with ``"available": false``,
never as zero. Run it against the deployed endpoint before a Run, e.g. through
a port forward::

    python scripts/probe_usage_schema.py --llm-base-url http://localhost:18083/v1 \\
        --model glm-5.3-flash --out usage-schema.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Optional
import urllib.request

from aria_ta4_phase2.runners.provenance import engine_provenance

# Long enough to fill several KV-cache blocks, so the repeat can hit the prefix cache.
PREFIX = "You are checking a serving engine's usage report. " + " ".join(
    f"Reference line {i}: the quick brown fox jumps over the lazy dog." for i in range(200))


def stream_usage(base_url: str, model: str, *, continuous: bool, timeout: float,
                 max_tokens: int, thinking: Optional[bool]) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0,
        "messages": [{"role": "system", "content": PREFIX}, {"role": "user", "content": "Reply with OK."}],
        "stream_options": {"include_usage": True, **({"continuous_usage_stats": True} if continuous else {})},
    }
    if thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": thinking}
    request = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    usages: list[dict[str, Any]] = []
    chunks_with_choices = chunks_with_usage_and_choices = 0
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == b"[DONE]":
                continue
            chunk = json.loads(payload)
            if chunk.get("choices"):
                chunks_with_choices += 1
                if isinstance(chunk.get("usage"), dict):
                    chunks_with_usage_and_choices += 1
            if isinstance(chunk.get("usage"), dict):
                usages.append(chunk["usage"])
    return {"final_usage": usages[-1] if usages else None, "usage_chunks": len(usages),
            "chunks_with_choices": chunks_with_choices,
            "chunks_with_usage_and_choices": chunks_with_usage_and_choices}


def _field(usage: Optional[dict[str, Any]], section: str, key: str) -> dict[str, Any]:
    details = (usage or {}).get(section)
    if isinstance(details, dict) and details.get(key) is not None:
        return {"available": True, "value": details[key]}
    return {"available": False, "value": None}


def probe(base_url: str, model: str, *, timeout: float = 120.0, max_tokens: int = 64,
          thinking: Optional[bool] = False) -> dict[str, Any]:
    first = stream_usage(base_url, model, continuous=False, timeout=timeout, max_tokens=max_tokens,
                         thinking=thinking)
    repeat = stream_usage(base_url, model, continuous=True, timeout=timeout, max_tokens=max_tokens,
                          thinking=thinking)
    usage, repeat_usage = first["final_usage"], repeat["final_usage"]
    cached_repeat = _field(repeat_usage, "prompt_tokens_details", "cached_tokens")
    return {
        "llm_base_url": base_url,
        "model": model,
        "engine": engine_provenance(base_url, model),
        "include_usage": {"available": usage is not None, "final_usage": usage},
        "cached_tokens": {
            "first_request": _field(usage, "prompt_tokens_details", "cached_tokens"),
            "repeated_prefix": cached_repeat,
            "prefix_cache_hit_observed": bool(cached_repeat["available"] and cached_repeat["value"]),
        },
        "reasoning_tokens": _field(usage, "completion_tokens_details", "reasoning_tokens"),
        "continuous_usage_stats": {
            "available": repeat["chunks_with_usage_and_choices"] > 0,
            "usage_chunks": repeat["usage_chunks"],
            "chunks_with_choices": repeat["chunks_with_choices"],
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm-base-url", required=True, help="OpenAI-compatible endpoint, e.g. http://host:8000/v1")
    parser.add_argument("--model", required=True, help="Served model ID")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--thinking", choices=("on", "off", "unset"), default="off",
                        help="GLM enable_thinking chat-template kwarg (default off: a short reply)")
    parser.add_argument("--out", type=Path, help="Write the JSON report here (default: stdout)")
    args = parser.parse_args(argv)
    thinking = {"on": True, "off": False, "unset": None}[args.thinking]
    report = probe(args.llm_base_url, args.model, timeout=args.timeout, max_tokens=args.max_tokens,
                   thinking=thinking)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
