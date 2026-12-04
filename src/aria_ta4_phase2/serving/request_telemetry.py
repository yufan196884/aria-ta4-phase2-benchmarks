"""Per-request telemetry: turn one model request seen in transit into a ``detailed-results`` row.

The recording proxy feeds a :class:`RequestObservation` with the request body
and the response (SSE lines or a JSON body) as they pass through, then asks it
for the row. Nothing here does I/O, so it can be tested without a server.

Row fields follow Phase 1 (TEASBench ``detailed-results``)::

    prefill_time_s          = first streamed token - request start
    decode_time_s           = stream end - first streamed token
    tpot_s                  = decode_time_s / output_tokens
    output_throughput_tok_s = output_tokens / decode_time_s

Token counts come from the serving engine's ``usage`` report (vLLM and SGLang
count reasoning tokens in ``completion_tokens``). The timing fields are
``None`` when there was no streamed token (non-streaming or failed request).

Token-accounting provenance (Phase 2 additions; the Phase 1 fields keep their
meaning, so ``output_tokens`` and ``cached_tokens`` stay engine-reported
integers, 0 when the engine reported nothing):

- ``request_outcome``: ``completed`` (the response ended normally),
  ``cancelled`` (the client went away, or the upstream stream broke, after the
  request was sent) or ``failed`` (an HTTP error, or the engine was unreachable).
- ``usage_status``: ``exact`` (the engine's usage report for a completed
  request), ``partial`` (the latest engine usage report of a cancelled request:
  measured, but possibly short of what the engine generated before it stopped),
  ``estimated`` (a cancelled request with no engine usage: generated tokens are
  estimated by counting streamed token-bearing chunks, see
  ``estimated_output_tokens``) or ``missing`` (no usage and nothing to estimate
  from).
- ``cached_tokens_reported``: whether the engine reported
  ``prompt_tokens_details.cached_tokens`` at all. ``cached_tokens: 0`` with
  ``cached_tokens_reported: false`` means *unknown*, not a cache miss; vLLM
  only reports it with ``--enable-prompt-tokens-details``.

Usage chunks are taken as cumulative: with ``continuous_usage_stats`` the
engine repeats usage on every chunk, and only the latest one is kept, so late
or repeated reports are never added twice.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import json
from typing import Any, Optional

AGENT = "agent"
REQUEST_OUTCOMES = ("completed", "cancelled", "failed")
USAGE_STATUSES = ("exact", "partial", "estimated", "missing")
COMPACTION = "compaction"
REQUEST_KINDS = (AGENT, COMPACTION)

# dsh-compaction-basic (packages/compaction/compaction-basic/src/summarizer.ts,
# COMPACTION_INSTRUCTION) replays the conversation and appends this directive as
# the final user message; no other request carries it.
COMPACTION_MARKER = "You are now acting as a compaction engine"

# Delta fields that carry generated tokens (``reasoning`` is newer vLLM, ``reasoning_content`` SGLang/older vLLM).
_TOKEN_DELTA_FIELDS = ("content", "reasoning_content", "reasoning", "tool_calls")


def request_kind(body: Any) -> str:
    """``compaction`` for a Harness compaction (summarisation) request, else ``agent``."""
    messages = body.get("messages") if isinstance(body, dict) else None
    if not isinstance(messages, list) or not messages:
        return AGENT
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "user":
        return AGENT
    return COMPACTION if _text(last.get("content")).lstrip().startswith(COMPACTION_MARKER) else AGENT


def requested_max_tokens(body: Any) -> Optional[int]:
    """The request's output limit (``max_completion_tokens``, else ``max_tokens``), if it set one."""
    if not isinstance(body, dict):
        return None
    for key in ("max_completion_tokens", "max_tokens"):
        value = body.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text") or "" for part in content
                       if isinstance(part, dict) and isinstance(part.get("text"), str))
    return ""


class RequestObservation:
    """Timestamps, usage and tool calls of one model request.

    ``started_at`` is the wall-clock request start and ``tic`` the matching
    ``time.perf_counter()`` value; later times are ``perf_counter`` values, so
    durations do not jump with the system clock.
    """

    def __init__(self, *, kind: str, streamed: bool, started_at: datetime, tic: float,
                 requested_max_tokens: Optional[int] = None):
        self.kind = kind
        self.requested_max_tokens = requested_max_tokens
        self.streamed = streamed
        self.started_at = started_at
        self.tic = tic
        self.first_token: Optional[float] = None
        self.usage: Optional[dict[str, Any]] = None
        self.finish_reason: Optional[str] = None
        self.token_chunks = 0  # streamed chunks carrying generated tokens (the cancelled-request estimate)
        self.stream_done = False  # the ``[DONE]`` sentinel arrived
        self._tool_calls: set[tuple[int, Any]] = set()

    def observe_sse_line(self, line: bytes, now: float) -> None:
        """Take one SSE line as it is forwarded to the client."""
        if not line.startswith(b"data:"):
            return
        payload = line[5:].strip()
        if payload == b"[DONE]":
            self.stream_done = True
            return
        if not payload:
            return
        try:
            chunk = json.loads(payload)
        except ValueError:
            return
        if not isinstance(chunk, dict):
            return
        if isinstance(chunk.get("usage"), dict):
            self.usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict):
                if any(delta.get(f) for f in _TOKEN_DELTA_FIELDS):
                    self.token_chunks += 1
                    if self.first_token is None:
                        self.first_token = now
                self._add_tool_calls(choice.get("index", 0), delta.get("tool_calls"), streamed=True)
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]

    def observe_json_body(self, data: bytes) -> None:
        """Take a whole non-streaming response body."""
        try:
            reply = json.loads(data)
        except ValueError:
            return
        if not isinstance(reply, dict):
            return
        if isinstance(reply.get("usage"), dict):
            self.usage = reply["usage"]
        for choice in reply.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if isinstance(message, dict):
                self._add_tool_calls(choice.get("index", 0), message.get("tool_calls"), streamed=False)
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]

    def _add_tool_calls(self, choice_index: Any, tool_calls: Any, *, streamed: bool) -> None:
        if not isinstance(tool_calls, list):
            return
        for position, call in enumerate(tool_calls):
            if not isinstance(call, dict):
                continue
            if streamed:
                # Streamed tool calls arrive in fragments sharing one ``index``;
                # only the first fragment is sure to carry the ``id``.
                key = call.get("index") if call.get("index") is not None else call.get("id")
                if key is None:
                    continue
            else:
                key = position
            self._tool_calls.add((choice_index, key))

    def outcome(self, *, http_status: int, client_disconnected: bool = False,
                upstream_broken: bool = False) -> str:
        """``completed``, ``cancelled`` or ``failed`` (see the module docstring)."""
        if http_status != 200:
            return "failed"
        if client_disconnected or upstream_broken:
            return "cancelled"
        return "completed"

    def usage_status(self, outcome: str) -> str:
        if outcome == "completed":
            return "exact" if self.usage is not None else "missing"
        if outcome == "cancelled":
            if self.usage is not None:
                return "partial"
            return "estimated" if self.token_chunks else "missing"
        return "missing" if self.usage is None else "partial"

    def row(self, *, ended: float, http_status: int, client_disconnected: bool = False,
            error: Optional[str] = None, upstream_broken: bool = False) -> dict[str, Any]:
        """The ``detailed-results`` fields (without ``example_index``/``request_index``)."""
        usage = self.usage or {}
        output_tokens = int(usage.get("completion_tokens") or 0)
        prompt_details = usage.get("prompt_tokens_details")
        cached = prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else None
        outcome = self.outcome(http_status=http_status, client_disconnected=client_disconnected,
                               upstream_broken=upstream_broken)
        usage_status = self.usage_status(outcome)
        completion_details = usage.get("completion_tokens_details")
        reasoning = completion_details.get("reasoning_tokens") if isinstance(completion_details, dict) else None

        prefill = decode = tpot = throughput = None
        if self.first_token is not None:
            prefill = self.first_token - self.tic
            decode = max(0.0, ended - self.first_token)
            tpot = decode / output_tokens if output_tokens > 0 else None
            throughput = output_tokens / decode if decode > 0 else None

        row: dict[str, Any] = {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": output_tokens,
            "cached_tokens": int(cached or 0),
            "prefill_time_s": prefill,
            "decode_time_s": decode,
            "tpot_s": tpot,
            "output_throughput_tok_s": throughput,
            "has_tool_calls": bool(self._tool_calls),
            "num_tool_calls": len(self._tool_calls),
            # Phase 2 extras.
            "request_kind": self.kind,
            "http_status": http_status,
            "streamed": self.streamed,
            "request_started_at": self.started_at.isoformat(),
            "first_token_at": self._wall(self.first_token),
            "request_ended_at": self._wall(ended),
            "request_latency_s": ended - self.tic,
            "reasoning_tokens": None if reasoning is None else int(reasoning),
            "usage_reported": self.usage is not None,
            "finish_reason": self.finish_reason,
            "client_disconnected": client_disconnected,
            # The output limit the Harness sent; it lowers it when the history nearly fills the window.
            "requested_max_tokens": self.requested_max_tokens,
            "request_outcome": outcome,
            "usage_status": usage_status,
            # Chunk-count estimate of generated tokens; only for a cancelled request without engine usage.
            "estimated_output_tokens": self.token_chunks if usage_status == "estimated" else None,
            "cached_tokens_reported": cached is not None,
        }
        if error is not None:
            row["error"] = error
        return row

    def _wall(self, t: Optional[float]) -> Optional[str]:
        return None if t is None else (self.started_at + timedelta(seconds=t - self.tic)).isoformat()
