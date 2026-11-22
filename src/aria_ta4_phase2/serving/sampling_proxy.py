"""Local HTTP proxy between DeepSeek Harness and the serving engine.

The Harness has no setting for temperature, ``top_p`` or seed, so the runner
points the Harness at this proxy and the proxy writes the Run's sampling
settings into every ``/chat/completions`` request before forwarding it. Every
other request (e.g. ``/models``) is forwarded unchanged.

It also keeps earlier reasoning visible to the chat template: when a replayed
assistant message carries its reasoning as ``reasoning`` (newer vLLM output
field) but not ``reasoning_content`` (the field GLM chat templates read), the
proxy copies it across.

Per Task it adds up the ``usage`` the serving engine reports. vLLM and SGLang
count reasoning tokens in ``completion_tokens``, so output tokens include
reasoning tokens. Usage goes to the Task that sent the request, so a request
still in flight when its Task was stopped never counts toward the next Task.

The proxy holds one active Task's sampling state, so it supports requested
concurrency 1 only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any, Optional
import urllib.error
import urllib.parse
import urllib.request

_HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
    "trailers", "transfer-encoding", "upgrade", "host", "content-length", "accept-encoding",
}


@dataclass(frozen=True)
class Sampling:
    temperature: float
    top_p: Optional[float]
    seed: int


@dataclass
class TaskUsage:
    requests: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: Optional[int] = None
    requests_without_usage: int = 0

    def add(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            self.requests_without_usage += 1
            return
        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.output_tokens += int(usage.get("completion_tokens") or 0)
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
            self.reasoning_tokens = (self.reasoning_tokens or 0) + int(details["reasoning_tokens"])


def apply_sampling(body: dict[str, Any], sampling: Sampling) -> dict[str, Any]:
    """Return a copy of a chat-completions body with the Run's sampling settings."""
    out = dict(body)
    out["temperature"] = sampling.temperature
    out["seed"] = sampling.seed
    if sampling.top_p is None:
        out.pop("top_p", None)
    else:
        out["top_p"] = sampling.top_p
    messages = out.get("messages")
    if isinstance(messages, list):
        out["messages"] = [_with_reasoning_content(m) for m in messages]
    return out


def _with_reasoning_content(message: Any) -> Any:
    if (isinstance(message, dict) and message.get("role") == "assistant"
            and message.get("reasoning") and not message.get("reasoning_content")):
        return {**message, "reasoning_content": message["reasoning"]}
    return message


def usage_from_sse_line(line: bytes) -> Any:
    """The ``usage`` object of one ``data: {...}`` SSE line, or None."""
    if not line.startswith(b"data:"):
        return None
    payload = line[5:].strip()
    if not payload or payload == b"[DONE]" or b'"usage"' not in payload:
        return None
    try:
        return json.loads(payload).get("usage")
    except (ValueError, AttributeError):
        return None


@dataclass
class _State:
    sampling: Optional[Sampling] = None
    usage: TaskUsage = field(default_factory=TaskUsage)
    lock: threading.Lock = field(default_factory=threading.Lock)


class SamplingProxy:
    """Serve on 127.0.0.1 and forward to ``upstream_base_url`` with sampling applied.

    Use as a context manager; ``base_url`` is what the Harness should call.
    """

    def __init__(self, upstream_base_url: str, *, timeout_s: float = 3600.0):
        self.upstream = upstream_base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._state = _State()
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("SamplingProxy is not running")
        host, port = self._server.server_address[:2]
        # Keep the upstream path prefix (e.g. /v1) so client paths line up.
        prefix = urllib.parse.urlsplit(self.upstream).path
        return f"http://{host}:{port}{prefix}"

    def begin_task(self, sampling: Sampling) -> None:
        with self._state.lock:
            self._state.sampling = sampling
            self._state.usage = TaskUsage()

    def end_task(self) -> TaskUsage:
        with self._state.lock:
            usage = self._state.usage
            self._state.sampling = None
            self._state.usage = TaskUsage()
        return usage

    def __enter__(self) -> "SamplingProxy":
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler_class())
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def _handler_class(self) -> type[BaseHTTPRequestHandler]:
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            # HTTP/1.0: each response is delimited by closing the connection,
            # so streamed bodies need no re-chunking.
            protocol_version = "HTTP/1.0"

            def log_message(self, *args: Any) -> None:  # keep the runner's stdout clean
                return

            def do_GET(self) -> None:
                self._forward(None)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                self._forward(self.rfile.read(length))

            def _forward(self, body: Optional[bytes]) -> None:
                prefix = urllib.parse.urlsplit(proxy.upstream).path
                path = self.path[len(prefix):] if prefix and self.path.startswith(prefix) else self.path
                is_chat = body is not None and path.split("?")[0].rstrip("/").endswith("/chat/completions")
                with proxy._state.lock:
                    sampling = proxy._state.sampling
                    task_usage = proxy._state.usage  # the sending Task's, even if it ends meanwhile
                if is_chat:
                    body = self._rewrite(body, sampling)
                headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_BY_HOP}
                request = urllib.request.Request(
                    proxy.upstream + path, data=body, headers=headers, method=self.command,
                )
                try:
                    response = urllib.request.urlopen(request, timeout=proxy.timeout_s)
                except urllib.error.HTTPError as exc:
                    response = exc
                except (urllib.error.URLError, OSError) as exc:
                    self.send_error(502, f"Upstream request failed: {exc}")
                    return
                with response:
                    try:
                        self._relay(response, task_usage if is_chat else None)
                    except (BrokenPipeError, ConnectionResetError):
                        return  # the client went away, e.g. its Task was stopped at the wall-clock cap

            def _rewrite(self, body: bytes, sampling: Optional[Sampling]) -> bytes:
                if sampling is None:
                    return body
                try:
                    parsed = json.loads(body)
                except ValueError:
                    return body
                if not isinstance(parsed, dict):
                    return body
                return json.dumps(apply_sampling(parsed, sampling)).encode("utf-8")

            def _relay(self, response: Any, task_usage: Optional[TaskUsage]) -> None:
                count_usage = task_usage is not None
                status = getattr(response, "status", None) or response.getcode()
                self.send_response(status)
                for key, value in response.headers.items():
                    if key.lower() not in _HOP_BY_HOP:
                        self.send_header(key, value)
                self.end_headers()
                streaming = "text/event-stream" in (response.headers.get("Content-Type") or "")
                usage = None
                if streaming:
                    for line in response:  # SSE is line-oriented; forward each line at once
                        self.wfile.write(line)
                        self.wfile.flush()
                        usage = usage_from_sse_line(line) or usage
                else:
                    data = response.read()
                    self.wfile.write(data)
                    if count_usage and status == 200:
                        try:
                            usage = json.loads(data).get("usage")
                        except (ValueError, AttributeError):
                            usage = None
                if count_usage and status == 200:
                    with proxy._state.lock:
                        task_usage.requests += 1
                        task_usage.add(usage)

        return Handler

