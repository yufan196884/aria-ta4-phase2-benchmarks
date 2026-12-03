"""Local recording proxy between DeepSeek Harness and the serving engine.

The Harness owns the model requests, so the runner points it at this
OpenAI-compatible proxy on 127.0.0.1 and captures every request in transit.
The proxy behaves the same for vLLM and SGLang and on any Platform.

For every ``/chat/completions`` request it:

- writes the Run's sampling settings (temperature, ``top_p``, the Task's seed),
  because the Harness has no setting for them;
- copies a replayed assistant message's ``reasoning`` (newer vLLM output field)
  into ``reasoning_content`` (the field GLM chat templates read) when empty;
- asks a streaming request for a usage report (``stream_options.include_usage``);
- relays the response unmodified, line by line for streams, so streaming, tool
  calls and reasoning content reach the Harness exactly as the engine sent them;
- records one ``detailed-results`` row (see ``request_telemetry``): the Task,
  the request kind (``agent`` or ``compaction``), request start, first streamed
  token and stream end, engine-reported tokens and the HTTP status. Rows are
  appended and flushed as each request ends.

Per Task it also adds up the engine-reported ``usage`` of successful requests
and, when the Task has a token cap, calls the Task's ``on_token_cap`` once its generated tokens (``completion_tokens``, reasoning included, of all
requests, compaction included) reach the cap. Usage arrives at the end of a
request, so this happens after the request that reaches the cap ends, before
the Harness sees that end.
A request belongs to the Task that was active when it started, so one still in
flight when its Task was stopped never counts toward the next Task. Other
requests (e.g. ``/models``) are forwarded unchanged and not recorded.

Concurrency: each concurrency slot has its own route, ``base_url_for(slot)``
(``http://127.0.0.1:<port>/slot/<k>/v1``), and at most one active Task. The
runner gives each slot its own Harness runtime pointed at that route, so every
request is attributed to its slot's Task however many Tasks run at once. The
plain ``base_url`` is slot 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
import time
from typing import IO, Any, Callable, Optional
import urllib.error
import urllib.parse
import urllib.request

from aria_ta4_phase2.serving.request_telemetry import AGENT, RequestObservation, request_kind

_SLOT_PREFIX = re.compile(r"^/slot/(\d+)(?=/|$)")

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
    cached_tokens: int = 0
    reasoning_tokens: Optional[int] = None
    requests_without_usage: int = 0

    def add(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            self.requests_without_usage += 1
            return
        self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self.output_tokens += int(usage.get("completion_tokens") or 0)
        prompt_details = usage.get("prompt_tokens_details")
        if isinstance(prompt_details, dict):
            self.cached_tokens += int(prompt_details.get("cached_tokens") or 0)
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


def request_usage_report(body: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a streaming chat-completions body that asks for the usage chunk."""
    if not body.get("stream"):
        return body
    options = body.get("stream_options")
    return {**body, "stream_options": {**(options if isinstance(options, dict) else {}), "include_usage": True}}


def _with_reasoning_content(message: Any) -> Any:
    if (isinstance(message, dict) and message.get("role") == "assistant"
            and message.get("reasoning") and not message.get("reasoning_content")):
        return {**message, "reasoning_content": message["reasoning"]}
    return message


@dataclass
class _Task:
    sampling: Sampling
    example_index: int
    problem_id: Optional[str]
    token_cap: Optional[int] = None
    on_token_cap: Optional[Callable[[], None]] = None
    token_cap_reached: bool = False
    usage: TaskUsage = field(default_factory=TaskUsage)
    next_request_index: int = 0


class RecordingProxy:
    """Serve on 127.0.0.1 and forward to ``upstream_base_url``, recording each model request.

    Use as a context manager; ``base_url`` is what the Harness should call.
    ``detailed_results_path`` receives one JSON line per model request made
    during a Task (appended; nothing is written when it is None).
    """

    def __init__(self, upstream_base_url: str, *, detailed_results_path: Optional[Path] = None,
                 timeout_s: float = 3600.0):
        self.upstream = upstream_base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.detailed_results_path = detailed_results_path
        self._lock = threading.Lock()
        self._tasks: dict[int, _Task] = {}  # active Task of each concurrency slot
        self._rows: Optional[IO[str]] = None
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        """Slot 0's address: the upstream path prefix (e.g. /v1) on the local port."""
        if self._server is None:
            raise RuntimeError("RecordingProxy is not running")
        host, port = self._server.server_address[:2]
        # Keep the upstream path prefix (e.g. /v1) so client paths line up.
        prefix = urllib.parse.urlsplit(self.upstream).path
        return f"http://{host}:{port}{prefix}"

    def base_url_for(self, slot: int) -> str:
        """The address a concurrency slot's Harness calls; its requests belong to that slot's Task."""
        if slot < 0:
            raise ValueError("slot must be non-negative")
        if self._server is None:
            raise RuntimeError("RecordingProxy is not running")
        host, port = self._server.server_address[:2]
        prefix = urllib.parse.urlsplit(self.upstream).path
        return f"http://{host}:{port}/slot/{slot}{prefix}"

    def begin_task(self, sampling: Sampling, *, example_index: int, problem_id: Optional[str] = None,
                   token_cap: Optional[int] = None, on_token_cap: Optional[Callable[[], None]] = None,
                   slot: int = 0) -> None:
        """Make this the active Task of ``slot``. ``on_token_cap`` is called once, when its
        generated tokens reach ``token_cap``."""
        if token_cap is not None and token_cap < 1:
            raise ValueError("token_cap must be positive")
        with self._lock:
            self._tasks[slot] = _Task(sampling=sampling, example_index=example_index, problem_id=problem_id,
                                      token_cap=token_cap, on_token_cap=on_token_cap)

    def end_task(self, slot: int = 0) -> TaskUsage:
        with self._lock:
            task = self._tasks.pop(slot, None)
        return task.usage if task is not None else TaskUsage()

    def __enter__(self) -> "RecordingProxy":
        if self.detailed_results_path is not None:
            self._rows = Path(self.detailed_results_path).open("a", encoding="utf-8")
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
        with self._lock:
            if self._rows is not None:
                self._rows.close()
                self._rows = None

    def _start_request(self, slot: int) -> tuple[Optional[_Task], Optional[int]]:
        """The slot's active Task and this request's index within it (None outside a Task)."""
        with self._lock:
            task = self._tasks.get(slot)
            if task is None:
                return None, None
            index = task.next_request_index
            task.next_request_index += 1
            return task, index

    def _finish_request(self, task: _Task, request_index: int, row: dict[str, Any],
                        usage: Any, counted: bool) -> None:
        full = {"example_index": task.example_index, "request_index": request_index,
                **row, "problem_id": task.problem_id}
        reached_now = False
        with self._lock:
            if counted:
                task.usage.requests += 1
                task.usage.add(usage)
                if (task.token_cap is not None and not task.token_cap_reached
                        and task.usage.output_tokens >= task.token_cap):
                    task.token_cap_reached = reached_now = True
            if self._rows is not None:
                self._rows.write(json.dumps(full, ensure_ascii=False) + "\n")
                self._rows.flush()
        if reached_now and task.on_token_cap is not None:
            task.on_token_cap()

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
                started_at, tic = datetime.now(timezone.utc), time.perf_counter()
                path, slot = self.path, 0
                match = _SLOT_PREFIX.match(path)
                if match:
                    slot, path = int(match.group(1)), path[match.end():]
                prefix = urllib.parse.urlsplit(proxy.upstream).path
                path = path[len(prefix):] if prefix and path.startswith(prefix) else path
                is_chat = body is not None and path.split("?")[0].rstrip("/").endswith("/chat/completions")
                task, request_index, observation = None, None, None
                if is_chat:
                    task, request_index = proxy._start_request(slot)
                    body, parsed = self._rewrite(body, task)
                    observation = RequestObservation(
                        kind=request_kind(parsed) if parsed is not None else AGENT,
                        streamed=bool(parsed and parsed.get("stream")),
                        started_at=started_at, tic=tic,
                    )
                headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_BY_HOP}
                request = urllib.request.Request(
                    proxy.upstream + path, data=body, headers=headers, method=self.command,
                )
                try:
                    response = urllib.request.urlopen(request, timeout=proxy.timeout_s)
                except urllib.error.HTTPError as exc:
                    response = exc
                except (urllib.error.URLError, OSError) as exc:
                    error = f"Upstream request failed: {exc}"
                    try:
                        self.send_error(502, error)
                    finally:
                        if task is not None:
                            row = observation.row(ended=time.perf_counter(), http_status=502, error=error)
                            proxy._finish_request(task, request_index, row, None, counted=False)
                    return
                status = getattr(response, "status", None) or response.getcode()
                disconnected = False
                with response:
                    try:
                        self._relay(response, status, observation)
                    except (BrokenPipeError, ConnectionResetError):
                        disconnected = True  # the client went away, e.g. its Task was stopped at the wall-clock cap
                if task is not None:
                    row = observation.row(ended=time.perf_counter(), http_status=status,
                                          client_disconnected=disconnected)
                    proxy._finish_request(task, request_index, row, observation.usage,
                                          counted=status == 200 and not disconnected)

            def _rewrite(self, body: bytes, task: Optional[_Task]) -> tuple[bytes, Optional[dict[str, Any]]]:
                try:
                    parsed = json.loads(body)
                except ValueError:
                    return body, None
                if not isinstance(parsed, dict):
                    return body, None
                if task is None:  # outside a Task: forward unchanged
                    return body, parsed
                out = request_usage_report(apply_sampling(parsed, task.sampling))
                print(
                    "[LLM REQUEST]",
                    json.dumps({
                        "model": out.get("model"),
                        "tools": out.get("tools"),
                        "tool_choice": out.get("tool_choice"),
                        "chat_template_kwargs": out.get("chat_template_kwargs"),
                        "max_tokens": out.get("max_tokens"),
                        "max_completion_tokens": out.get("max_completion_tokens"),
                        "message_roles": [
                            m.get("role") for m in out.get("messages", [])
                        ],
                    }, indent=2),
                    flush=True,
                )
                return json.dumps(out).encode("utf-8"), out

            def _relay(self, response: Any, status: int, observation: Optional[RequestObservation]) -> None:
                self.send_response(status)
                for key, value in response.headers.items():
                    if key.lower() not in _HOP_BY_HOP:
                        self.send_header(key, value)
                self.end_headers()
                if "text/event-stream" in (response.headers.get("Content-Type") or ""):
                    for line in response:  # SSE is line-oriented; forward each line at once
                        if observation is not None:
                            observation.observe_sse_line(line, time.perf_counter())
                        self.wfile.write(line)
                        self.wfile.flush()
                else:
                    data = response.read()
                    self.wfile.write(data)
                    if observation is not None:
                        observation.observe_json_body(data)

        return Handler
