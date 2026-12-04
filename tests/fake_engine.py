"""A fake OpenAI-compatible serving engine for proxy tests: no GPU or live model."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
import urllib.request

USAGE = {"prompt_tokens": 10, "completion_tokens": 7,
         "prompt_tokens_details": {"cached_tokens": 4},
         "completion_tokens_details": {"reasoning_tokens": 5}}

# A streamed turn as vLLM sends it: a role-only chunk, reasoning, content, then
# one tool call split over two fragments that share ``index``.
STREAM_CHUNKS = [
    {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
    {"choices": [{"index": 0, "delta": {"reasoning": "think"}}]},
    {"choices": [{"index": 0, "delta": {"content": "hi"}}]},
    {"choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "id": "call_1", "type": "function", "function": {"name": "verify_lean", "arguments": ""}}]}}]},
    {"choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "function": {"arguments": "{\"code\": \"x\"}"}}]}, "finish_reason": "tool_calls"}]},
]


def sse(chunks, usage=None):
    """The SSE body for ``chunks``, with a trailing usage chunk when given."""
    events = list(chunks) + ([{"choices": [], "usage": usage}] if usage is not None else [])
    return b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in events) + b"data: [DONE]\n\n"


USAGE_NO_CACHE = {"prompt_tokens": 10, "completion_tokens": 7}  # engine without prompt-tokens details
USAGE_ZERO_CACHE = {**USAGE_NO_CACHE, "prompt_tokens_details": {"cached_tokens": 0}}
TRICKLE_CHUNKS = 40  # token chunks a ``trickle`` stream sends, one every ``chunk_delay_s``


class FakeEngine:
    """Records chat-completions bodies; streams when asked.

    Like vLLM and SGLang, the usage chunk is sent only when the request sets
    ``stream_options.include_usage``, and with ``continuous_usage_stats`` every
    chunk carries cumulative usage. Model names select behaviour: ``slow``
    waits for ``release``, ``missing`` returns 404, ``tool`` returns a
    non-streaming tool call, ``delay`` sleeps ``chunk_delay_s`` before each
    streamed chunk (so prefill and decode times are measurable), ``nocache``
    and ``zerocache`` report usage without / with a zero cached-token count,
    ``trickle`` streams ``TRICKLE_CHUNKS`` one-token chunks slowly (for client
    disconnects), ``broken`` stops after two token chunks without ``[DONE]``
    (the engine died), and ``length`` ends with ``finish_reason: length``.
    """

    def __init__(self, chunk_delay_s=0.05, metrics=None, models=None, version=None):
        """``metrics(k)`` is the Prometheus text of the k-th ``GET /metrics`` (0, 1, ...); ``models`` is the
        ``GET /v1/models`` reply. Without them, a GET echoes its path."""
        self.bodies = []
        self.metrics = metrics
        self.models = models
        self.version = version  # ``GET /version`` reply, as vLLM serves it; None: echo the path
        self.scrapes = 0
        self.trickle_finished = 0
        self.trickle_aborted = 0
        self.release = threading.Event()
        self.chunk_delay_s = chunk_delay_s
        engine = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *args):
                return

            def do_GET(self):
                if self.path == "/version" and engine.version is not None:
                    self._send(200, "application/json", json.dumps({"version": engine.version}).encode())
                    return
                if self.path == "/metrics" and engine.metrics is not None:
                    text = engine.metrics(engine.scrapes)
                    engine.scrapes += 1
                    self._send(200, "text/plain; version=0.0.4", text.encode())
                    return
                if self.path == "/v1/models" and engine.models is not None:
                    self._send(200, "application/json", json.dumps(engine.models).encode())
                    return
                self._send(200, "application/json", json.dumps({"path": self.path}).encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                engine.bodies.append(body)
                model = body.get("model")
                if model == "slow":
                    engine.release.wait(10)
                if model == "missing":
                    self._send(404, "application/json", b'{"error": "no such model"}')
                    return
                if body.get("stream"):
                    options = body.get("stream_options") or {}
                    wants_usage = options.get("include_usage")
                    if model == "trickle":
                        self._trickle(bool(options.get("continuous_usage_stats")), wants_usage)
                        return
                    if model == "broken":
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        self.wfile.write(b"".join(b"data: " + json.dumps(c).encode() + b"\n\n"
                                                  for c in STREAM_CHUNKS[1:3]))
                        return  # connection closes: no usage, no [DONE]
                    usage = {"nocache": USAGE_NO_CACHE, "zerocache": USAGE_ZERO_CACHE}.get(model, USAGE)
                    chunks = STREAM_CHUNKS
                    if model == "length":
                        chunks = STREAM_CHUNKS[:3] + [{"choices": [{"index": 0, "delta": {"content": "cut"},
                                                                    "finish_reason": "length"}]}]
                    data = sse(chunks, usage if wants_usage else None)
                    if model == "delay":
                        self._stream_slowly(data)
                    else:
                        self._send(200, "text/event-stream", data)
                    return
                message = {"role": "assistant", "content": "hi"}
                if model == "tool":
                    message["tool_calls"] = [
                        {"id": "a", "type": "function", "function": {"name": "verify_lean", "arguments": "{}"}},
                        {"id": "b", "type": "function", "function": {"name": "verify_lean", "arguments": "{}"}},
                    ]
                reply = {"choices": [{"index": 0, "message": message, "finish_reason": "stop"}], "usage": USAGE}
                self._send(200, "application/json", json.dumps(reply).encode())

            def _trickle(self, continuous, wants_usage):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    for i in range(1, TRICKLE_CHUNKS + 1):
                        time.sleep(engine.chunk_delay_s)
                        chunk = {"choices": [{"index": 0, "delta": {"content": "t"}}]}
                        if continuous:
                            chunk["usage"] = {"prompt_tokens": 10, "completion_tokens": i, "total_tokens": 10 + i}
                        self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                        self.wfile.flush()
                    usage = {"prompt_tokens": 10, "completion_tokens": TRICKLE_CHUNKS}
                    self.wfile.write(sse([], usage if wants_usage else None))
                    engine.trickle_finished += 1
                except (BrokenPipeError, ConnectionResetError):
                    engine.trickle_aborted += 1  # the proxy closed the request: the engine stops generating

            def _stream_slowly(self, data):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for event in data.split(b"\n\n")[:-1]:
                    time.sleep(engine.chunk_delay_s)
                    self.wfile.write(event + b"\n\n")
                    self.wfile.flush()

            def _send(self, status, content_type, data):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        self.metrics_url = f"http://127.0.0.1:{self.server.server_address[1]}/metrics"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def post(url, body):
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.read()
