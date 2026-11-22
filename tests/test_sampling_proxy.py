"""Sampling proxy against a local fake serving engine: no live model."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import unittest
import urllib.error
import urllib.request

from aria_ta4_phase2.serving.sampling_proxy import Sampling, SamplingProxy, apply_sampling


class FakeEngine:
    """Records chat-completions bodies; streams when the request asks for it."""

    def __init__(self):
        self.bodies = []
        self.release = threading.Event()  # a "slow" request waits for it
        engine = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):
                self._send(200, "application/json", json.dumps({"path": self.path}).encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                engine.bodies.append(body)
                if body.get("model") == "slow":
                    engine.release.wait(10)
                if body.get("model") == "missing":
                    self._send(404, "application/json", b'{"error": "no such model"}')
                    return
                usage = {"prompt_tokens": 10, "completion_tokens": 7,
                         "completion_tokens_details": {"reasoning_tokens": 5}}
                if body.get("stream"):
                    chunks = [
                        {"choices": [{"delta": {"reasoning": "think"}}]},
                        {"choices": [{"delta": {"content": "hi"}}]},
                        {"choices": [], "usage": usage},
                    ]
                    data = b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks)
                    self._send(200, "text/event-stream", data + b"data: [DONE]\n\n")
                else:
                    reply = {"choices": [{"message": {"content": "hi"}}], "usage": usage}
                    self._send(200, "application/json", json.dumps(reply).encode())

            def _send(self, status, content_type, data):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def post(url, body):
    request = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.read()


class ApplySamplingTests(unittest.TestCase):
    def test_sets_sampling_and_drops_top_p_when_unset(self):
        body = {"model": "m", "temperature": 0.2, "top_p": 0.5, "messages": []}
        out = apply_sampling(body, Sampling(temperature=1.0, top_p=None, seed=45))
        self.assertEqual((out["temperature"], out["seed"]), (1.0, 45))
        self.assertNotIn("top_p", out)
        self.assertEqual(body["temperature"], 0.2)  # input not mutated
        self.assertEqual(apply_sampling(body, Sampling(1.0, 0.95, 1))["top_p"], 0.95)

    def test_copies_reasoning_into_reasoning_content(self):
        messages = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a", "reasoning": "why", "reasoning_content": ""},
            {"role": "assistant", "content": "b", "reasoning_content": "kept"},
        ]
        out = apply_sampling({"messages": messages}, Sampling(1.0, None, 0))["messages"]
        self.assertEqual(out[1]["reasoning_content"], "why")
        self.assertEqual(out[2]["reasoning_content"], "kept")
        self.assertNotIn("reasoning_content", out[0])


class ProxyTests(unittest.TestCase):
    def setUp(self):
        self.engine = FakeEngine()
        self.proxy = SamplingProxy(self.engine.base_url).__enter__()

    def tearDown(self):
        self.proxy.__exit__(None, None, None)
        self.engine.close()

    def test_base_url_keeps_path_prefix(self):
        self.assertTrue(self.proxy.base_url.endswith("/v1"))

    def test_streaming_request_gets_task_sampling_and_usage(self):
        self.proxy.begin_task(Sampling(temperature=1.0, top_p=None, seed=43))
        data = post(self.proxy.base_url + "/chat/completions",
                    {"model": "m", "stream": True, "messages": [{"role": "user", "content": "q"}]})
        post(self.proxy.base_url + "/chat/completions", {"model": "m", "messages": []})
        usage = self.proxy.end_task()
        self.assertIn(b"data: [DONE]", data)
        self.assertEqual([b["seed"] for b in self.engine.bodies], [43, 43])
        self.assertEqual(self.engine.bodies[0]["temperature"], 1.0)
        self.assertNotIn("top_p", self.engine.bodies[0])
        self.assertEqual((usage.requests, usage.prompt_tokens, usage.output_tokens, usage.reasoning_tokens),
                         (2, 20, 14, 10))

    def test_seed_changes_per_task(self):
        for seed in (42, 43):
            self.proxy.begin_task(Sampling(1.0, 0.9, seed))
            post(self.proxy.base_url + "/chat/completions", {"model": "m", "messages": []})
            self.proxy.end_task()
        self.assertEqual([(b["seed"], b["top_p"]) for b in self.engine.bodies], [(42, 0.9), (43, 0.9)])

    def test_other_requests_pass_through(self):
        with urllib.request.urlopen(self.proxy.base_url + "/models", timeout=10) as response:
            self.assertEqual(json.load(response), {"path": "/v1/models"})

    def test_late_usage_counts_for_the_task_that_sent_it(self):
        # A request still in flight when its Task stops (wall-clock cap) must not
        # be counted toward the next Task.
        self.proxy.begin_task(Sampling(1.0, None, 42))
        sender = threading.Thread(target=post, args=(self.proxy.base_url + "/chat/completions",
                                                     {"model": "slow", "messages": []}))
        sender.start()
        while not self.engine.bodies:
            threading.Event().wait(0.01)
        stopped = self.proxy.end_task()
        self.proxy.begin_task(Sampling(1.0, None, 43))
        self.engine.release.set()
        sender.join(10)
        self.assertEqual(self.proxy.end_task().requests, 0)
        self.assertEqual(stopped.requests, 1)  # arrived after the record was taken

    def test_upstream_error_status_is_relayed(self):
        self.proxy.begin_task(Sampling(1.0, None, 0))
        with self.assertRaises(urllib.error.HTTPError) as caught:
            post(self.proxy.base_url + "/chat/completions", {"model": "missing", "messages": []})
        self.assertEqual(caught.exception.code, 404)
        self.assertEqual(self.proxy.end_task().requests, 0)


if __name__ == "__main__":
    unittest.main()
