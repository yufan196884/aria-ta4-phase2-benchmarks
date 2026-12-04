"""Recording proxy against a local fake serving engine: no live model or GPU."""
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from fake_engine import STREAM_CHUNKS, USAGE, FakeEngine, post, sse

from aria_ta4_phase2.serving.recording_proxy import (
    RecordingProxy, Sampling, apply_sampling, request_usage_report,
)
from aria_ta4_phase2.serving.request_telemetry import (
    AGENT, COMPACTION, COMPACTION_MARKER, RequestObservation, request_kind,
)

PHASE1_FIELDS = ("example_index", "request_index", "input_tokens", "output_tokens", "cached_tokens",
                 "prefill_time_s", "decode_time_s", "tpot_s", "output_throughput_tok_s",
                 "has_tool_calls", "num_tool_calls")
COMPACTION_MESSAGES = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "q"},
    {"role": "user", "content": [{"type": "text", "text": COMPACTION_MARKER + " for this AI coding assistant."}]},
]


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

    def test_usage_report_requested_only_for_streams(self):
        body = {"stream": True, "stream_options": {"continuous_usage_stats": False}}
        self.assertEqual(request_usage_report(body)["stream_options"],
                         {"continuous_usage_stats": False, "include_usage": True})
        self.assertNotIn("include_usage", body["stream_options"])  # input not mutated
        self.assertNotIn("stream_options", request_usage_report({"stream": False}))


class RequestTelemetryTests(unittest.TestCase):
    def test_request_kind(self):
        self.assertEqual(request_kind({"messages": COMPACTION_MESSAGES}), COMPACTION)
        self.assertEqual(request_kind({"messages": [{"role": "user", "content": COMPACTION_MARKER}]}), COMPACTION)
        # The marker only counts in the final user message, e.g. not in an earlier one or in a reply.
        self.assertEqual(request_kind({"messages": COMPACTION_MESSAGES + [{"role": "user", "content": "go"}]}), AGENT)
        self.assertEqual(request_kind({"messages": [{"role": "assistant", "content": COMPACTION_MARKER}]}), AGENT)
        self.assertEqual(request_kind({"messages": []}), AGENT)
        self.assertEqual(request_kind("not a dict"), AGENT)

    def test_stream_timing_tokens_and_tool_calls(self):
        started = datetime(2026, 1, 1, tzinfo=timezone.utc)
        obs = RequestObservation(kind=AGENT, streamed=True, started_at=started, tic=100.0)
        lines = sse(STREAM_CHUNKS, USAGE).split(b"\n\n")
        times = [100.5, 101.0, 101.5, 102.0, 102.5, 103.0, 103.0]
        for line, now in zip(lines, times):
            obs.observe_sse_line(line + b"\n", now)
        row = obs.row(ended=104.5, http_status=200)
        self.assertEqual(row["prefill_time_s"], 1.0)  # the role-only chunk is not a token
        self.assertEqual(row["decode_time_s"], 3.5)
        self.assertEqual(row["tpot_s"], 3.5 / 7)
        self.assertEqual(row["output_throughput_tok_s"], 7 / 3.5)
        self.assertEqual((row["input_tokens"], row["output_tokens"], row["cached_tokens"], row["reasoning_tokens"]),
                         (10, 7, 4, 5))
        self.assertEqual((row["has_tool_calls"], row["num_tool_calls"]), (True, 1))  # two fragments, one call
        self.assertEqual(row["finish_reason"], "tool_calls")
        self.assertEqual(row["first_token_at"], "2026-01-01T00:00:01+00:00")
        self.assertEqual(row["request_ended_at"], "2026-01-01T00:00:04.500000+00:00")
        self.assertEqual(row["request_latency_s"], 4.5)
        self.assertTrue(row["usage_reported"])

    def test_no_token_means_no_timing(self):
        obs = RequestObservation(kind=AGENT, streamed=False, started_at=datetime.now(timezone.utc), tic=0.0)
        row = obs.row(ended=1.0, http_status=500)
        self.assertIsNone(row["prefill_time_s"])
        self.assertIsNone(row["tpot_s"])
        self.assertEqual((row["output_tokens"], row["cached_tokens"]), (0, 0))
        self.assertFalse(row["usage_reported"])


class ProxyTests(unittest.TestCase):
    def setUp(self):
        self.engine = FakeEngine()
        self._tmp = tempfile.TemporaryDirectory()
        self.rows_path = Path(self._tmp.name) / "detailed-results_x.jsonl"
        self.proxy = RecordingProxy(self.engine.base_url, detailed_results_path=self.rows_path).__enter__()
        self.url = self.proxy.base_url + "/chat/completions"

    def tearDown(self):
        self.proxy.__exit__(None, None, None)
        self.engine.close()
        self._tmp.cleanup()

    def rows(self):
        return [json.loads(line) for line in self.rows_path.read_text().splitlines()]

    def test_base_url_keeps_path_prefix(self):
        self.assertTrue(self.proxy.base_url.endswith("/v1"))
        self.assertTrue(self.proxy.base_url_for(3).endswith("/slot/3/v1"))

    def test_concurrent_slots_record_their_own_task(self):
        self.proxy.begin_task(Sampling(1.0, None, 42), example_index=0, problem_id="a", slot=0)
        self.proxy.begin_task(Sampling(1.0, None, 43), example_index=1, problem_id="b", slot=1)
        results = []
        def send(slot, model):
            results.append(post(self.proxy.base_url_for(slot) + "/chat/completions",
                                {"model": model, "stream": True, "messages": []}))
        threads = [threading.Thread(target=send, args=(1, "delay")), threading.Thread(target=send, args=(0, "m")),
                   threading.Thread(target=send, args=(1, "m"))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        usage_b, usage_a = self.proxy.end_task(slot=1), self.proxy.end_task(slot=0)
        self.assertEqual((usage_a.requests, usage_b.requests), (1, 2))
        rows = self.rows()
        self.assertEqual(sorted((r["example_index"], r["request_index"], r["problem_id"]) for r in rows),
                         [(0, 0, "a"), (1, 0, "b"), (1, 1, "b")])
        self.assertEqual(sorted(b["seed"] for b in self.engine.bodies), [42, 43, 43])

    def test_token_cap_of_one_slot_leaves_the_other_running(self):
        hits = []
        self.proxy.begin_task(Sampling(1.0, None, 42), example_index=0, slot=0, token_cap=7,
                              on_token_cap=lambda: hits.append(0))
        self.proxy.begin_task(Sampling(1.0, None, 43), example_index=1, slot=1, token_cap=100,
                              on_token_cap=lambda: hits.append(1))
        for slot in (0, 1):
            post(self.proxy.base_url_for(slot) + "/chat/completions", {"model": "m", "stream": True, "messages": []})
        self.assertEqual(hits, [0])

    def test_stream_passes_through_unmodified(self):
        self.proxy.begin_task(Sampling(1.0, None, 42), example_index=0)
        data = post(self.url, {"model": "m", "stream": True, "messages": []})
        # Reasoning, content, tool-call fragments and the usage chunk, byte for byte.
        self.assertEqual(data, sse(STREAM_CHUNKS, USAGE))

    def test_streaming_request_gets_task_sampling_and_usage(self):
        self.proxy.begin_task(Sampling(temperature=1.0, top_p=None, seed=43), example_index=1)
        post(self.url, {"model": "m", "stream": True, "messages": [{"role": "user", "content": "q"}]})
        post(self.url, {"model": "m", "messages": []})
        usage = self.proxy.end_task()
        self.assertEqual([b["seed"] for b in self.engine.bodies], [43, 43])
        self.assertEqual(self.engine.bodies[0]["temperature"], 1.0)
        self.assertNotIn("top_p", self.engine.bodies[0])
        self.assertEqual(self.engine.bodies[0]["stream_options"], {"include_usage": True})
        self.assertNotIn("stream_options", self.engine.bodies[1])
        self.assertEqual((usage.requests, usage.prompt_tokens, usage.output_tokens, usage.cached_tokens,
                          usage.reasoning_tokens), (2, 20, 14, 8, 10))

    def test_one_phase1_row_per_request(self):
        self.proxy.begin_task(Sampling(1.0, None, 42), example_index=0, problem_id="putnam_1962_a1")
        post(self.url, {"model": "delay", "stream": True, "messages": [{"role": "user", "content": "q"}]})
        post(self.url, {"model": "m", "stream": True, "messages": COMPACTION_MESSAGES})
        post(self.url, {"model": "tool", "messages": []})
        self.proxy.end_task()
        self.proxy.begin_task(Sampling(1.0, None, 43), example_index=1, problem_id="putnam_1962_a2")
        post(self.url, {"model": "m", "stream": True, "messages": []})
        self.proxy.end_task()

        rows = self.rows()
        for row in rows:
            self.assertTrue(set(PHASE1_FIELDS) <= row.keys())
        self.assertEqual([(r["example_index"], r["request_index"]) for r in rows], [(0, 0), (0, 1), (0, 2), (1, 0)])
        self.assertEqual([r["problem_id"] for r in rows], ["putnam_1962_a1"] * 3 + ["putnam_1962_a2"])
        self.assertEqual([r["request_kind"] for r in rows], [AGENT, COMPACTION, AGENT, AGENT])
        self.assertEqual({r["http_status"] for r in rows}, {200})

        slow = rows[0]
        self.assertEqual((slow["input_tokens"], slow["output_tokens"], slow["cached_tokens"]), (10, 7, 4))
        self.assertEqual((slow["has_tool_calls"], slow["num_tool_calls"]), (True, 1))
        delay = self.engine.chunk_delay_s
        self.assertGreaterEqual(slow["prefill_time_s"], 2 * delay * 0.9)  # role chunk, then the first token
        self.assertGreaterEqual(slow["decode_time_s"], 4 * delay * 0.9)
        self.assertAlmostEqual(slow["tpot_s"], slow["decode_time_s"] / 7)
        self.assertLessEqual(slow["request_started_at"], slow["first_token_at"])
        self.assertLessEqual(slow["first_token_at"], slow["request_ended_at"])
        self.assertTrue(slow["streamed"])

        unstreamed = rows[2]
        self.assertEqual((unstreamed["has_tool_calls"], unstreamed["num_tool_calls"]), (True, 2))
        self.assertIsNone(unstreamed["prefill_time_s"])
        self.assertFalse(unstreamed["streamed"])

    def test_token_cap_counts_generated_tokens_including_compaction(self):
        calls = []
        self.proxy.begin_task(Sampling(1.0, None, 42), example_index=0, token_cap=14, on_token_cap=lambda: calls.append(1))
        post(self.url, {"model": "m", "stream": True, "messages": []})  # 7 generated tokens
        self.assertEqual(calls, [])  # prompt tokens (10) are not counted
        post(self.url, {"model": "m", "stream": True, "messages": COMPACTION_MESSAGES})  # 14: cap reached
        self.assertEqual(calls, [1])
        post(self.url, {"model": "m", "messages": []})
        self.assertEqual(calls, [1])  # signalled once
        self.assertEqual(self.proxy.end_task().output_tokens, 21)

    def test_failed_requests_do_not_count_toward_token_cap(self):
        calls = []
        self.proxy.begin_task(Sampling(1.0, None, 42), example_index=0, token_cap=1, on_token_cap=lambda: calls.append(1))
        with self.assertRaises(urllib.error.HTTPError) as caught:
            post(self.url, {"model": "missing", "messages": []})
        caught.exception.read()
        self.assertEqual(calls, [])

    def test_token_cap_must_be_positive(self):
        with self.assertRaises(ValueError):
            self.proxy.begin_task(Sampling(1.0, None, 42), example_index=0, token_cap=0)

    def test_rows_are_written_as_each_request_ends(self):
        self.proxy.begin_task(Sampling(1.0, None, 42), example_index=0)
        post(self.url, {"model": "m", "stream": True, "messages": []})
        self.assertEqual(len(self.rows()), 1)  # before the Task or the proxy ends

    def test_seed_changes_per_task(self):
        for index, seed in enumerate((42, 43)):
            self.proxy.begin_task(Sampling(1.0, 0.9, seed), example_index=index)
            post(self.url, {"model": "m", "messages": []})
            self.proxy.end_task()
        self.assertEqual([(b["seed"], b["top_p"]) for b in self.engine.bodies], [(42, 0.9), (43, 0.9)])

    def test_other_requests_pass_through_unrecorded(self):
        with urllib.request.urlopen(self.proxy.base_url + "/models", timeout=10) as response:
            self.assertEqual(json.load(response), {"path": "/v1/models"})
        post(self.url, {"model": "m", "messages": []})  # outside a Task: forwarded unchanged
        self.assertNotIn("seed", self.engine.bodies[0])
        self.assertEqual(self.rows(), [])

    def test_late_request_is_recorded_for_the_task_that_sent_it(self):
        # A request still in flight when its Task stops (wall-clock cap) must not
        # be counted toward the next Task.
        self.proxy.begin_task(Sampling(1.0, None, 42), example_index=0)
        sender = threading.Thread(target=post, args=(self.url, {"model": "slow", "messages": []}))
        sender.start()
        while not self.engine.bodies:
            threading.Event().wait(0.01)
        stopped = self.proxy.end_task()
        self.proxy.begin_task(Sampling(1.0, None, 43), example_index=1)
        self.engine.release.set()
        sender.join(10)
        self.assertEqual(self.proxy.end_task().requests, 0)
        self.assertEqual(stopped.requests, 0)  # a snapshot: the late request is not added to it afterwards
        rows = self.rows()
        self.assertEqual([r["example_index"] for r in rows], [0])
        self.assertTrue(rows[0]["finished_after_task_end"])  # the row is the complete record

    def test_upstream_error_status_is_relayed_and_recorded(self):
        self.proxy.begin_task(Sampling(1.0, None, 0), example_index=0)
        with self.assertRaises(urllib.error.HTTPError) as caught:
            post(self.url, {"model": "missing", "messages": []})
        self.assertEqual(caught.exception.code, 404)
        self.assertEqual(caught.exception.read(), b'{"error": "no such model"}')  # also waits for the row
        self.assertEqual(self.proxy.end_task().requests, 0)
        self.assertEqual([r["http_status"] for r in self.rows()], [404])


class UnreachableEngineTests(unittest.TestCase):
    def test_unreachable_engine_is_a_502_row(self):
        with socket.socket() as s:  # a port with nothing listening
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            with RecordingProxy(f"http://127.0.0.1:{port}/v1", detailed_results_path=path) as proxy:
                proxy.begin_task(Sampling(1.0, None, 0), example_index=0)
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    post(proxy.base_url + "/chat/completions", {"model": "m", "messages": []})
                self.assertEqual(caught.exception.code, 502)
                caught.exception.read()  # wait for the response to end, and so for the row
            row = json.loads(path.read_text())
        self.assertEqual(row["http_status"], 502)
        self.assertIn("Upstream request failed", row["error"])


if __name__ == "__main__":
    unittest.main()
