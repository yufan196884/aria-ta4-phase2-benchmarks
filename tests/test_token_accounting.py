"""Prefix-cache and cancelled-request token accounting (issue #35), against the fake engine."""
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse

from fake_engine import TRICKLE_CHUNKS, FakeEngine, post

from aria_ta4_phase2.metrics import aggregator as agg
from aria_ta4_phase2.serving.recording_proxy import RecordingProxy, Sampling
from aria_ta4_phase2.serving.request_telemetry import COMPACTION_MARKER

COMPACTION = [{"role": "user", "content": COMPACTION_MARKER + " for this AI coding assistant."}]


def disconnect_after_first_chunk(url, body):
    """POST ``body`` over a raw socket, read the first streamed bytes, then hang up (a stopped Task)."""
    parts = urllib.parse.urlsplit(url)
    data = json.dumps(body).encode()
    with socket.create_connection((parts.hostname, parts.port), timeout=10) as sock:
        sock.sendall(f"POST {parts.path} HTTP/1.0\r\nHost: x\r\nContent-Type: application/json\r\n"
                     f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
        received = b""
        while b"data:" not in received:
            chunk = sock.recv(4096)
            if not chunk:
                break
            received += chunk


class ProxyAccountingTests(unittest.TestCase):
    continuous = False

    def setUp(self):
        self.engine = FakeEngine(chunk_delay_s=0.02)
        self._tmp = tempfile.TemporaryDirectory()
        self.rows_path = Path(self._tmp.name) / "detailed-results_x.jsonl"
        self.proxy = RecordingProxy(self.engine.base_url, detailed_results_path=self.rows_path,
                                    continuous_usage_stats=self.continuous).__enter__()
        self.url = self.proxy.base_url + "/chat/completions"

    def tearDown(self):
        self.proxy.__exit__(None, None, None)
        self.engine.close()
        self._tmp.cleanup()

    def rows(self, count=None, timeout=5.0):
        deadline = time.monotonic() + timeout
        while True:
            text = self.rows_path.read_text() if self.rows_path.exists() else ""
            rows = [json.loads(line) for line in text.splitlines()]
            if count is None or len(rows) >= count or time.monotonic() > deadline:
                return rows
            time.sleep(0.02)

    def stream(self, model, messages=()):
        return post(self.url, {"model": model, "stream": True, "messages": list(messages)})


class CacheCountTests(ProxyAccountingTests):
    def test_missing_zero_and_positive_cache_counts_are_distinguished(self):
        self.proxy.begin_task(Sampling(1.0, None, 42), example_index=0)
        for model in ("nocache", "zerocache", "m"):
            self.stream(model)
        usage = self.proxy.end_task()
        rows = self.rows()
        # Phase 1 field stays an int; the new flag says whether 0 means "no hit" or "unknown".
        self.assertEqual([(r["cached_tokens"], r["cached_tokens_reported"]) for r in rows],
                         [(0, False), (0, True), (4, True)])
        self.assertEqual((usage.cached_tokens, usage.requests_cached_tokens_unavailable), (4, 1))

        totals = agg.task_totals(rows)[0]
        accounting = agg.token_accounting([totals])["cached_tokens"]
        self.assertEqual(accounting["requests_reported"], 2)
        self.assertEqual(accounting["requests_unavailable"], 1)
        self.assertEqual(accounting["total_reported"], 4)
        self.assertEqual(accounting["hit_rate_over_reported_requests"], 4 / 20)  # the unknown request excluded
        self.assertFalse(accounting["complete"])


class CancelledRequestTests(ProxyAccountingTests):
    def test_disconnected_request_is_kept_and_estimated(self):
        self.proxy.begin_task(Sampling(1.0, None, 42), example_index=0)
        disconnect_after_first_chunk(self.url, {"model": "trickle", "stream": True, "messages": []})
        (row,) = self.rows(1)
        self.assertTrue(row["client_disconnected"])
        self.assertEqual(row["request_outcome"], "cancelled")
        self.assertEqual(row["usage_status"], "estimated")
        self.assertGreaterEqual(row["estimated_output_tokens"], 1)
        self.assertLess(row["estimated_output_tokens"], TRICKLE_CHUNKS)  # the engine stopped early
        self.assertEqual(row["output_tokens"], 0)  # Phase 1 field: engine-reported only
        usage = self.proxy.end_task()
        self.assertEqual(usage.cancelled_requests, 1)
        self.assertEqual(usage.cancelled_output_tokens_estimated, row["estimated_output_tokens"])
        self.assertEqual(usage.generated_tokens, row["estimated_output_tokens"])

        accounting = agg.token_accounting([agg.task_totals([row])[0]])
        self.assertEqual(accounting["output_tokens_completed_exact"], 0)
        self.assertEqual(accounting["output_tokens_cancelled_estimated"], row["estimated_output_tokens"])
        self.assertEqual(accounting["output_tokens_total_provenance"], "includes_estimates")
        self.assertEqual(accounting["requests"]["cancelled"], 1)

    def test_broken_upstream_is_cancelled_not_completed(self):
        self.proxy.begin_task(Sampling(1.0, None, 42), example_index=0)
        self.stream("broken")
        (row,) = self.rows(1)
        self.assertEqual(row["request_outcome"], "cancelled")
        self.assertIn("without [DONE]", row["error"])
        self.assertEqual((row["usage_status"], row["estimated_output_tokens"]), ("estimated", 2))

    def test_estimated_tokens_count_toward_the_token_cap(self):
        hits = []
        self.proxy.begin_task(Sampling(1.0, None, 42), example_index=0, token_cap=8,
                              on_token_cap=lambda: hits.append(1))
        self.stream("m")  # 7 exact
        self.assertEqual(hits, [])
        self.stream("broken")  # +2 estimated
        self.rows(2)
        self.assertEqual(hits, [1])

    def test_failed_request_is_not_cancelled(self):
        self.proxy.begin_task(Sampling(1.0, None, 42), example_index=0)
        with self.assertRaises(urllib.error.HTTPError) as caught:
            post(self.url, {"model": "missing", "messages": []})
        caught.exception.read()
        (row,) = self.rows(1)
        self.assertEqual((row["request_outcome"], row["usage_status"]), ("failed", "missing"))
        usage = self.proxy.end_task()
        self.assertEqual((usage.failed_requests, usage.cancelled_requests, usage.requests_without_usage), (1, 0, 0))
        totals = agg.task_totals([row])[0]
        self.assertEqual(totals.requests_missing_usage, 0)  # an HTTP error generated nothing


class ContinuousUsageTests(ProxyAccountingTests):
    continuous = True

    def test_disconnected_request_is_measured_from_engine_usage(self):
        self.proxy.begin_task(Sampling(1.0, None, 42), example_index=0)
        disconnect_after_first_chunk(self.url, {"model": "trickle", "stream": True, "messages": []})
        (row,) = self.rows(1)
        self.assertEqual(self.engine.bodies[0]["stream_options"],
                         {"include_usage": True, "continuous_usage_stats": True})
        self.assertEqual(row["usage_status"], "partial")
        self.assertGreaterEqual(row["output_tokens"], 1)  # measured by the engine, not estimated
        self.assertIsNone(row["estimated_output_tokens"])
        usage = self.proxy.end_task()
        self.assertEqual(usage.cancelled_output_tokens_measured, row["output_tokens"])
        self.assertEqual(usage.output_tokens, 0)  # completed-request total unchanged

    def test_repeated_usage_on_a_completed_stream_is_counted_once(self):
        self.proxy.begin_task(Sampling(1.0, None, 42), example_index=0)
        self.stream("trickle")
        (row,) = self.rows(1)
        self.assertEqual((row["usage_status"], row["output_tokens"]), ("exact", TRICKLE_CHUNKS))
        self.assertEqual(self.proxy.end_task().output_tokens, TRICKLE_CHUNKS)


class LateCompactionAndConcurrencyTests(ProxyAccountingTests):
    def test_late_usage_counts_once_for_the_task_that_sent_it(self):
        self.proxy.begin_task(Sampling(1.0, None, 42), example_index=0)
        sender = threading.Thread(target=post, args=(self.url, {"model": "slow", "messages": []}))
        sender.start()
        while not self.engine.bodies:
            time.sleep(0.01)
        snapshot = self.proxy.end_task()
        self.proxy.begin_task(Sampling(1.0, None, 43), example_index=1)
        self.engine.release.set()
        sender.join(10)
        self.stream("m")
        next_task = self.proxy.end_task()
        rows = self.rows(2)
        self.assertEqual(snapshot.output_tokens, 0)
        self.assertEqual(next_task.output_tokens, 7)  # the late request never counts toward Task 1
        late = [r for r in rows if r["example_index"] == 0]
        self.assertEqual(len(late), 1)
        self.assertTrue(late[0]["finished_after_task_end"])
        totals = agg.task_totals(rows)
        self.assertEqual((totals[0].output_tokens, totals[1].output_tokens), (7, 7))  # once each
        self.assertEqual(totals[0].late_requests, 1)

    def test_compaction_requests_are_counted_and_tagged(self):
        self.proxy.begin_task(Sampling(1.0, None, 42), example_index=0)
        self.stream("m")
        self.stream("m", COMPACTION)
        usage = self.proxy.end_task()
        self.assertEqual((usage.requests, usage.compaction_requests, usage.output_tokens), (2, 1, 14))
        by_kind = agg.task_totals(self.rows())[0].by_kind
        self.assertEqual((by_kind["agent"]["output_tokens"], by_kind["compaction"]["output_tokens"]), (7, 7))
        self.assertGreater(by_kind["compaction"]["request_latency_s"], 0)

    def test_concurrent_tasks_are_attributed_by_slot_not_by_engine_counters(self):
        self.proxy.begin_task(Sampling(1.0, None, 42), example_index=0, slot=0)
        self.proxy.begin_task(Sampling(1.0, None, 43), example_index=1, slot=1)
        threads = [threading.Thread(target=post, args=(self.proxy.base_url_for(slot) + "/chat/completions",
                                                       {"model": model, "stream": True, "messages": []}))
                   for slot, model in ((0, "m"), (1, "nocache"), (1, "m"))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        a, b = self.proxy.end_task(0), self.proxy.end_task(1)
        self.assertEqual((a.output_tokens, b.output_tokens), (7, 14))
        self.assertEqual((a.requests_cached_tokens_unavailable, b.requests_cached_tokens_unavailable), (0, 1))
        totals = agg.task_totals(self.rows(3))
        self.assertEqual((totals[0].output_tokens_total, totals[1].output_tokens_total), (7, 14))


class UsageSchemaProbeTests(unittest.TestCase):
    """scripts/probe_usage_schema.py marks fields the engine does not return as unavailable, never zero."""

    @classmethod
    def setUpClass(cls):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import probe_usage_schema
        cls.probe = staticmethod(probe_usage_schema.probe)

    def setUp(self):
        self.engine = FakeEngine(chunk_delay_s=0, version="0.22.1")
        self.addCleanup(self.engine.close)

    def test_engine_with_cache_details(self):
        report = self.probe(self.engine.base_url, "m")
        self.assertTrue(report["include_usage"]["available"])
        self.assertEqual(report["cached_tokens"]["repeated_prefix"], {"available": True, "value": 4})
        self.assertTrue(report["cached_tokens"]["prefix_cache_hit_observed"])
        self.assertEqual(report["reasoning_tokens"], {"available": True, "value": 5})
        self.assertFalse(report["continuous_usage_stats"]["available"])  # this fake model ignores it
        self.assertEqual(report["engine"]["version"], "0.22.1")
        self.assertEqual(self.engine.bodies[1]["stream_options"],
                         {"include_usage": True, "continuous_usage_stats": True})

    def test_engine_without_cache_details_is_unavailable_not_zero(self):
        report = self.probe(self.engine.base_url, "nocache")
        self.assertEqual(report["cached_tokens"]["first_request"], {"available": False, "value": None})
        self.assertFalse(report["cached_tokens"]["prefix_cache_hit_observed"])
        self.assertFalse(report["reasoning_tokens"]["available"])

    def test_continuous_usage_detected(self):
        report = self.probe(self.engine.base_url, "trickle")
        self.assertTrue(report["continuous_usage_stats"]["available"])


class AggregatorAccountingTests(unittest.TestCase):
    def test_exact_totals_and_phase1_fields_unchanged(self):
        rows = [
            {"example_index": 0, "input_tokens": 100, "output_tokens": 10, "cached_tokens": 50,
             "request_outcome": "completed", "usage_status": "exact", "cached_tokens_reported": True,
             "finish_reason": "stop", "http_status": 200},
            {"example_index": 0, "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0,
             "request_outcome": "completed", "usage_status": "missing", "cached_tokens_reported": False,
             "http_status": 200},
        ]
        m = agg.compute_metrics(n=1, records=[{"task_index": 0, "wall_time_s": 1.0, "status": "completed"}],
                                rows=rows, wall_time_s=1.0, eval_judge="g", hardware={"gpu_type": "H100",
                                                                                      "num_gpus": 8})
        self.assertEqual(m["agentic"]["total_output_tokens"], 10)
        self.assertEqual(m["agentic"]["total_cached_tokens"], 50)
        accounting = m["putnambench"]["token_accounting"]
        self.assertEqual(accounting["output_tokens_total"], 10)
        self.assertEqual(accounting["output_tokens_total_provenance"], "exact")
        self.assertFalse(accounting["output_tokens_total_complete"])  # one request reported no usage
        self.assertEqual(accounting["requests"]["missing_usage"], 1)

    def test_rows_from_before_the_new_fields_are_inferred(self):
        old = [{"example_index": 0, "output_tokens": 5, "usage_reported": True, "http_status": 200},
               {"example_index": 0, "output_tokens": 0, "usage_reported": False, "client_disconnected": True,
                "http_status": 200},
               {"example_index": 0, "output_tokens": 0, "usage_reported": False, "http_status": 500}]
        totals = agg.task_totals(old)[0]
        self.assertEqual((totals.completed_requests, totals.cancelled_requests, totals.http_failed_requests),
                         (1, 1, 1))
        self.assertEqual((totals.output_tokens_exact, totals.requests_missing_usage), (5, 1))


if __name__ == "__main__":
    unittest.main()
