"""Serving-engine telemetry: Prometheus snapshots and the engine adapters; no live engine."""
from dataclasses import replace
import json
import unittest
from unittest import mock

from fake_engine import FakeEngine
import test_resume
from test_runner_offline import FakeAgent, RunTestCase

from aria_ta4_phase2.metrics.phase1_files import phase1_paths
from aria_ta4_phase2.runners import resume_putnambench, run_putnambench
from aria_ta4_phase2.runners.grade_putnambench import grade_run
from aria_ta4_phase2.runners.run_config import resolve_config
from aria_ta4_phase2.serving import engine_telemetry as et


def vllm_metrics(k, *, running=0):
    """vLLM-style metrics after the k-th scrape: every scrape adds 100 prompt and 10 generation tokens,
    and two requests with TTFTs 0.05 s and 0.5 s."""
    return f"""# HELP vllm:prompt_tokens_total Number of prefill tokens processed.
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{{engine="0",model_name="glm"}} {1000 + 100 * k}.0
vllm:prompt_tokens_created{{engine="0",model_name="glm"}} 1.7e9
vllm:generation_tokens_total{{engine="0",model_name="glm"}} {50 + 10 * k}.0
vllm:request_success_total{{engine="0",finished_reason="stop",model_name="glm"}} {2 * k}.0
vllm:request_success_total{{engine="0",finished_reason="length",model_name="glm"}} 0.0
vllm:num_requests_running{{engine="0",model_name="glm"}} {running}.0
vllm:kv_cache_usage_perc{{engine="0",model_name="glm"}} 0.{k}
vllm:time_to_first_token_seconds_bucket{{engine="0",le="0.1",model_name="glm"}} {k}.0
vllm:time_to_first_token_seconds_bucket{{engine="0",le="1.0",model_name="glm"}} {2 * k}.0
vllm:time_to_first_token_seconds_bucket{{engine="0",le="+Inf",model_name="glm"}} {2 * k}.0
vllm:time_to_first_token_seconds_count{{engine="0",model_name="glm"}} {2 * k}.0
vllm:time_to_first_token_seconds_sum{{engine="0",model_name="glm"}} {0.55 * k}
"""


MODELS = {"object": "list", "data": [{"id": "other", "max_model_len": 4096},
                                     {"id": "glm", "max_model_len": 1_048_576}]}


class PrometheusParsingTests(unittest.TestCase):
    def test_parses_labels_values_and_skips_comments(self):
        text = ('# TYPE x counter\n'
                'x_total{a="1",b="with, comma and \\"quote\\""} 3.5 1700000000000\n'
                'up 1\n'
                'h_bucket{le="+Inf"} +Inf\n'
                'not a sample line\n')
        samples = et.parse_prometheus(text)
        self.assertEqual(samples[0], ("x_total", {"a": "1", "b": 'with, comma and \\"quote\\"'}, 3.5))
        self.assertEqual(samples[1], ("up", {}, 1.0))
        self.assertEqual(samples[2][2], float("inf"))
        self.assertEqual(len(samples), 3)

    def test_values_are_combined_over_label_sets(self):
        snap = et.Snapshot(vllm_metrics(3))
        self.assertEqual(snap.combined("vllm:request_success_total"), 6.0)  # stop + length
        self.assertIsNone(snap.combined("vllm:missing_total"))


class VllmAdapterTests(unittest.TestCase):
    def test_headline_is_after_minus_before_and_gauges_peak(self):
        snaps = [et.Snapshot(vllm_metrics(1)), et.Snapshot(vllm_metrics(2, running=5)),
                 et.Snapshot(vllm_metrics(4))]
        head = et.VLLM.session_headline(snaps)
        c = head["counters"]
        self.assertEqual((c["prompt_tokens"], c["generation_tokens"], c["requests_finished"]), (300, 30, 6))
        self.assertIsNone(c["preemptions"])  # not exposed by this engine build
        ttft = head["histograms"]["time_to_first_token_s"]
        self.assertEqual(ttft["count"], 6)
        self.assertAlmostEqual(ttft["mean"], 0.275)
        self.assertEqual(ttft["buckets"], {"0.1": 3, "1.0": 6, "+Inf": 6})
        self.assertEqual(head["gauges_peak"]["requests_running"], 5)
        self.assertAlmostEqual(head["gauges_peak"]["kv_cache_usage"], 0.4)
        self.assertEqual(head["metric_names"]["prompt_tokens"], "vllm:prompt_tokens_total")
        self.assertEqual(head["counter_resets"], [])

    def test_counter_reset_gives_null_not_a_negative_delta(self):
        head = et.VLLM.session_headline([et.Snapshot(vllm_metrics(5)), et.Snapshot(vllm_metrics(1))])
        self.assertIsNone(head["counters"]["prompt_tokens"])
        self.assertIsNone(head["histograms"]["time_to_first_token_s"])
        self.assertIn("prompt_tokens", head["counter_resets"])

    def test_older_metric_names_are_a_fallback(self):
        text = 'vllm:gpu_cache_usage_perc{model_name="glm"} 0.7\n'
        head = et.VLLM.session_headline([et.Snapshot(text), et.Snapshot(text)])
        self.assertEqual(head["metric_names"]["kv_cache_usage"], "vllm:gpu_cache_usage_perc")
        self.assertEqual(head["gauges_peak"]["kv_cache_usage"], 0.7)

    def test_context_length_from_models_endpoint(self):
        calls = []

        def fetch(url, timeout):
            calls.append(url)
            return json.dumps(MODELS)
        self.assertEqual(et.VLLM.context_length("http://e:8000/v1/", "glm", fetch), 1_048_576)
        self.assertEqual(calls, ["http://e:8000/v1/models"])
        self.assertEqual(et.VLLM.context_length("http://e/v1", "unlisted", fetch), 4096)  # the only model served

    def test_context_length_unavailable_is_none(self):
        def down(url, timeout):
            raise OSError("refused")
        self.assertIsNone(et.VLLM.context_length("http://e/v1", "glm", down))
        self.assertIsNone(et.VLLM.context_length("http://e/v1", "glm", lambda u, t: '{"data": [{"id": "glm"}]}'))

    def test_adapter_is_chosen_by_engine_name(self):
        self.assertIs(et.adapter_for("vLLM"), et.VLLM)
        self.assertIsNone(et.adapter_for("sglang"))  # not written yet


class ConfigTests(unittest.TestCase):
    BASE = {"language": "lean4", "n": 1, "model": "m", "llm_base_url": "http://m/v1", "verifier_url": "http://v",
            "engine": "vllm", "accelerator": "H100", "accelerator_count": 1}

    def test_off_by_default(self):
        config = resolve_config(self.BASE, {})
        self.assertIsNone(config.engine_metrics_url)
        self.assertIsNone(et.describe(config))

    def test_validation(self):
        with self.assertRaises(ValueError):
            resolve_config({**self.BASE, "engine_metrics_url": "host:8000/metrics"}, {})
        with self.assertRaises(ValueError):
            resolve_config({**self.BASE, "engine_metrics_interval_s": 5}, {})
        with self.assertRaises(ValueError):
            resolve_config({**self.BASE, "engine_metrics_url": "http://h/metrics", "engine_metrics_interval_s": 0}, {})
        config = resolve_config({**self.BASE}, {"engine_metrics_url": "http://h/metrics",
                                                "engine_metrics_interval_s": "30"})
        self.assertEqual(config.engine_metrics_interval_s, 30.0)


class RunTelemetryTests(RunTestCase):
    def setUp(self):
        super().setUp()
        self.engine = FakeEngine(chunk_delay_s=0, metrics=vllm_metrics, models=MODELS)
        self.addCleanup(self.engine.close)
        self.config = replace(self.config, llm_base_url=self.engine.base_url)

    def index(self, run_dir):
        return [json.loads(line) for line in (run_dir / "engine-metrics" / "snapshots.jsonl").read_text().splitlines()]

    def test_no_metrics_url_runs_without_snapshots(self):
        run_dir = run_putnambench.run(self.config)
        self.assertFalse((run_dir / "engine-metrics").exists())
        self.assertIsNone(json.loads((run_dir / "metadata.json").read_text())["engine_telemetry"])
        self.assertEqual(self.engine.scrapes, 0)

    def test_snapshots_before_and_after_saved_raw(self):
        run_dir = run_putnambench.run(replace(self.config, engine_metrics_url=self.engine.metrics_url))
        index = self.index(run_dir)
        self.assertEqual([(r["session"], r["label"]) for r in index], [("run", "before"), ("run", "after")])
        self.assertEqual((run_dir / "engine-metrics" / index[0]["file"]).read_text(), vllm_metrics(0))
        self.assertEqual((run_dir / "engine-metrics" / index[1]["file"]).read_text(), vllm_metrics(1))
        meta = json.loads((run_dir / "metadata.json").read_text())["engine_telemetry"]
        self.assertEqual((meta["adapter"], meta["metrics_url"]), ("vllm", self.engine.metrics_url))
        self.assertEqual(meta["engine_context_length"], 1_048_576)
        self.assertTrue(meta["context_window_matches"])
        # The Phase 1 fields are untouched: the config's context window is still what the Run used.
        self.assertEqual(meta["engine_context_length"],
                         json.loads((run_dir / "metadata.json").read_text())["agent_settings"]["context_window"])

    def test_interval_snapshots(self):
        FakeAgent.solve_delay_s = 0.15
        run_dir = run_putnambench.run(replace(self.config, engine_metrics_url=self.engine.metrics_url,
                                              engine_metrics_interval_s=0.05))
        labels = [r["label"] for r in self.index(run_dir)]
        self.assertEqual((labels[0], labels[-1]), ("before", "after"))
        self.assertGreaterEqual(labels.count("interval"), 3)
        self.assertEqual([r["seq"] for r in self.index(run_dir)], list(range(len(labels))))

    def test_unreachable_metrics_endpoint_does_not_fail_the_run(self):
        run_dir = run_putnambench.run(replace(self.config, engine_metrics_url="http://127.0.0.1:9/metrics"))
        self.assertEqual(len(self.read_records(run_dir)), 3)
        index = self.index(run_dir)
        self.assertEqual(len(index), 2)
        self.assertTrue(all(r["file"] is None and r["error"] for r in index))
        summary = et.summarize(run_dir, json.loads((run_dir / "metadata.json").read_text()))
        self.assertEqual((summary["snapshots"], summary["failed_scrapes"], summary["total"]), (0, 2, None))

    def test_another_engine_plugs_in_without_runner_change(self):
        def sglang_like(k):
            return f'sglang:prompt_tokens_total{{model_name="glm"}} {7 * k}\n'

        class ModelInfoAdapter(et.EngineTelemetryAdapter):
            def context_length(self, llm_base_url, model, fetch=et.http_get):
                return 2048
        et.register_adapter(ModelInfoAdapter(
            engine="fakeengine", counters={"prompt_tokens": et.Metric(("sglang:prompt_tokens_total",))}))
        self.addCleanup(et.unregister_adapter, "fakeengine")
        self.engine.metrics = sglang_like
        run_dir = run_putnambench.run(replace(self.config, engine="fakeengine",
                                              engine_metrics_url=self.engine.metrics_url))
        run_meta = json.loads((run_dir / "metadata.json").read_text())
        self.assertEqual(run_meta["engine_telemetry"]["adapter"], "fakeengine")
        self.assertEqual(run_meta["engine_telemetry"]["engine_context_length"], 2048)
        self.assertFalse(run_meta["engine_telemetry"]["context_window_matches"])
        summary = et.summarize(run_dir, run_meta)
        self.assertEqual(summary["total"]["counters"], {"prompt_tokens": 7})

    def test_engine_without_adapter_keeps_raw_snapshots_only(self):
        run_dir = run_putnambench.run(replace(self.config, engine="unknown-engine",
                                              engine_metrics_url=self.engine.metrics_url))
        run_meta = json.loads((run_dir / "metadata.json").read_text())
        self.assertIsNone(run_meta["engine_telemetry"]["adapter"])
        self.assertIsNone(run_meta["engine_telemetry"]["engine_context_length"])
        self.assertEqual(len(self.index(run_dir)), 2)
        summary = et.summarize(run_dir, run_meta)
        self.assertEqual((summary["adapter"], summary["sessions"], summary["snapshots"]), (None, [], 2))


class ResumeTelemetryTests(RunTestCase):
    """test_resume's scenario (b1 errors, then is resumed) with a metrics endpoint."""
    original_run = test_resume.ResumeTests.original_run
    meta = test_resume.ResumeTests.meta

    def setUp(self):
        super().setUp()
        self.engine = FakeEngine(chunk_delay_s=0, metrics=vllm_metrics, models=MODELS)
        self.addCleanup(self.engine.close)
        FakeAgent.model_turns = 1
        FakeAgent.hang = {"putnam_1962_a2"}
        self.config = replace(self.config, llm_base_url=self.engine.base_url, wall_clock_cap_s=0.3,
                              engine_metrics_url=self.engine.metrics_url)
        self.patches.append(mock.patch.object(resume_putnambench.run_putnambench, "putnambench_commit",
                                              return_value="abc123"))
        self.patches[-1].start()

    def test_each_session_snapshotted_and_phase1_section_totals_them(self):
        run_dir = self.original_run()
        resume_putnambench.resume(run_dir)
        index = [json.loads(line) for line in (run_dir / "engine-metrics" / "snapshots.jsonl").read_text().splitlines()]
        self.assertEqual([(r["session"], r["label"]) for r in index],
                         [("run", "before"), ("run", "after"), ("resume-1", "before"), ("resume-1", "after")])
        self.assertEqual(self.meta(run_dir)["resumes"][0]["engine_metrics_url"], self.engine.metrics_url)

        grade_run(run_dir, "http://grader", compile_fn=test_resume.no_compile, log=lambda _: None)
        paths = phase1_paths(run_dir, self.meta(run_dir))
        metrics = json.loads(paths["metrics"].read_text())
        section = metrics["engine_telemetry"]
        self.assertEqual([s["session"] for s in section["sessions"]], ["run", "resume-1"])
        self.assertEqual(section["total"]["counters"]["prompt_tokens"], 200)  # one scrape apart per session
        self.assertEqual(section["total"]["histograms"]["time_to_first_token_s"]["count"], 4)
        self.assertEqual(section["engine_context_length"], 1_048_576)
        # Phase 1 sections do not carry any of it.
        for name in ("performance", "agentic", "quality"):
            self.assertNotIn("engine_telemetry", metrics[name])
        phase1_meta = json.loads(paths["metadata"].read_text())
        self.assertEqual(phase1_meta["putnambench"]["engine_telemetry"]["adapter"], "vllm")

    def test_metrics_endpoint_can_move_on_resume(self):
        run_dir = self.original_run()
        resume_putnambench.resume(run_dir, engine_metrics_url="http://127.0.0.1:9/metrics")
        index = [json.loads(line) for line in (run_dir / "engine-metrics" / "snapshots.jsonl").read_text().splitlines()]
        self.assertTrue(all(r["error"] for r in index if r["session"] == "resume-1"))
        section = et.summarize(run_dir, self.meta(run_dir))
        self.assertEqual([s["session"] for s in section["sessions"]], ["run"])


if __name__ == "__main__":
    unittest.main()
