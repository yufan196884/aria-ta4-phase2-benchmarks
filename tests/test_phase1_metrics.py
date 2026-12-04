"""Phase 1 metrics formulas on synthetic records, and the four files' schemas against a Phase 1 sample."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from aria_ta4_phase2.metrics import aggregator as agg
from aria_ta4_phase2.metrics.phase1_files import write_phase1_files
from aria_ta4_phase2.runners.run_config import resolve_config
from aria_ta4_phase2.tools.lean_mcp_server import verify_lean_code

SAMPLE = Path(__file__).resolve().parent / "fixtures" / "phase1_sample"
SAMPLE_SUFFIX = "imo-answerbench_20260824_111756"
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def at(seconds):
    return (T0 + timedelta(seconds=seconds)).isoformat()


def request(task, index, *, input_tokens=100, output_tokens=10, prefill=0.5, decode=1.0, tools=0,
            kind="agent", start=0.0, latency=None, status=200, disconnected=False):
    latency = (prefill or 0) + (decode or 0) if latency is None else latency
    return {
        "example_index": task, "request_index": index, "input_tokens": input_tokens,
        "output_tokens": output_tokens, "cached_tokens": 0, "prefill_time_s": prefill,
        "decode_time_s": decode, "tpot_s": decode / output_tokens if decode and output_tokens else None,
        "output_throughput_tok_s": output_tokens / decode if decode else None,
        "has_tool_calls": bool(tools), "num_tool_calls": tools, "finish_reason": "stop",
        "request_kind": kind, "http_status": status, "client_disconnected": disconnected,
        "request_started_at": at(start), "request_ended_at": at(start + latency), "request_latency_s": latency,
    }


def record(task, *, start, wall, status="completed", solved=False, reason=None, slot=None):
    rec = {"task_index": task, "problem_id": f"putnam_1962_a{task + 1}", "status": status,
           "started_at": at(start), "ended_at": at(start + wall), "wall_time_s": wall, "seed": 42 + task,
           "eval_passed": bool(solved), "eval_score": 1.0 if solved else 0.0, "solved": solved,
           "eval_details": {"verdict": "solved" if solved else "not_solved",
                            "reason": reason or ("solved" if solved else "compile_error")}}
    if status == "completed":
        rec["final_response"] = "```lean\n```"
        rec["finish_reason"] = "completed"
    if status == "error":
        rec.update(error_type="ConnectionError", error="engine down", eval_details={"reason": "no_submission"})
    if slot is not None:
        rec["slot"] = slot
    return rec


HARDWARE = {"gpu_type": "H100", "num_gpus": 8}


def metrics(records, rows, n, wall=100.0, calls=None):
    return agg.compute_metrics(n=n, records=records, rows=rows, wall_time_s=wall, eval_judge="g-v1",
                               hardware=HARDWARE, verifier_calls=calls)


class StatisticsTests(unittest.TestCase):
    def test_p99_interpolates_like_phase1(self):
        values = list(range(1, 101))  # 1..100
        self.assertAlmostEqual(agg.p99(values), 99.01)
        self.assertEqual(agg.p99([7.0]), 7.0)
        self.assertIsNone(agg.p99([]))
        self.assertEqual(agg.median([3, 1, 2]), 2.0)

    def test_peak_overlap(self):
        self.assertEqual(agg.peak_overlap([]), 0)
        # Back-to-back intervals do not overlap; nested ones do.
        self.assertEqual(agg.peak_overlap([(T0, T0 + timedelta(1)), (T0 + timedelta(1), T0 + timedelta(2))]), 1)
        self.assertEqual(agg.peak_overlap([(T0, T0 + timedelta(3)), (T0 + timedelta(1), T0 + timedelta(2))]), 2)

    def test_average_concurrency_is_task_seconds_over_wall_clamped_to_one(self):
        self.assertAlmostEqual(agg.average_concurrency([10.0, 20.0, 30.0], 20.0), 3.0)
        self.assertEqual(agg.average_concurrency([10.0, 20.0], 100.0), 1.0)  # gaps between Tasks: clamped
        self.assertEqual(agg.average_concurrency([], 100.0), 1.0)
        self.assertEqual(agg.average_concurrency([5.0], 0.0), 1.0)


class ConcurrencyMetricsTests(unittest.TestCase):
    """Three slots: Tasks 0-2 start together, Task 3 takes slot 0 when Task 0 ends."""

    def setUp(self):
        self.records = [
            record(0, start=0, wall=10.0, slot=0),
            record(1, start=0, wall=30.0, slot=1),
            record(2, start=1, wall=20.0, slot=2),
            record(3, start=10, wall=15.0, slot=0),
        ]
        self.extras = agg.compute_metrics(n=4, records=self.records, rows=[], wall_time_s=30.0, eval_judge="g",
                                          hardware=HARDWARE, requested_concurrency=3)["putnambench"]

    def test_peak_and_average_task_concurrency(self):
        self.assertEqual(self.extras["requested_concurrency"], 3)
        self.assertEqual(self.extras["peak_task_concurrency"], 3)  # Task 3 starts as Task 0 ends
        self.assertAlmostEqual(self.extras["average_task_concurrency"], (10 + 30 + 20 + 15) / 30.0)

    def test_new_fields_leave_phase1_sections_unchanged(self):
        m = agg.compute_metrics(n=4, records=self.records, rows=[], wall_time_s=30.0, eval_judge="g",
                                hardware=HARDWARE, requested_concurrency=3)
        for section in ("performance", "agentic", "quality"):
            self.assertFalse({"peak_task_concurrency", "average_task_concurrency"} & m[section].keys())
        self.assertAlmostEqual(m["performance"]["avg_e2e_latency_s"], 75.0 / 4)

    def test_overlapping_verifier_calls_go_to_their_slots_task(self):
        # At t=12, Tasks 1, 2 and 3 are all running; the slot says whose call it is.
        calls = [{"started_at": at(12), "latency_s": 1.0, "status": "ok", "slot": 2},
                 {"started_at": at(12), "latency_s": 1.0, "status": "ok", "slot": 0},
                 {"started_at": at(5), "latency_s": 1.0, "status": "ok", "slot": 1}]
        self.assertEqual(agg.assign_verifier_calls(calls, self.records), {2: [1.0], 3: [1.0], 1: [1.0]})


class FormulaTests(unittest.TestCase):
    def setUp(self):
        # Task 0: two agent requests and one compaction; task 1: one agent request; task 2: errored, no requests.
        self.rows = [
            request(0, 0, input_tokens=100, output_tokens=10, prefill=0.2, decode=1.0, tools=1, start=0),
            request(0, 1, input_tokens=300, output_tokens=30, prefill=0.4, decode=2.0, tools=2, start=10),
            request(0, 2, input_tokens=500, output_tokens=60, prefill=0.6, decode=3.0, kind="compaction", start=20),
            request(1, 0, input_tokens=200, output_tokens=100, prefill=1.0, decode=4.0, tools=1, start=40),
        ]
        self.records = [
            record(0, start=0, wall=30.0, solved=True),
            record(1, start=40, wall=10.0),
            record(2, start=60, wall=2.0, status="error", solved=False),
        ]
        self.m = metrics(self.records, self.rows, n=4)

    def test_ttft_is_mean_over_all_requests_compaction_included(self):
        self.assertAlmostEqual(self.m["performance"]["ttft"], (0.2 + 0.4 + 0.6 + 1.0) / 4)

    def test_tpot_is_total_decode_over_total_output_tokens(self):
        perf = self.m["performance"]
        self.assertAlmostEqual(perf["decode_time_s"], 10.0)
        self.assertAlmostEqual(perf["tpot"], 10.0 / 200)
        # Not the mean of per-request TPOTs (which would be (0.1 + 0.0667 + 0.05 + 0.04) / 4).
        self.assertNotAlmostEqual(perf["tpot"], (1 / 10 + 2 / 30 + 3 / 60 + 4 / 100) / 4)
        self.assertAlmostEqual(perf["output_throughput_tok_s"], 200 / 10.0)
        # p99 over Tasks of per-Task TPOT: task 0 = 6/100, task 1 = 4/100.
        self.assertAlmostEqual(perf["p99_tpot"], agg.p99([0.06, 0.04]))

    def test_task_latency_excludes_nothing_but_grading(self):
        perf = self.m["performance"]
        self.assertAlmostEqual(perf["avg_e2e_latency_s"], 14.0)
        self.assertAlmostEqual(perf["p50_e2e_latency_s"], 10.0)
        self.assertAlmostEqual(perf["p99_e2e_latency_s"], agg.p99([30.0, 10.0, 2.0]))
        self.assertEqual(perf["e2e_s"], 100.0)
        self.assertAlmostEqual(perf["examples_per_second"], 3 / 100.0)

    def test_tokens_and_tool_calls_per_task(self):
        a = self.m["agentic"]
        self.assertAlmostEqual(a["avg_total_input_tokens"], (900 + 200 + 0) / 3)
        self.assertAlmostEqual(a["avg_total_output_tokens"], (100 + 100 + 0) / 3)
        self.assertAlmostEqual(a["avg_tool_call_count"], (3 + 1 + 0) / 3)
        self.assertAlmostEqual(a["avg_num_requests"], 4 / 3)
        self.assertAlmostEqual(a["avg_max_input_tokens_per_request"], (500 + 200 + 0) / 3)
        self.assertEqual((a["total_input_tokens"], a["total_output_tokens"], a["total_requests"],
                          a["total_tool_calls"]), (1100, 200, 4, 4))
        self.assertAlmostEqual(a["avg_input_tokens_per_request"], 1100 / 4)

    def test_task_success_is_out_of_n_even_for_missing_tasks(self):
        # N = 4 but only three Tasks have records; one is Solved.
        self.assertAlmostEqual(self.m["quality"]["acc"], 1 / 4)
        self.assertEqual(self.m["putnambench"]["solved"], 1)
        self.assertEqual(self.m["putnambench"]["num_tasks"], 4)

    def test_grader_errors_count_as_not_solved(self):
        records = [dict(record(0, start=0, wall=1, solved=True)), dict(record(1, start=2, wall=1), solved=None)]
        m = metrics(records, [], n=2)
        self.assertAlmostEqual(m["quality"]["acc"], 0.5)
        self.assertEqual(m["putnambench"]["grader_errors"], 1)

    def test_putnam_additions(self):
        extras = self.m["putnambench"]
        self.assertEqual(extras["status_counts"],
                         {"completed": 2, "wall_clock_exhausted": 0, "token_cap_exhausted": 0, "context_exhausted": 0, "error": 1})
        tokens = {kind: {k: split[k] for k in ("requests", "input_tokens", "output_tokens")}
                  for kind, split in extras["requests_by_kind"].items()}
        self.assertEqual(tokens, {
            "agent": {"requests": 3, "input_tokens": 600, "output_tokens": 140},
            "compaction": {"requests": 1, "input_tokens": 500, "output_tokens": 60},
        })
        # Compaction expenditure is also reported as latency and failures, exactly once per request.
        for key in ("request_latency_s", "failed_requests", "cancelled_requests", "estimated_output_tokens"):
            self.assertIn(key, extras["requests_by_kind"]["compaction"])
        self.assertEqual(extras["grader_reason_counts"], {"compile_error": 1, "no_submission": 1, "solved": 1})
        self.assertEqual(extras["peak_task_concurrency"], 1)
        self.assertEqual(extras["peak_simultaneous_model_requests"], 1)
        self.assertEqual(extras["average_task_concurrency"], 1.0)  # 42 s of Tasks in 100 s, clamped
        # Tool wait: task 0 = 30 - (1.2 + 2.4 + 3.6), task 1 = 10 - 5, task 2 = 2.
        self.assertAlmostEqual(extras["avg_tool_wait_s"], (22.8 + 5.0 + 2.0) / 3)
        self.assertIsNone(extras["verifier_calls"])  # no log kept

    def test_failed_requests_count_but_do_not_skew_speed(self):
        rows = [request(0, 0, output_tokens=10, prefill=0.5, decode=1.0),
                # Disconnected at the cap: a first token but no usage report.
                request(0, 1, output_tokens=0, input_tokens=0, prefill=0.3, decode=5.0, disconnected=True, start=5),
                # Engine 5xx: no streamed token at all.
                request(0, 2, output_tokens=0, input_tokens=0, prefill=None, decode=None, status=500, start=9)]
        m = metrics([record(0, start=0, wall=10)], rows, n=1)
        self.assertAlmostEqual(m["performance"]["tpot"], 0.1)
        self.assertAlmostEqual(m["performance"]["ttft"], 0.4)
        self.assertEqual(m["agentic"]["total_requests"], 3)
        self.assertEqual(m["putnambench"]["failed_requests"], 2)

    def test_verifier_calls_assigned_to_tasks_by_start_time(self):
        calls = [{"started_at": at(5), "latency_s": 2.0, "status": "lean_errors"},
                 {"started_at": at(25), "latency_s": 4.0, "status": "no_reported_errors"},
                 {"started_at": at(45), "latency_s": 60.0, "status": "tool_error", "error_type": "timeout"}]
        v = metrics(self.records, self.rows, n=4, calls=calls)["putnambench"]["verifier_calls"]
        self.assertEqual(v["total_calls"], 3)
        self.assertAlmostEqual(v["avg_calls_per_task"], (2 + 1 + 0) / 3)
        self.assertAlmostEqual(v["avg_latency_s"], 22.0)
        self.assertAlmostEqual(v["p50_latency_s"], 4.0)
        self.assertEqual(v["timeouts"], 1)

    def test_empty_run(self):
        m = metrics([record(0, start=0, wall=1, status="error")], [], n=1)
        self.assertIsNone(m["performance"]["ttft"])
        self.assertIsNone(m["performance"]["tpot"])
        self.assertEqual(m["quality"]["acc"], 0.0)


class VerifierCallLogTests(unittest.TestCase):
    def test_calls_that_reach_the_verifier_are_logged(self):
        class Client:
            def verify(self, code, custom_id):
                return {"results": [{"response": {"env": 1}}]}

        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "calls.jsonl")
            verify_lean_code("theorem t : True := trivial", Client(), call_log=log)
            verify_lean_code("", Client(), call_log=log)  # invalid input never reaches the Verifier
            entries = [json.loads(line) for line in Path(log).read_text().splitlines()]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["status"], "no_reported_errors")
        self.assertGreaterEqual(entries[0]["latency_s"], 0)
        datetime.fromisoformat(entries[0]["started_at"])
        self.assertNotIn("slot", entries[0])  # no ARIA_TASK_SLOT set

    def test_calls_carry_the_runners_slot(self):
        class Client:
            def verify(self, code, custom_id):
                return {"results": [{"response": {"env": 1}}]}

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"ARIA_TASK_SLOT": "2"}):
            log = os.path.join(tmp, "calls.jsonl")
            verify_lean_code("theorem t : True := trivial", Client(), call_log=log)
            entry = json.loads(Path(log).read_text())
        self.assertEqual(entry["slot"], 2)


def _load_sample():
    def jsonl(kind):
        return [json.loads(line) for line in (SAMPLE / f"{kind}_{SAMPLE_SUFFIX}.jsonl").read_text().splitlines()]
    return {
        "metadata": json.loads((SAMPLE / f"metadata_{SAMPLE_SUFFIX}.json").read_text()),
        "metrics": json.loads((SAMPLE / f"metrics_{SAMPLE_SUFFIX}.json").read_text()),
        "detailed_results": jsonl("detailed-results")[0],
        "output_data": jsonl("output-data")[0],
    }


class Phase1SchemaTests(unittest.TestCase):
    """The four files keep every Phase 1 name, section and field; Putnam fields are only added."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.run_dir = Path(self._tmp.name)
        config = resolve_config({
            "language": "lean4", "n": 3, "model": "glm-5.3-flash", "llm_base_url": "http://m:1/v1",
            "verifier_url": "http://v:2", "engine": "vllm", "accelerator": "H100", "accelerator_count": 8,
            "engine_version": "0.22.0", "precision": "fp8", "rent_usd_per_gpu_hour": 2.5,
        }, {})
        self.suffix = "putnambench-lean4_20260101_000000"
        (self.run_dir / "metadata.json").write_text(json.dumps({
            "config": config.to_dict(), "problem_ids": ["putnam_1962_a1", "putnam_1962_a2", "putnam_1962_a3"],
            "started_at": T0.isoformat(), "detailed_results_file": f"detailed-results_{self.suffix}.jsonl",
            "graded": True, "grading": {"grader_version": "putnambench-lean4-grader-v1"},
        }))
        (self.run_dir / "run_summary.json").write_text(json.dumps({"wall_time_s": 50.0}))
        records = [record(0, start=0, wall=30.0, solved=True), record(1, start=30, wall=5.0, status="error")]
        (self.run_dir / "tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        rows = [request(0, 0, tools=1), request(0, 1, kind="compaction", start=5)]
        for row in rows:
            row["problem_id"] = "putnam_1962_a1"
        (self.run_dir / f"detailed-results_{self.suffix}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows))
        (self.run_dir / "verifier-calls.jsonl").write_text(
            json.dumps({"started_at": at(3), "latency_s": 1.5, "status": "lean_errors"}) + "\n")
        self.paths = write_phase1_files(self.run_dir)
        self.ours = {
            "metadata": json.loads(self.paths["metadata"].read_text()),
            "metrics": json.loads(self.paths["metrics"].read_text()),
            "detailed_results": json.loads(self.paths["detailed_results"].read_text().splitlines()[0]),
            "output_data": json.loads(self.paths["output_data"].read_text().splitlines()[0]),
        }
        self.sample = _load_sample()

    def assert_types_compatible(self, sample, ours, where):
        for key, value in sample.items():
            if value is None or ours[key] is None:
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self.assertIsInstance(ours[key], (int, float), f"{where}.{key}")
            else:
                self.assertIsInstance(ours[key], type(value), f"{where}.{key}")

    def test_phase1_file_names(self):
        self.assertEqual({k: p.name for k, p in self.paths.items()}, {
            "metadata": f"metadata_{self.suffix}.json",
            "metrics": f"metrics_{self.suffix}.json",
            "detailed_results": f"detailed-results_{self.suffix}.jsonl",
            "output_data": f"output-data_{self.suffix}.jsonl",
        })
        for kind, path in self.paths.items():
            sample_name = next(SAMPLE.glob(f"{path.name.split('_')[0]}_*")).name
            self.assertEqual(path.name.replace(self.suffix, SAMPLE_SUFFIX), sample_name, kind)

    def test_json_files_keep_phase1_sections_and_fields(self):
        for kind in ("metadata", "metrics"):
            sample, ours = self.sample[kind], self.ours[kind]
            self.assertLessEqual(set(sample), set(ours), kind)
            for section, fields in sample.items():
                # Phase 1 sections are unchanged: the same fields, none added or dropped.
                self.assertEqual(set(ours[section]), set(fields), f"{kind}.{section}")
                self.assert_types_compatible(fields, ours[section], f"{kind}.{section}")
            self.assertIn("putnambench", set(ours) - set(sample))  # additions live in a new section
        self.assertEqual(set(self.sample["metrics"]),
                         {"performance", "agentic", "quality", "hardware"})

    def test_jsonl_rows_keep_phase1_fields(self):
        for kind in ("detailed_results", "output_data"):
            self.assertLessEqual(set(self.sample[kind]), set(self.ours[kind]), kind)
            self.assert_types_compatible(self.sample[kind], self.ours[kind], kind)

    def test_metric_definitions_in_metadata(self):
        definitions = self.ours["metadata"]["metric_definitions"]
        self.assertIn("ALL model requests", definitions["ttft"])
        for name in ("tpot", "output_throughput_tok_s", "avg_e2e_latency_s", "p99_e2e_latency_s",
                     "tokens_per_task", "tool_calls_per_task", "acc"):
            self.assertIn(name, definitions)

    def test_values(self):
        metrics, metadata = self.ours["metrics"], self.ours["metadata"]
        self.assertAlmostEqual(metrics["quality"]["acc"], 1 / 3)  # out of N = 3, though two Tasks ran
        self.assertEqual(metrics["quality"]["eval_judge"], "putnambench-lean4-grader-v1")
        self.assertEqual(metrics["hardware"]["vllm_version"], "0.22.0")
        self.assertEqual(metrics["putnambench"]["verifier_calls"]["total_calls"], 1)
        # Cost and energy: new sections, hardware label and rent price from the run config.
        self.assertEqual((metrics["cost"]["hardware_label"], metrics["cost"]["rent"]["price_per_gpu_hour_usd"]),
                         ("H100", 2.5))
        self.assertIsNotNone(metrics["cost"]["buy"]["tasks_per_usd"])
        self.assertTrue(metrics["energy"]["is_estimate"])
        for name in ("buy_cost", "rent_cost", "energy", "hardware_catalog"):
            self.assertIn(name, metadata["metric_definitions"])
        env = metadata["system_environment"]
        self.assertEqual((env["dataset"], env["num_examples"], env["timestamp"], env["observed_max_concurrency"]),
                         ("putnambench_lean4", 3, "20260101_000000", 1))
        self.assertEqual(metadata["model_config"], {"model_name": "glm-5.3-flash", "precision": "fp8"})
        rows = [json.loads(line) for line in self.paths["output_data"].read_text().splitlines()]
        self.assertEqual([(r["index"], r["task_id"], r["num_requests"], r["eval_passed"]) for r in rows],
                         [(0, "putnam_1962_a1", 2, True), (1, "putnam_1962_a2", 0, False)])
        self.assertEqual(rows[1]["errors"], ["ConnectionError: engine down"])
        self.assertEqual(rows[1]["finish_reason"], "error")
        self.assertEqual(json.loads(rows[0]["eval_details"])["verdict"], "solved")

    def test_ungraded_run_is_refused(self):
        meta = json.loads((self.run_dir / "metadata.json").read_text())
        del meta["grading"]
        (self.run_dir / "metadata.json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "not graded"):
            write_phase1_files(self.run_dir)


if __name__ == "__main__":
    unittest.main()
