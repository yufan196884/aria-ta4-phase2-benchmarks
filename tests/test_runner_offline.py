"""End-to-end Run with a fake harness agent: no live model or Verifier."""
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from fake_engine import FakeEngine, post

from aria_ta4_phase2.agents.deepseek_harness_agent import HarnessTaskResult
from aria_ta4_phase2.runners import run_putnambench
from aria_ta4_phase2.runners.run_config import resolve_config
from aria_ta4_phase2.serving.request_telemetry import COMPACTION_MARKER
from aria_ta4_phase2.tasks.putnambench_prompt import PROMPT_VERSION, prompt_sha256


class FakeAgent:
    """Stub agent. Problems in ``hang`` block until aborted; ``finish_error`` ends with reason 'error';
    ``engine_down`` raise a transport error."""
    messages: list[str] = []
    kwargs: dict = {}
    hang: set[str] = set()
    engine_down: set[str] = set()
    finish_error: set[str] = set()
    events: list[str] = []
    start_failures = 0  # the next N start() calls inside the Run raise
    model_turns = 0  # streamed model requests each solve() sends through LLM_BASE_URL
    compaction_every = 0  # every k-th of those is a compaction request (0: never)
    solve_delay_s = 0.0  # each solve() sleeps this long before returning
    request_model = "glm"  # model name sent to the fake engine (selects its behaviour)
    result_fields: dict[str, dict] = {}  # problem ID -> HarnessTaskResult fields to override
    instances: list["FakeAgent"] = []
    _lock = threading.Lock()
    _running_now = 0
    max_running_at_once = 0  # most solve() calls in flight at the same moment

    def __init__(self, **kwargs):
        FakeAgent.kwargs = kwargs
        FakeAgent.instances.append(self)
        self.env = kwargs.get("env") or {}
        self.kwargs_dsh_home = str(kwargs.get("dsh_home"))
        self._aborted = threading.Event()
        self.running = False

    def __enter__(self):
        FakeAgent.events.append("start")
        self.running = True
        return self

    def close(self):
        self.running = False

    def start(self):
        if FakeAgent.start_failures:
            FakeAgent.start_failures -= 1
            self.running = False
            raise OSError("dsh binary missing")
        if not self.running:
            FakeAgent.events.append("start")
            self._aborted = threading.Event()
            self.running = True

    def abort(self):
        FakeAgent.events.append("abort")
        self.running = False
        self._aborted.set()

    def solve(self, task_id, prompt):
        with FakeAgent._lock:
            FakeAgent._running_now += 1
            FakeAgent.max_running_at_once = max(FakeAgent.max_running_at_once, FakeAgent._running_now)
        try:
            return self._solve(task_id, prompt)
        finally:
            with FakeAgent._lock:
                FakeAgent._running_now -= 1

    def _solve(self, task_id, prompt):
        if not self.running:
            raise RuntimeError("runtime not running")
        FakeAgent.messages.append(prompt)
        for turn in range(1, FakeAgent.model_turns + 1):
            if self._aborted.is_set():
                raise ConnectionError("DeepSeek Harness runtime closed")
            compact = FakeAgent.compaction_every and turn % FakeAgent.compaction_every == 0
            text = COMPACTION_MARKER + " for this AI coding assistant." if compact else prompt
            post(self.env["LLM_BASE_URL"] + "/chat/completions",
                 {"model": FakeAgent.request_model, "stream": True,
                  "messages": [{"role": "user", "content": text}]})
        if FakeAgent.solve_delay_s:
            self._aborted.wait(FakeAgent.solve_delay_s)
        if task_id in FakeAgent.hang:
            self._aborted.wait(10)
            raise ConnectionError("DeepSeek Harness runtime closed")
        if task_id in FakeAgent.engine_down:
            raise ConnectionError("engine down")
        if task_id in FakeAgent.finish_error:
            return HarnessTaskResult(task_id, "provider returned 500", "error", "s-" + task_id, 2)
        if task_id in FakeAgent.result_fields:
            return replace(HarnessTaskResult(task_id, "```lean\n```", "completed", "s-" + task_id, 3),
                           **FakeAgent.result_fields[task_id])
        return HarnessTaskResult(task_id, "```lean\n```", "completed", "s-" + task_id, 3)


class RunTestCase(unittest.TestCase):
    """A Problem checkout, run config and patched-in stub agent; no live model or Verifier."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        src = root / "pb" / "lean4" / "src"
        src.mkdir(parents=True)
        for name in ("putnam_1962_a1", "putnam_1962_b1", "putnam_1962_a2"):
            (src / f"{name}.lean").write_text(f"theorem {name} : True :=\n  sorry\n", encoding="utf-8")
        (src / "lakefile.lean").write_text("-- not a problem\n", encoding="utf-8")
        patch = root / "patch.yml"
        patch.write_text("- id: x\n", encoding="utf-8")
        self.config = resolve_config({
            "language": "lean4", "n": 3, "model": "glm", "llm_base_url": "http://m:1/v1",
            "verifier_url": "http://v:2", "engine": "vllm", "accelerator": "H100",
            "accelerator_count": 8, "results_root": str(root / "results"),
            "putnambench_root": str(root / "pb"), "harness_patch": str(patch),
        }, {})
        FakeAgent.messages = []
        FakeAgent.kwargs = {}
        FakeAgent.hang = set()
        FakeAgent.engine_down = {"putnam_1962_b1"}
        FakeAgent.finish_error = set()
        FakeAgent.events = []
        FakeAgent.start_failures = 0
        FakeAgent.model_turns = 0
        FakeAgent.compaction_every = 0
        FakeAgent.solve_delay_s = 0.0
        FakeAgent.request_model = "glm"
        FakeAgent.result_fields = {}
        FakeAgent.instances = []
        FakeAgent._running_now = 0
        FakeAgent.max_running_at_once = 0
        self.patches = [
            mock.patch("aria_ta4_phase2.agents.deepseek_harness_agent.DeepSeekHarnessAgent", FakeAgent),
            mock.patch.object(run_putnambench, "putnambench_commit", return_value="abc123"),
            mock.patch.object(run_putnambench, "harness_available", return_value=True),
            mock.patch.dict("os.environ", {}),
            mock.patch("builtins.print"),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self._tmp.cleanup()

    def read_records(self, run_dir):
        return [json.loads(line) for line in (run_dir / "tasks.jsonl").read_text().splitlines()]


class OfflineRunTests(RunTestCase):
    def test_file_mode_persists_submission_and_archives_failed_attempt(self):
        from aria_ta4_phase2.runners import resume_putnambench
        from aria_ta4_phase2.tools.task_workspace import WorkspaceFiles

        def solve(agent, task_id, prompt):
            self.assertIn("mcp__lean__verify_file", prompt)
            files = WorkspaceFiles(Path(agent.env["ARIA_TASK_WORKSPACE"]))
            files.replace("solution.lean", "sorry", "trivial")
            if task_id in FakeAgent.engine_down:
                raise ConnectionError("engine down")
            return HarnessTaskResult(task_id, "SUBMIT", "completed", task_id, 1)

        with mock.patch.object(FakeAgent, "solve", solve):
            run_dir = run_putnambench.run(replace(self.config, agent_mode="file-edit-v1", concurrency=2))
            before = self.read_records(run_dir)
            self.assertEqual(before[0]["status"], "completed")
            self.assertEqual((run_dir / before[0]["submission_path"]).read_text(), before[0]["submitted_source"])
            self.assertNotIn("submission_path", before[2])
            FakeAgent.engine_down.clear()
            resume_putnambench.resume(run_dir)
            after = self.read_records(run_dir)
            self.assertEqual(before[:2], after[:2])
            self.assertNotEqual(before[2]["attempt_id"], after[2]["attempt_id"])
            self.assertTrue((run_dir / "superseded/resume-1" / before[2]["workspace"] / "solution.lean").is_file())
            self.assertEqual(after[2]["status"], "completed")

    def test_run_writes_metadata_and_task_records(self):
        run_dir = run_putnambench.run(self.config)
        self.assertEqual(run_dir.parent.name, "concurrency-1")
        meta = json.loads((run_dir / "metadata.json").read_text())
        self.assertEqual(meta["config"], self.config.to_dict())
        self.assertEqual(meta["putnambench_commit"], "abc123")
        self.assertEqual(meta["prompt_version"], PROMPT_VERSION)
        self.assertEqual(meta["prompt_sha256"], prompt_sha256())
        self.assertEqual(len(meta["harness_patch_sha256"]), 64)
        self.assertEqual(meta["problem_ids"], ["putnam_1962_a1", "putnam_1962_a2", "putnam_1962_b1"])
        records = [json.loads(line) for line in (run_dir / "tasks.jsonl").read_text().splitlines()]
        self.assertEqual([r["status"] for r in records], ["completed", "completed", "error"])
        self.assertIn("theorem putnam_1962_a1 : True :=\n  sorry\n", FakeAgent.messages[0])

    def test_agent_settings_recorded_and_passed_to_harness(self):
        run_dir = run_putnambench.run(self.config)
        settings = json.loads((run_dir / "metadata.json").read_text())["agent_settings"]
        self.assertEqual(settings["verify_lean"]["timeout_s"], 120.0)
        self.assertEqual(settings["sampling"]["temperature"], 1.0)
        self.assertIsNone(settings["sampling"]["top_p"])
        self.assertEqual(settings["context_window"], 1_048_576)
        self.assertTrue(settings["compaction"]["enabled"])
        self.assertEqual(settings["compaction"]["threshold_tokens"], self.config.compaction_threshold_tokens())
        self.assertIsNone(settings["turn_limit"])
        self.assertTrue(settings["thinking"]["enabled"])
        self.assertTrue(settings["thinking"]["reasoning_tokens_counted_as_output"])

        records = [json.loads(line) for line in (run_dir / "tasks.jsonl").read_text().splitlines()]
        self.assertEqual([r["seed"] for r in records], [42, 43, 44])
        self.assertTrue(all("output_tokens" in r["usage"] for r in records))
        self.assertEqual(FakeAgent.kwargs["reasoning_effort"], "high")

        env = FakeAgent.kwargs["env"]
        self.assertEqual(env["LEAN_TOOL_TIMEOUT_S"], "120")
        self.assertEqual(env["LLM_CONTEXT_WINDOW"], "1048576")
        self.assertEqual(env["ARIA_PRESERVE_THINKING"], "true")
        self.assertTrue(env["LLM_BASE_URL"].startswith("http://127.0.0.1:"))  # the recording proxy
        self.assertTrue(env["LLM_BASE_URL"].endswith("/slot/0/v1"))
        self.assertEqual(env["ARIA_TASK_SLOT"], "0")
        self.assertNotIn("LLM_BASE_URL", os.environ)  # per-runtime, not process-wide

    def test_model_requests_recorded_as_detailed_results(self):
        engine = FakeEngine(chunk_delay_s=0)
        self.addCleanup(engine.close)
        FakeAgent.model_turns = 2
        run_dir = run_putnambench.run(replace(self.config, llm_base_url=engine.base_url))
        meta = json.loads((run_dir / "metadata.json").read_text())
        self.assertRegex(meta["detailed_results_file"], r"^detailed-results_putnambench-lean4_\d{8}_\d{6}\.jsonl$")
        rows = [json.loads(line) for line in (run_dir / meta["detailed_results_file"]).read_text().splitlines()]
        # Tasks 0 and 1 send two requests each; task 2 (b1) fails after its two.
        self.assertEqual([(r["example_index"], r["request_index"]) for r in rows],
                         [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)])
        self.assertEqual([r["problem_id"] for r in rows[::2]],
                         ["putnam_1962_a1", "putnam_1962_a2", "putnam_1962_b1"])
        self.assertEqual({r["request_kind"] for r in rows}, {"agent"})
        self.assertEqual([b["seed"] for b in engine.bodies], [42, 42, 43, 43, 44, 44])
        records = [json.loads(line) for line in (run_dir / "tasks.jsonl").read_text().splitlines()]
        self.assertEqual([r["usage"]["requests"] for r in records], [2, 2, 2])
        self.assertEqual(sum(r["output_tokens"] for r in rows), sum(r["usage"]["output_tokens"] for r in records))

    def test_thinking_off_is_passed_to_harness(self):
        run_putnambench.run(replace(self.config, thinking=False))
        self.assertEqual(FakeAgent.kwargs["reasoning_effort"], "off")

    def test_refuses_to_overwrite_run_dir(self):
        stamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
        with mock.patch.object(run_putnambench, "datetime") as fake_dt:
            fake_dt.now.return_value = stamp
            run_putnambench.run(self.config)
            with self.assertRaises(FileExistsError):
                run_putnambench.run(self.config)

    def test_wall_clock_cap_recorded_in_metadata(self):
        run_dir = run_putnambench.run(replace(self.config, wall_clock_cap_s=120))
        meta = json.loads((run_dir / "metadata.json").read_text())
        self.assertEqual(meta["config"]["wall_clock_cap_s"], 120.0)
        self.assertEqual(meta["agent_settings"]["task_budget"]["wall_clock_cap_s"], 120.0)

    def test_task_over_cap_is_exhausted_and_next_task_unaffected(self):
        FakeAgent.hang = {"putnam_1962_a1"}
        run_dir = run_putnambench.run(replace(self.config, wall_clock_cap_s=0.3))
        records = self.read_records(run_dir)
        self.assertEqual([r["status"] for r in records], ["wall_clock_exhausted", "completed", "error"])
        exhausted, after = records[0], records[1]
        self.assertGreaterEqual(exhausted["wall_time_s"], 0.3)
        self.assertLess(exhausted["wall_time_s"], 5)
        self.assertNotIn("error_type", exhausted)
        self.assertNotIn("final_response", exhausted)  # no extra submit turn, nothing to grade
        self.assertIsNone(exhausted["solved"])
        self.assertEqual(after["finish_reason"], "completed")
        # Aborted at the cap, then a fresh runtime started for the next Task.
        self.assertEqual(FakeAgent.events[:3], ["start", "abort", "start"])
        summary = json.loads((run_dir / "run_summary.json").read_text())
        self.assertEqual(summary["status_counts"],
                         {"completed": 1, "wall_clock_exhausted": 1, "token_cap_exhausted": 0, "context_exhausted": 0, "error": 1})

    def test_token_cap_off_by_default_and_recorded(self):
        meta = json.loads((run_putnambench.run(self.config) / "metadata.json").read_text())
        self.assertIsNone(meta["config"]["token_cap"])
        self.assertIsNone(meta["agent_settings"]["task_budget"]["token_cap"])
        capped = run_putnambench.run(replace(self.config, token_cap=10, results_root=self.config.results_root + "2"))
        meta = json.loads((capped / "metadata.json").read_text())
        self.assertEqual(meta["agent_settings"]["task_budget"]["token_cap"], 10)

    def test_reaching_token_cap_stops_task(self):
        engine = FakeEngine(chunk_delay_s=0)  # 7 generated tokens per request
        self.addCleanup(engine.close)
        FakeAgent.model_turns = 1000  # would run far past the cap if not stopped
        FakeAgent.compaction_every = 2
        run_dir = run_putnambench.run(replace(self.config, llm_base_url=engine.base_url, token_cap=10))
        records = self.read_records(run_dir)
        self.assertEqual([r["status"] for r in records], ["token_cap_exhausted"] * 3)
        for record in records:
            self.assertNotIn("final_response", record)  # no extra submit turn
            self.assertNotIn("error_type", record)
            # Reached by the 2nd request (a compaction); stopped before the Harness could send many more.
            self.assertGreaterEqual(record["usage"]["output_tokens"], 14)
            self.assertLessEqual(record["usage"]["requests"], 3)
        meta = json.loads((run_dir / "metadata.json").read_text())
        rows = [json.loads(line) for line in (run_dir / meta["detailed_results_file"]).read_text().splitlines()]
        self.assertEqual([r["request_kind"] for r in rows[:2]], ["agent", "compaction"])
        summary = json.loads((run_dir / "run_summary.json").read_text())
        self.assertEqual(summary["status_counts"],
                         {"completed": 0, "wall_clock_exhausted": 0, "token_cap_exhausted": 3, "context_exhausted": 0, "error": 0})

    def test_task_records_have_timestamps_and_status(self):
        run_dir = run_putnambench.run(self.config)
        records = self.read_records(run_dir)
        for record in records:
            started = datetime.fromisoformat(record["started_at"])
            ended = datetime.fromisoformat(record["ended_at"])
            self.assertIsNotNone(started.tzinfo)
            self.assertLessEqual(started, ended)
            self.assertIn(record["status"], ("completed", "wall_clock_exhausted", "error"))
        self.assertLessEqual(datetime.fromisoformat(records[0]["ended_at"]),
                             datetime.fromisoformat(records[1]["started_at"]))

    def test_infrastructure_failures_are_error_with_type_and_message(self):
        FakeAgent.finish_error = {"putnam_1962_a2"}
        run_dir = run_putnambench.run(self.config)
        records = {r["problem_id"]: r for r in self.read_records(run_dir)}
        raised = records["putnam_1962_b1"]
        self.assertEqual((raised["status"], raised["error_type"], raised["error"]),
                         ("error", "ConnectionError", "engine down"))
        finished = records["putnam_1962_a2"]
        self.assertEqual((finished["status"], finished["error_type"], finished["error"]),
                         ("error", "HarnessFinishError", "provider returned 500"))
        self.assertEqual(records["putnam_1962_a1"]["status"], "completed")
        self.assertNotIn("error_type", records["putnam_1962_a1"])

    def test_runtime_that_will_not_start_is_error(self):
        FakeAgent.start_failures = 1
        records = self.read_records(run_putnambench.run(self.config))
        self.assertEqual((records[0]["status"], records[0]["error_type"], records[0]["error"]),
                         ("error", "OSError", "dsh binary missing"))
        self.assertEqual(records[1]["status"], "completed")

    def test_concurrency_one_runs_tasks_one_at_a_time(self):
        FakeAgent.solve_delay_s = 0.1
        run_dir = run_putnambench.run(self.config)
        self.assertEqual(FakeAgent.max_running_at_once, 1)
        self.assertEqual(len(FakeAgent.instances), self.config.n)
        self.assertEqual({r["slot"] for r in self.read_records(run_dir)}, {0})


class ConcurrentRunTests(RunTestCase):
    """The same stub agent with requested concurrency above 1."""

    def setUp(self):
        super().setUp()
        root = Path(self._tmp.name)
        src = root / "pb" / "lean4" / "src"
        for name in ("putnam_1963_a1", "putnam_1963_a2", "putnam_1963_a3"):
            (src / f"{name}.lean").write_text(f"theorem {name} : True :=\n  sorry\n", encoding="utf-8")
        self.config = replace(self.config, n=6, concurrency=3)

    def test_results_path_has_requested_concurrency(self):
        run_dir = run_putnambench.run(self.config)
        self.assertEqual(run_dir.parent.name, "concurrency-3")
        summary = json.loads((run_dir / "run_summary.json").read_text())
        self.assertEqual(summary["requested_concurrency"], 3)

    def test_tasks_overlap_up_to_requested_concurrency(self):
        FakeAgent.solve_delay_s = 0.3
        run_dir = run_putnambench.run(self.config)
        self.assertEqual(FakeAgent.max_running_at_once, 3)
        records = self.read_records(run_dir)
        self.assertEqual([r["task_index"] for r in records], list(range(6)))  # sorted, though they end out of order
        self.assertEqual({r["slot"] for r in records}, {0, 1, 2})
        self.assertEqual([r["seed"] for r in records], [42 + i for i in range(6)])
        # One runtime per slot, each with its own proxy route, slot label and session store.
        envs = [a.env for a in FakeAgent.instances]
        self.assertEqual(sorted({e["ARIA_TASK_SLOT"] for e in envs}), ["0", "1", "2"])
        self.assertEqual({(r["problem_id"], r["attempt_id"]) for r in records},
                         {(e["ARIA_TASK_ID"], e["ARIA_ATTEMPT_ID"]) for e in envs})
        self.assertEqual(len({e["LLM_BASE_URL"] for e in envs}), 3)
        self.assertEqual(len({a.kwargs_dsh_home for a in FakeAgent.instances}), 6)
        self.assertEqual(len({e["ARIA_TASK_WORKSPACE"] for e in envs}), 6)
        for record in records:
            workspace = run_dir / record["workspace"]
            self.assertIn(record["problem_id"], (workspace / "solution.lean").read_text())
            self.assertGreaterEqual(record["runtime_startup_s"], 0)

    def test_each_task_keeps_its_own_cap_and_status(self):
        FakeAgent.hang = {"putnam_1962_a1"}
        FakeAgent.finish_error = {"putnam_1963_a1"}
        FakeAgent.solve_delay_s = 0.05
        run_dir = run_putnambench.run(replace(self.config, wall_clock_cap_s=0.6))
        records = {r["problem_id"]: r for r in self.read_records(run_dir)}
        self.assertEqual(records["putnam_1962_a1"]["status"], "wall_clock_exhausted")
        self.assertGreaterEqual(records["putnam_1962_a1"]["wall_time_s"], 0.6)
        self.assertEqual(records["putnam_1962_b1"]["status"], "error")
        self.assertEqual(records["putnam_1963_a1"]["error_type"], "HarnessFinishError")
        for pid in ("putnam_1962_a2", "putnam_1963_a2", "putnam_1963_a3"):
            self.assertEqual(records[pid]["status"], "completed", pid)
            self.assertLess(records[pid]["wall_time_s"], 0.6)
        # The hung Task's abort closed only its own slot's runtime: Tasks that ran on the
        # other slots meanwhile (all of them, as it hung for the whole cap) still completed.
        hung = records["putnam_1962_a1"]
        others = [r for r in records.values() if r["slot"] != hung["slot"]]
        self.assertTrue(others)
        self.assertTrue(all(r["ended_at"] < hung["ended_at"] for r in others))
        summary = json.loads((run_dir / "run_summary.json").read_text())
        self.assertEqual(summary["status_counts"],
                         {"completed": 3, "wall_clock_exhausted": 1, "token_cap_exhausted": 0, "context_exhausted": 0, "error": 2})

    def test_requests_and_token_caps_attributed_to_their_own_task(self):
        engine = FakeEngine(chunk_delay_s=0)  # 7 generated tokens per request
        self.addCleanup(engine.close)
        FakeAgent.model_turns = 2
        FakeAgent.solve_delay_s = 0.2  # keep the Tasks overlapping
        run_dir = run_putnambench.run(replace(self.config, llm_base_url=engine.base_url, token_cap=14))
        records = self.read_records(run_dir)
        # Two requests of 7 tokens each reach exactly the cap of 14 for every Task, no more.
        self.assertEqual([r["status"] for r in records], ["token_cap_exhausted"] * 6)
        self.assertEqual([r["usage"]["requests"] for r in records], [2] * 6)
        self.assertEqual([r["usage"]["output_tokens"] for r in records], [14] * 6)
        meta = json.loads((run_dir / "metadata.json").read_text())
        rows = [json.loads(line) for line in (run_dir / meta["detailed_results_file"]).read_text().splitlines()]
        by_task = {}
        for row in rows:
            by_task.setdefault(row["example_index"], []).append(row["request_index"])
        self.assertEqual({i: sorted(v) for i, v in by_task.items()}, {i: [0, 1] for i in range(6)})
        # Each request carried its own Task's seed.
        self.assertEqual(sorted(b["seed"] for b in engine.bodies), sorted([42 + i for i in range(6)] * 2))

    def test_peak_and_average_concurrency_from_a_concurrent_run(self):
        from aria_ta4_phase2.metrics.aggregator import compute_metrics
        FakeAgent.solve_delay_s = 0.3
        run_dir = run_putnambench.run(self.config)
        records = self.read_records(run_dir)
        wall = json.loads((run_dir / "run_summary.json").read_text())["wall_time_s"]
        extras = compute_metrics(n=6, records=records, rows=[], wall_time_s=wall, eval_judge="g",
                                 hardware={}, requested_concurrency=3)["putnambench"]
        self.assertEqual(extras["requested_concurrency"], 3)
        self.assertEqual(extras["peak_task_concurrency"], 3)
        expected = sum(r["wall_time_s"] for r in records) / wall
        self.assertAlmostEqual(extras["average_task_concurrency"], max(1.0, expected))
        self.assertGreater(extras["average_task_concurrency"], 1.5)  # 6 Tasks of 0.3 s in about 0.6 s
        self.assertLessEqual(extras["average_task_concurrency"], 3.0)


if __name__ == "__main__":
    unittest.main()
