"""Resuming a Run with the fake harness agent: only errored and never-started Tasks are re-run."""
from dataclasses import replace
from datetime import datetime, timedelta
import json
from pathlib import Path
import unittest
from unittest import mock

from fake_engine import FakeEngine
from test_runner_offline import FakeAgent, RunTestCase

from aria_ta4_phase2.metrics.phase1_files import VERIFIER_CALL_LOG, phase1_paths, write_phase1_files
from aria_ta4_phase2.runners import resume_putnambench, run_putnambench
from aria_ta4_phase2.runners.grade_putnambench import grade_run
from aria_ta4_phase2.tasks.putnambench import Problem


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def no_compile(code, problem_id):
    raise AssertionError("the fake agent's submissions never reach the Verifier")


class ResumeTests(RunTestCase):
    """a1 completes, a2 hits the wall-clock cap, b1 errors (engine down) in the original Run."""

    def setUp(self):
        super().setUp()
        self.engine = FakeEngine(chunk_delay_s=0)
        self.addCleanup(self.engine.close)
        FakeAgent.model_turns = 1
        FakeAgent.hang = {"putnam_1962_a2"}
        self.config = replace(self.config, llm_base_url=self.engine.base_url, wall_clock_cap_s=0.3)
        self.patches.append(mock.patch.object(resume_putnambench.run_putnambench, "putnambench_commit",
                                              return_value="abc123"))
        self.patches[-1].start()

    def original_run(self):
        run_dir = run_putnambench.run(self.config)
        self.assertEqual([r["status"] for r in self.read_records(run_dir)],
                         ["completed", "wall_clock_exhausted", "error"])
        FakeAgent.engine_down = set()
        FakeAgent.messages = []
        return run_dir

    def meta(self, run_dir):
        return json.loads((run_dir / "metadata.json").read_text())

    def test_reruns_only_errored_task_and_keeps_the_others(self):
        run_dir = self.original_run()
        before = self.read_records(run_dir)
        entry = resume_putnambench.resume(run_dir)

        # Only b1 ran again, from scratch, with its own seed.
        self.assertEqual(len(FakeAgent.messages), 1)
        self.assertIn("putnam_1962_b1", FakeAgent.messages[0])
        self.assertEqual(self.engine.bodies[-1]["seed"], 44)
        records = self.read_records(run_dir)
        self.assertEqual(records[:2], before[:2])  # completed and wall_clock_exhausted untouched
        retried = records[2]
        self.assertEqual((retried["task_index"], retried["status"], retried["retries"]), (2, "completed", 1))
        self.assertEqual(retried["previous_errors"][0]["error_type"], "ConnectionError")
        self.assertEqual(retried["previous_errors"][0]["started_at"], before[2]["started_at"])

        self.assertEqual([t["problem_id"] for t in entry["retried_tasks"]], ["putnam_1962_b1"])
        self.assertEqual(entry["unstarted_problem_ids"], [])
        meta = self.meta(run_dir)
        self.assertEqual((meta["retry_count"], meta["retried_problem_ids"]), (1, ["putnam_1962_b1"]))
        self.assertEqual(len(meta["resumes"]), 1)
        self.assertNotIn("pending_retries", meta["resumes"][0])
        self.assertEqual(meta["config"], self.config.to_dict())

    def test_superseded_requests_move_aside(self):
        run_dir = self.original_run()
        records = self.read_records(run_dir)
        # One Verifier call during a1 (kept) and one during b1 (superseded).
        calls = [{"started_at": (datetime.fromisoformat(r["started_at"]) + timedelta(microseconds=1)).isoformat(),
                  "latency_s": 0.0, "status": "ok", "slot": 0} for r in (records[0], records[2])]
        (run_dir / VERIFIER_CALL_LOG).write_text("".join(json.dumps(c) + "\n" for c in calls))
        detailed = run_dir / self.meta(run_dir)["detailed_results_file"]
        old_b1_row = read_jsonl(detailed)[2]

        resume_putnambench.resume(run_dir)
        rows = read_jsonl(detailed)
        self.assertEqual([r["example_index"] for r in rows], [0, 1, 2])  # one row per Task, b1's is new
        self.assertNotEqual(rows[2]["request_started_at"], old_b1_row["request_started_at"])
        self.assertEqual(read_jsonl(run_dir / VERIFIER_CALL_LOG), calls[:1])
        archive = run_dir / "superseded" / "resume-1"
        self.assertEqual(read_jsonl(archive / detailed.name), [old_b1_row])
        self.assertEqual(read_jsonl(archive / VERIFIER_CALL_LOG), calls[1:])
        self.assertEqual([r["problem_id"] for r in read_jsonl(archive / "tasks.jsonl")], ["putnam_1962_b1"])
        self.assertTrue((archive / "run_summary.json").is_file())

    def test_run_summary_covers_all_sessions(self):
        run_dir = self.original_run()
        first_wall = json.loads((run_dir / "run_summary.json").read_text())["wall_time_s"]
        resume_putnambench.resume(run_dir)
        summary = json.loads((run_dir / "run_summary.json").read_text())
        self.assertEqual([s["session"] for s in summary["sessions"]], ["run", "resume-1"])
        self.assertEqual(summary["sessions"][0]["wall_time_s"], first_wall)
        self.assertAlmostEqual(summary["wall_time_s"], sum(s["wall_time_s"] for s in summary["sessions"]))
        self.assertEqual(summary["status_counts"],
                         {"completed": 2, "wall_clock_exhausted": 1, "token_cap_exhausted": 0, "context_exhausted": 0, "error": 0})
        self.assertEqual((summary["tasks"], summary["retry_count"]), (3, 1))

    def test_nothing_to_resume(self):
        FakeAgent.engine_down = set()
        FakeAgent.hang = set()
        run_dir = run_putnambench.run(self.config)
        before = {p.name: p.read_bytes() for p in run_dir.iterdir() if p.is_file()}
        self.assertEqual(resume_putnambench.resume(run_dir), {})
        self.assertEqual({p.name: p.read_bytes() for p in run_dir.iterdir() if p.is_file()}, before)
        self.assertFalse((run_dir / "superseded").exists())

    def test_task_that_errors_again_is_retried_on_the_next_resume(self):
        run_dir = self.original_run()
        FakeAgent.engine_down = {"putnam_1962_b1"}
        entry = resume_putnambench.resume(run_dir)
        self.assertEqual(entry["status_counts"]["error"], 1)
        self.assertEqual(self.read_records(run_dir)[2]["retries"], 1)
        FakeAgent.engine_down = set()
        resume_putnambench.resume(run_dir)
        retried = self.read_records(run_dir)[2]
        self.assertEqual((retried["status"], retried["retries"], len(retried["previous_errors"])),
                         ("completed", 2, 2))
        meta = self.meta(run_dir)
        self.assertEqual((meta["retry_count"], meta["retried_problem_ids"]), (2, ["putnam_1962_b1"]))
        summary = json.loads((run_dir / "run_summary.json").read_text())
        self.assertEqual([s["session"] for s in summary["sessions"]], ["run", "resume-1", "resume-2"])

    def test_interrupted_run_runs_the_tasks_that_never_ended(self):
        run_dir = self.original_run()
        # As if the runner was killed while a2 and b1 were running: no summary, a cut-off record.
        (run_dir / "run_summary.json").unlink()
        first = (run_dir / "tasks.jsonl").read_text().splitlines()[0]
        (run_dir / "tasks.jsonl").write_text(first + "\n" + '{"task_index": 1, "probl')
        FakeAgent.hang = set()
        entry = resume_putnambench.resume(run_dir)

        self.assertEqual(entry["retried_tasks"], [])
        self.assertEqual(entry["unstarted_problem_ids"], ["putnam_1962_a2", "putnam_1962_b1"])
        records = self.read_records(run_dir)
        self.assertEqual([r["status"] for r in records], ["completed"] * 3)
        self.assertNotIn("retries", records[1])
        self.assertEqual(self.meta(run_dir)["retry_count"], 0)
        summary = json.loads((run_dir / "run_summary.json").read_text())
        first_session = summary["sessions"][0]
        self.assertTrue(first_session["wall_time_estimated"])
        self.assertGreater(first_session["wall_time_s"], 0)  # up to the last trace the Run left
        archived = (run_dir / "superseded" / "resume-1" / "tasks.jsonl").read_text()
        self.assertIn('{"task_index": 1, "probl', archived)

    def test_interrupted_resume_keeps_retry_history(self):
        run_dir = self.original_run()
        with mock.patch.object(resume_putnambench.run_putnambench, "_run_tasks",
                               side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                resume_putnambench.resume(run_dir)
        self.assertFalse((run_dir / "run_summary.json").exists())
        self.assertIn("pending_retries", self.meta(run_dir)["resumes"][0])

        entry = resume_putnambench.resume(run_dir)
        self.assertEqual(entry["unstarted_problem_ids"], ["putnam_1962_b1"])
        retried = self.read_records(run_dir)[2]
        self.assertEqual((retried["status"], retried["retries"]), ("completed", 1))
        meta = self.meta(run_dir)
        self.assertEqual((meta["retry_count"], len(meta["resumes"])), (1, 2))
        self.assertNotIn("pending_retries", meta["resumes"][0])
        sessions = json.loads((run_dir / "run_summary.json").read_text())["sessions"]
        self.assertEqual([(s["session"], s["wall_time_estimated"]) for s in sessions],
                         [("run", False), ("resume-1", True), ("resume-2", False)])

    def test_endpoints_can_change_but_nothing_else(self):
        run_dir = self.original_run()
        entry = resume_putnambench.resume(run_dir, verifier_url="http://v2:3")
        self.assertEqual(entry["verifier_url"], "http://v2:3")
        self.assertEqual(FakeAgent.instances[-1].env["LEAN_SERVER_URL"], "http://v2:3")
        self.assertEqual(self.meta(run_dir)["config"]["verifier_url"], "http://v:2")

    def test_refuses_when_the_task_setup_changed(self):
        run_dir = self.original_run()
        meta = self.meta(run_dir)
        meta["prompt_sha256"] = "0" * 64
        (run_dir / "metadata.json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "prompt_sha256"):
            resume_putnambench.resume(run_dir)
        self.assertEqual(FakeAgent.messages, [])
        self.assertFalse((run_dir / "superseded").exists())

    def test_resume_after_grading_regenerates_metrics(self):
        run_dir = self.original_run()
        grade_run(run_dir, "http://grader", compile_fn=no_compile, log=lambda _: None)
        meta = self.meta(run_dir)
        paths = phase1_paths(run_dir, meta)
        self.assertEqual(json.loads(paths["metrics"].read_text())["putnambench"]["retry_count"], 0)

        resume_putnambench.resume(run_dir)
        # The old grading and Phase 1 files no longer describe the Run: moved aside until re-graded.
        meta = self.meta(run_dir)
        self.assertFalse(meta["graded"])
        self.assertNotIn("grading", meta)
        for kind in ("metadata", "metrics", "output_data"):
            self.assertFalse(paths[kind].exists())
        self.assertFalse((run_dir / "grading.json").exists())
        self.assertTrue((run_dir / "superseded" / "resume-1" / paths["metrics"].name).is_file())
        with self.assertRaises(ValueError):
            write_phase1_files(run_dir)

        grade_run(run_dir, "http://grader", compile_fn=no_compile, log=lambda _: None)
        metrics = json.loads(paths["metrics"].read_text())
        extras = metrics["putnambench"]
        self.assertEqual((extras["retry_count"], extras["retried_problem_ids"], extras["resumes"]),
                         (1, ["putnam_1962_b1"], 1))
        self.assertEqual(extras["status_counts"]["error"], 0)
        self.assertEqual((extras["num_tasks"], extras["tasks_with_record"]), (3, 3))
        self.assertEqual(metrics["performance"]["e2e_s"],
                         json.loads((run_dir / "run_summary.json").read_text())["wall_time_s"])
        self.assertEqual(len(read_jsonl(paths["detailed_results"])), 3)  # b1's errored request is gone
        output = {r["problem_id"]: r for r in read_jsonl(paths["output_data"])}
        self.assertEqual({k: r["retries"] for k, r in output.items()},
                         {"putnam_1962_a1": 0, "putnam_1962_a2": 0, "putnam_1962_b1": 1})
        phase1_meta = json.loads(paths["metadata"].read_text())["putnambench"]
        self.assertEqual(phase1_meta["retry_count"], 1)
        self.assertEqual(phase1_meta["resumes"][0]["retried_tasks"][0]["problem_id"], "putnam_1962_b1")


class PlanTests(unittest.TestCase):
    def test_only_error_and_missing_tasks_are_rerun(self):
        problems = [Problem(f"p{i}", "lean4", Path(f"p{i}.lean")) for i in range(5)]
        records = [{"task_index": i, "problem_id": f"p{i}", "status": s} for i, s in
                   enumerate(["completed", "wall_clock_exhausted", "token_cap_exhausted", "error"])]
        kept, errored, unstarted = resume_putnambench.plan_resume(problems, records)
        self.assertEqual([r["status"] for r in kept], ["completed", "wall_clock_exhausted", "token_cap_exhausted"])
        self.assertEqual([r["task_index"] for r in errored], [3])
        self.assertEqual(unstarted, [4])

    def test_rejects_records_that_are_not_in_the_run(self):
        problems = [Problem("p0", "lean4", Path("p0.lean"))]
        with self.assertRaises(ValueError):
            resume_putnambench.plan_resume(problems, [{"task_index": 0, "problem_id": "other", "status": "error"}])
        with self.assertRaises(ValueError):
            resume_putnambench.plan_resume(problems, [{"task_index": 0, "problem_id": "p0", "status": "error"}] * 2)


if __name__ == "__main__":
    unittest.main()
