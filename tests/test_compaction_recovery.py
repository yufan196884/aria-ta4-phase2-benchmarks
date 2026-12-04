"""Context compaction and recovery from max-token finishes (issue #43).

Offline tests use a stub runtime or the runner's fake agent. ``PinnedSdkTests``
drive the real, pinned DeepSeek Harness SDK against a scripted fake engine
(``scripts/diagnose_compaction.py``) and are skipped when the SDK or the MCP
package is not installed (``pip install -e '.[harness]'``).
"""
from dataclasses import replace
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import unittest

from fake_engine import FakeEngine, post
from test_runner_offline import FakeAgent, RunTestCase

from aria_ta4_phase2.agents import deepseek_harness_agent as dha
from aria_ta4_phase2.metrics import aggregator as agg
from aria_ta4_phase2.runners import run_putnambench, task_budget
from aria_ta4_phase2.runners.resume_putnambench import plan_resume
from aria_ta4_phase2.serving.recording_proxy import RecordingProxy, Sampling
from aria_ta4_phase2.serving.request_telemetry import COMPACTION_MARKER

ROOT = Path(__file__).resolve().parents[1]
COMPACTION = [{"role": "user", "content": COMPACTION_MARKER + " for this AI coding assistant."}]


class StubResult:
    def __init__(self, reason, text="", events=()):
        self.finish_reason, self.final_response, self.events, self.session_id = reason, text, list(events), "s"


class StubRuntime:
    def __init__(self, results):
        self.results, self.messages = list(results), []

    def run(self, message, session_id):
        self.messages.append((message, session_id))
        return self.results.pop(0)


def agent(results, continuations=0):
    a = dha.DeepSeekHarnessAgent(provider="p", model="m", workspace=".", dsh_home=".", patch=".",
                                 max_tokens_continuations=continuations)
    a._runtime = StubRuntime(results)
    return a


def overflow_events(code=dha.CONTEXT_WINDOW_EXCEEDED):
    return [{"type": "turn/end", "data": {"turn": 1, "reason": {"kind": "error", "error": {
        "message": 'pi-ai detected context overflow for model "glm"', "code": code}}}}]


class ContinuationTests(unittest.TestCase):
    def test_max_tokens_finish_returned_as_is_by_default(self):
        a = agent([StubResult("max-tokens", "cut off")])
        result = a.solve("t", "prove")
        self.assertEqual((result.finish_reason, result.continuations, result.finish_reasons),
                         ("max-tokens", 0, ("max-tokens",)))

    def test_continues_in_the_same_session_until_it_finishes(self):
        a = agent([StubResult("max-tokens", "cut"), StubResult("max-tokens", "cut"),
                   StubResult("completed", "SUBMIT")], continuations=3)
        result = a.solve("t", "prove")
        self.assertEqual((result.finish_reason, result.final_response, result.continuations),
                         ("completed", "SUBMIT", 2))
        messages = a._runtime.messages
        self.assertEqual([m for m, _ in messages[1:]], [dha.CONTINUATION_MESSAGE] * 2)
        self.assertEqual(len({s for _, s in messages}), 1)  # one session: history (and proof state) kept

    def test_continuations_are_bounded(self):
        a = agent([StubResult("max-tokens")] * 3, continuations=2)
        result = a.solve("t", "prove")
        self.assertEqual((result.finish_reason, result.continuations), ("max-tokens", 2))

    def test_aborted_task_is_not_continued(self):
        a = agent([StubResult("max-tokens")], continuations=2)
        runtime = a._runtime
        original_run = runtime.run

        def run_then_abort(message, session_id):  # a cap stops the Task during the first run
            result = original_run(message, session_id)
            a.abort = None
            a._runtime = None
            return result
        runtime.run = run_then_abort
        with self.assertRaises(RuntimeError):
            a.solve("t", "prove")
        self.assertEqual(len(runtime.messages), 1)  # no continuation sent after the stop

    def test_turn_end_error_code_is_captured(self):
        a = agent([StubResult("error", "", overflow_events())])
        result = a.solve("t", "prove")
        self.assertEqual(result.error_code, dha.CONTEXT_WINDOW_EXCEEDED)
        self.assertIn("context overflow", result.error_message)
        self.assertEqual(dha.turn_end_error([{"type": "turn/end", "data": {"reason": {"kind": "completed"}}}]),
                         (None, None))

    def test_negative_continuations_rejected(self):
        with self.assertRaises(ValueError):
            dha.DeepSeekHarnessAgent(provider="p", model="m", workspace=".", dsh_home=".", patch=".",
                                     max_tokens_continuations=-1)


def outcome(status, **result):
    now = datetime.now(timezone.utc)
    fields = {"task_id": "t", "final_response": "", "finish_reason": "completed", "session_id": "s",
              "event_count": 1, **result}
    return task_budget.TaskOutcome(status=status, started_at=now, ended_at=now, wall_time_s=1.0,
                                   result=dha.HarnessTaskResult(**fields))


class ClassificationTests(unittest.TestCase):
    def test_context_overflow_is_a_limitation_not_an_infrastructure_error(self):
        out = run_putnambench.classify_harness_finish(
            outcome("completed", finish_reason="error", error_code=dha.CONTEXT_WINDOW_EXCEEDED))
        self.assertEqual(out.status, task_budget.CONTEXT_EXHAUSTED)
        self.assertEqual(run_putnambench.limitation(out), "context_window_exceeded")

    def test_other_harness_errors_stay_infrastructure_errors(self):
        out = run_putnambench.classify_harness_finish(
            outcome("completed", finish_reason="error", error_code="PROVIDER_ERROR", error_message="500"))
        self.assertEqual((out.status, out.error_type, out.error), ("error", "HarnessFinishError", "500"))

    def test_max_tokens_finish_is_never_a_silent_success(self):
        out = run_putnambench.classify_harness_finish(outcome("completed", finish_reason="max-tokens"))
        self.assertEqual(out.status, "completed")  # the Harness did return; the Grader decides Solved
        self.assertEqual(run_putnambench.limitation(out, {"last_requested_max_tokens": 8192}, 8192),
                         "max_tokens_finish")
        # The Harness lowered the output limit because the history nearly filled the window.
        self.assertEqual(run_putnambench.limitation(out, {"last_requested_max_tokens": 1}, 8192),
                         "context_window_clamped")
        self.assertIsNone(run_putnambench.limitation(outcome("completed")))


class RunnerRecoveryTests(RunTestCase):
    def setUp(self):
        super().setUp()
        FakeAgent.engine_down = set()

    def test_limitations_recorded_and_counted(self):
        FakeAgent.result_fields = {
            "putnam_1962_a1": {"finish_reason": "max-tokens", "final_response": "cut"},
            "putnam_1962_a2": {"finish_reason": "error", "error_code": dha.CONTEXT_WINDOW_EXCEEDED},
        }
        run_dir = run_putnambench.run(self.config)
        records = {r["problem_id"]: r for r in self.read_records(run_dir)}
        self.assertEqual((records["putnam_1962_a1"]["status"], records["putnam_1962_a1"]["limitation"]),
                         ("completed", "max_tokens_finish"))
        self.assertEqual((records["putnam_1962_a2"]["status"], records["putnam_1962_a2"]["limitation"]),
                         ("context_exhausted", "context_window_exceeded"))
        self.assertIsNone(records["putnam_1962_b1"]["limitation"])
        summary = json.loads((run_dir / "run_summary.json").read_text())
        self.assertEqual(summary["status_counts"]["context_exhausted"], 1)
        # A resume never retries a limitation: it is not an infrastructure failure.
        problems = [type("P", (), {"problem_id": pid})() for pid in
                    ("putnam_1962_a1", "putnam_1962_a2", "putnam_1962_b1")]
        kept, errored, _ = plan_resume(problems, list(records.values()))
        self.assertEqual(errored, [])
        self.assertEqual(agg._limitation_counts(list(records.values())),
                         {"context_window_exceeded": 1, "max_tokens_finish": 1})

    def test_continuation_setting_reaches_the_agent_and_metadata(self):
        run_dir = run_putnambench.run(replace(self.config, max_tokens_continuations=2))
        self.assertEqual(FakeAgent.kwargs["max_tokens_continuations"], 2)
        settings = json.loads((run_dir / "metadata.json").read_text())["agent_settings"]
        self.assertEqual(settings["max_tokens_finish"]["continuations"], 2)
        self.assertEqual(settings["max_output_tokens_per_request"], 8192)  # not lowered

    def test_compaction_counted_exactly_once_under_the_token_cap(self):
        engine = FakeEngine(chunk_delay_s=0)  # 7 tokens per request
        self.addCleanup(engine.close)
        FakeAgent.model_turns = 4
        FakeAgent.compaction_every = 2
        run_dir = run_putnambench.run(replace(self.config, llm_base_url=engine.base_url, n=1, token_cap=1000))
        (record,) = self.read_records(run_dir)
        meta = json.loads((run_dir / "metadata.json").read_text())
        rows = [json.loads(l) for l in (run_dir / meta["detailed_results_file"]).read_text().splitlines()]
        self.assertEqual([r["request_kind"] for r in rows], ["agent", "compaction", "agent", "compaction"])
        self.assertEqual((record["usage"]["requests"], record["usage"]["compaction_requests"]), (4, 2))
        self.assertEqual(record["usage"]["output_tokens"], 28)  # 4 x 7: compaction once each, not twice
        by_kind = agg.task_totals(rows)[0].by_kind
        self.assertEqual((by_kind["agent"]["output_tokens"], by_kind["compaction"]["output_tokens"]), (14, 14))

    def test_wall_clock_cap_applies_during_a_compaction_request(self):
        engine = FakeEngine(chunk_delay_s=0)
        self.addCleanup(engine.close)
        FakeAgent.model_turns = 1
        FakeAgent.compaction_every = 1  # the only request is a compaction, and it hangs
        FakeAgent.request_model = "slow"
        timer = threading.Timer(1.5, engine.release.set)
        timer.start()
        self.addCleanup(timer.cancel)
        run_dir = run_putnambench.run(replace(self.config, llm_base_url=engine.base_url, n=1,
                                              wall_clock_cap_s=0.3))
        (record,) = self.read_records(run_dir)
        # The cap fired while the compaction request was still in flight (it ends only at 1.5 s).
        self.assertEqual(record["status"], "wall_clock_exhausted")
        self.assertIn("abort", FakeAgent.events)
        meta = json.loads((run_dir / "metadata.json").read_text())
        rows = [json.loads(l) for l in (run_dir / meta["detailed_results_file"]).read_text().splitlines()]
        self.assertEqual([(r["example_index"], r["request_kind"]) for r in rows], [(0, "compaction")])


class ProxyCompactionTests(unittest.TestCase):
    def test_compaction_requests_keep_sampling_and_thinking_settings(self):
        engine = FakeEngine(chunk_delay_s=0)
        self.addCleanup(engine.close)
        with RecordingProxy(engine.base_url) as proxy:
            proxy.begin_task(Sampling(0.6, 0.95, 44), example_index=0)
            kwargs = {"enable_thinking": True, "clear_thinking": False}
            post(proxy.base_url + "/chat/completions",
                 {"model": "m", "stream": True, "messages": COMPACTION, "chat_template_kwargs": kwargs,
                  "max_completion_tokens": 8192})
            usage = proxy.end_task()
        body = engine.bodies[0]
        self.assertEqual((body["temperature"], body["top_p"], body["seed"]), (0.6, 0.95, 44))
        self.assertEqual(body["chat_template_kwargs"], kwargs)
        self.assertEqual(body["max_completion_tokens"], 8192)
        self.assertEqual(usage.compaction_requests, 1)


def _sdk_ready():
    return (importlib.util.find_spec("deepseek_harness") is not None
            and importlib.util.find_spec("mcp") is not None)


@unittest.skipUnless(_sdk_ready(), "DeepSeek Harness SDK and mcp not installed (pip install -e '.[harness]')")
class PinnedSdkTests(unittest.TestCase):
    """The pinned SDK against a scripted engine: what it actually does (docs/compaction.md)."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "scripts"))
        import diagnose_compaction
        cls.diag = diagnose_compaction
        os.environ.setdefault("ARIA_PYTHON_BIN", sys.executable)

    def test_max_tokens_finish_ends_the_session_without_continuing(self):
        report = self.diag.run("length", 8192, 1024)
        self.assertEqual(report["session"]["finish_reason"], "max-tokens")
        self.assertEqual(report["agent_requests"], 1)

    def test_continuation_recovers_in_the_same_session(self):
        report = self.diag.run("length", 8192, 1024, continuations=1)
        self.assertEqual(report["session"]["finish_reasons"], ["max-tokens", "completed"])
        self.assertEqual(report["session"]["final_response"], "SUBMIT")

    def test_history_above_threshold_is_classified_never_silent(self):
        report = self.diag.run("compaction", 8192, 1024)
        self.assertTrue(report["solution_has_proof"])  # proof state is in the workspace either way
        if report["compaction_requests"]:
            # Compaction ran: the agent must have used tools afterwards and finished.
            self.assertEqual(report["session"]["finish_reason"], "completed")
        else:
            # Observed with SDK 0.2.3a3: no compaction; the output limit is clamped and the session ends.
            self.assertIn(report["session"]["finish_reason"], dha.MAX_TOKENS_FINISHES | {"error"})
            clamped = [r for r in report["proxy_rows"] if (r["requested_max_tokens"] or 1 << 30) < 1024]
            self.assertTrue(clamped)


if __name__ == "__main__":
    unittest.main()
