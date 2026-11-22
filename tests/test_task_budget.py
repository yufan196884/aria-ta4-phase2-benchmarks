"""Task budget (wall-clock cap, token cap) and Task status with stub solve/abort callables: no harness."""
import threading
import time
import unittest

from aria_ta4_phase2.runners.task_budget import (
    COMPLETED, ERROR, TOKEN_CAP_EXHAUSTED, WALL_CLOCK_EXHAUSTED, TokenCapSignal, run_with_task_budget,
)


class StubSession:
    """A session that blocks until aborted, like a model request that never returns."""

    def __init__(self):
        self.aborted = threading.Event()

    def solve(self):
        if not self.aborted.wait(10):
            return "finished late"
        raise ConnectionError("runtime closed")

    def abort(self):
        self.aborted.set()


class WallClockCapTests(unittest.TestCase):
    def test_completed(self):
        outcome = run_with_task_budget(lambda: "proof", lambda: self.fail("no abort"), 5)
        self.assertEqual((outcome.status, outcome.result), (COMPLETED, "proof"))
        self.assertLessEqual(outcome.started_at, outcome.ended_at)
        fields = outcome.record_fields()
        self.assertEqual(fields["status"], COMPLETED)
        self.assertNotIn("error_type", fields)
        self.assertEqual(fields["started_at"], outcome.started_at.isoformat())

    def test_cap_stops_task_promptly(self):
        session = StubSession()
        tic = time.perf_counter()
        outcome = run_with_task_budget(session.solve, session.abort, 0.2)
        self.assertLess(time.perf_counter() - tic, 2)
        self.assertTrue(session.aborted.is_set())
        self.assertEqual(outcome.status, WALL_CLOCK_EXHAUSTED)
        self.assertIsNone(outcome.result)
        self.assertIsNone(outcome.error_type)  # the abort's ConnectionError is not an infra error
        self.assertGreaterEqual(outcome.wall_time_s, 0.2)

    def test_failing_abort_still_exhausted(self):
        release = threading.Event()

        def abort():
            release.set()
            raise RuntimeError("shutdown failed")

        outcome = run_with_task_budget(lambda: release.wait(10), abort, 0.1)
        self.assertEqual(outcome.status, WALL_CLOCK_EXHAUSTED)

    def test_session_that_ignores_abort_does_not_block(self):
        outcome = run_with_task_budget(lambda: time.sleep(5), lambda: None, 0.1, abort_grace_s=0.1)
        self.assertEqual(outcome.status, WALL_CLOCK_EXHAUSTED)
        self.assertLess(outcome.wall_time_s, 2)

    def test_infrastructure_failure_is_error(self):
        def solve():
            raise ConnectionError("serving engine returned 503")

        outcome = run_with_task_budget(solve, lambda: None, 5)
        self.assertEqual((outcome.status, outcome.error_type, outcome.error),
                         (ERROR, "ConnectionError", "serving engine returned 503"))
        fields = outcome.record_fields()
        self.assertEqual((fields["error_type"], fields["error"]), ("ConnectionError", "serving engine returned 503"))

    def test_cap_must_be_positive(self):
        with self.assertRaises(ValueError):
            run_with_task_budget(lambda: None, lambda: None, 0)


class TokenCapTests(unittest.TestCase):
    def test_reaching_token_cap_stops_task_at_once(self):
        session, signal = StubSession(), TokenCapSignal()
        threading.Timer(0.1, signal.reach).start()  # the proxy sees the cap reached
        tic = time.perf_counter()
        outcome = run_with_task_budget(session.solve, session.abort, 60, token_cap=signal)
        self.assertLess(time.perf_counter() - tic, 2)
        self.assertTrue(session.aborted.is_set())
        self.assertEqual(outcome.status, TOKEN_CAP_EXHAUSTED)
        self.assertIsNone(outcome.result)  # no extra submit turn, nothing to grade
        self.assertNotIn("error_type", outcome.record_fields())

    def test_cap_reached_by_the_final_request_is_still_exhausted(self):
        signal = TokenCapSignal()

        def solve():
            signal.reach()  # the last request reached the cap, then the agent finished
            return "proof"

        outcome = run_with_task_budget(solve, lambda: self.fail("no abort"), 5, token_cap=signal)
        self.assertEqual((outcome.status, outcome.result), (TOKEN_CAP_EXHAUSTED, None))

    def test_unreached_token_cap_completes(self):
        outcome = run_with_task_budget(lambda: "proof", lambda: self.fail("no abort"), 5,
                                       token_cap=TokenCapSignal())
        self.assertEqual((outcome.status, outcome.result), (COMPLETED, "proof"))

    def test_wall_clock_cap_still_applies_with_token_cap(self):
        session = StubSession()
        outcome = run_with_task_budget(session.solve, session.abort, 0.1, token_cap=TokenCapSignal())
        self.assertEqual(outcome.status, WALL_CLOCK_EXHAUSTED)


if __name__ == "__main__":
    unittest.main()
