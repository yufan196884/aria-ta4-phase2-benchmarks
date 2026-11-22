"""Wall-clock cap and Task status with stub solve/abort callables: no harness."""
import threading
import time
import unittest

from aria_ta4_phase2.runners.task_budget import (
    COMPLETED, ERROR, WALL_CLOCK_EXHAUSTED, run_with_wall_clock_cap,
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
        outcome = run_with_wall_clock_cap(lambda: "proof", lambda: self.fail("no abort"), 5)
        self.assertEqual((outcome.status, outcome.result), (COMPLETED, "proof"))
        self.assertLessEqual(outcome.started_at, outcome.ended_at)
        fields = outcome.record_fields()
        self.assertEqual(fields["status"], COMPLETED)
        self.assertNotIn("error_type", fields)
        self.assertEqual(fields["started_at"], outcome.started_at.isoformat())

    def test_cap_stops_task_promptly(self):
        session = StubSession()
        tic = time.perf_counter()
        outcome = run_with_wall_clock_cap(session.solve, session.abort, 0.2)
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

        outcome = run_with_wall_clock_cap(lambda: release.wait(10), abort, 0.1)
        self.assertEqual(outcome.status, WALL_CLOCK_EXHAUSTED)

    def test_session_that_ignores_abort_does_not_block(self):
        outcome = run_with_wall_clock_cap(lambda: time.sleep(5), lambda: None, 0.1, abort_grace_s=0.1)
        self.assertEqual(outcome.status, WALL_CLOCK_EXHAUSTED)
        self.assertLess(outcome.wall_time_s, 2)

    def test_infrastructure_failure_is_error(self):
        def solve():
            raise ConnectionError("serving engine returned 503")

        outcome = run_with_wall_clock_cap(solve, lambda: None, 5)
        self.assertEqual((outcome.status, outcome.error_type, outcome.error),
                         (ERROR, "ConnectionError", "serving engine returned 503"))
        fields = outcome.record_fields()
        self.assertEqual((fields["error_type"], fields["error"]), ("ConnectionError", "serving engine returned 503"))

    def test_cap_must_be_positive(self):
        with self.assertRaises(ValueError):
            run_with_wall_clock_cap(lambda: None, lambda: None, 0)


if __name__ == "__main__":
    unittest.main()
