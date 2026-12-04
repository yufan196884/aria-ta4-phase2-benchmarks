"""Offline tests for the optional incremental Lean backend (#45), using a fake REPL process."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from aria_ta4_phase2.runners.run_config import resolve_config
from aria_ta4_phase2.serving.incremental_lean_server import SessionPool, serve
from aria_ta4_phase2.serving.lean_client import IncrementalLeanClient, LeanPoolUnavailable, LeanServerError
from aria_ta4_phase2.serving.lean_repl import (IncrementalLeanSession, LeanRepl, ReplCrashed, ReplTimeout,
                                               split_header)
from aria_ta4_phase2.tools import lean_mcp_server
from aria_ta4_phase2.tools.lean_mcp_server import inspect_verification, verify_lean_code

FAKE = [sys.executable, str(Path(__file__).with_name("fake_lean_repl.py"))]
HEADER = "import Mathlib\n\n"


def factory():
    return LeanRepl(FAKE)


class SplitHeaderTests(unittest.TestCase):
    def test_matches_kimina_split(self):
        split = split_header("import Mathlib.Tactic\n\nimport Lean\nimport Lean\n\ntheorem t : True := trivial\n")
        self.assertEqual(split.header, "import Mathlib\nimport Lean")
        self.assertEqual(split.body, "theorem t : True := trivial")
        self.assertEqual(split.header_line_count, 5)
        # A comment ends the header, exactly as in Kimina.
        self.assertEqual(split_header("-- c\nimport Mathlib\n").header, "")


class ReplTests(unittest.TestCase):
    def test_timeout_kills_and_crash_is_reported(self):
        repl = factory()
        try:
            repl.request({"cmd": "import Mathlib"}, 10)
            with self.assertRaises(ReplTimeout):
                repl.request({"cmd": "SLEEP", "env": 0}, 0.5)
            self.assertFalse(repl.alive)
        finally:
            repl.close()
        repl = factory()
        with self.assertRaises(ReplCrashed):
            repl.request({"cmd": "CRASH", "env": 0}, 10)
        repl.close()


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.session = IncrementalLeanSession(factory, max_checks=3)
        self.addCleanup(self.session.close)

    def check(self, body, header=HEADER, timeout=10):
        return self.session.check(header + body, timeout)

    def test_reuses_one_repl_and_requests_incrementality(self):
        first, second = self.check("theorem a"), self.check("theorem a\ntheorem b")
        self.assertEqual(first["response"]["pid"], second["response"]["pid"])
        self.assertTrue(second["response"]["incrementality"])
        self.assertEqual(first["verifier_stats"]["restart_reason"], "new_session")
        self.assertIsNone(second["verifier_stats"]["restart_reason"])
        self.assertTrue(second["verifier_stats"]["repl_reused"])
        self.assertEqual(second["verifier_stats"]["backend"], "incremental-repl-v1")

    def test_stateless_mode_never_requests_reuse(self):
        session = IncrementalLeanSession(factory, incremental=False)
        self.addCleanup(session.close)
        self.assertFalse(session.check(HEADER + "x", 10)["response"]["incrementality"])

    def test_positions_are_file_lines(self):
        response = self.check("ok\nERR here")["response"]
        self.assertEqual(response["messages"][0]["pos"]["line"], 4)  # 2 header lines + body line 2
        self.assertEqual(response["messages"][0]["endPos"]["line"], 4)

    def test_header_change_timeout_crash_and_eviction_restart_cleanly(self):
        pid = self.check("a")["response"]["pid"]
        changed = self.check("a", header="import Mathlib\nimport Lean\n")
        self.assertEqual(changed["verifier_stats"]["restart_reason"], "header_changed")
        self.assertNotEqual(changed["response"]["pid"], pid)
        timed_out = self.check("SLEEP", header="import Mathlib\nimport Lean\n", timeout=0.5)
        self.assertRegex(timed_out["error"], r"^Lean REPL command timed out\b")
        self.assertEqual(inspect_verification("x", {"results": [timed_out]})["error_type"], "compile_timeout")
        after = self.check("a")
        self.assertEqual(after["verifier_stats"]["restart_reason"], "timeout")
        crashed = self.check("CRASH")
        self.assertIn("Lean REPL failed", crashed["error"])
        self.assertEqual(self.check("a")["verifier_stats"]["restart_reason"], "crash")
        pids = {self.check("a")["response"]["pid"] for _ in range(3)}
        self.assertEqual(len(pids), 2)  # max_checks=3 rotated the REPL once
        self.assertGreaterEqual(self.session.restarts, 4)

    def test_failed_header_is_an_error_not_a_session(self):
        result = self.check("a", header="import Broken\n")
        self.assertIn("Failed to run header", result["error"])
        self.assertIsNone(self.session.repl)


class ServerClientTests(unittest.TestCase):
    def setUp(self):
        self.pool = SessionPool(factory, max_sessions=2, idle_ttl_s=3600, max_rss_bytes=None,
                                max_checks=None, max_timeout_s=30)
        self.server = serve(self.pool, "127.0.0.1", 0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.addCleanup(self.pool.close_all)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def client(self, **kwargs):
        client = IncrementalLeanClient(self.url, timeout=10, **kwargs)
        self.addCleanup(client.close)
        return client

    def test_tasks_get_isolated_repls_and_close_releases_them(self):
        a, b = self.client(), self.client()
        ra = a.verify(HEADER + "x", "a")["results"][0]
        rb = b.verify(HEADER + "x", "b")["results"][0]
        self.assertNotEqual(a.session_id, b.session_id)
        self.assertNotEqual(ra["response"]["pid"], rb["response"]["pid"])
        self.assertEqual(a.verify(HEADER + "y", "a2")["results"][0]["response"]["pid"], ra["response"]["pid"])
        with self.assertRaises(LeanPoolUnavailable):
            self.client().verify(HEADER + "x")
        a.close()
        self.assertEqual(self.pool.health()["sessions"], 1)
        self.client().verify(HEADER + "x")  # the freed slot is usable

    def test_evicted_session_is_replaced_by_a_clean_one(self):
        client = self.client()
        first = client.verify(HEADER + "x")["results"][0]
        self.pool.idle_ttl_s = 0
        time.sleep(0.01)
        self.pool.evict_idle()
        self.pool.idle_ttl_s = 3600
        again = client.verify(HEADER + "x")["results"][0]
        self.assertNotEqual(first["response"]["pid"], again["response"]["pid"])
        self.assertEqual(again["verifier_stats"]["restart_reason"], "new_session")

    def test_fallback_to_stateless_when_service_unavailable(self):
        stateless = mock.Mock()
        stateless.verify.return_value = {"results": [{"custom_id": "c", "response": {"env": 1}}]}
        stateless.response_bytes = 10
        client = IncrementalLeanClient("http://127.0.0.1:9", timeout=5, fallback=stateless)
        raw = client.verify(HEADER + "x", "c")
        self.assertIn("stateless", raw["results"][0]["verifier_stats"]["fallback"])
        with self.assertRaises(LeanServerError):
            IncrementalLeanClient("http://127.0.0.1:9", timeout=5).verify(HEADER + "x")

    def test_call_log_records_backend_and_agent_view_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "verifier-calls.jsonl"
            with mock.patch.dict(os.environ, {"ARIA_ATTEMPT_ID": "att"}):
                result = verify_lean_code(HEADER + "ok\nERR", client=self.client(), call_log=str(log))
            self.assertEqual(result["status"], "lean_errors")
            self.assertNotIn("verifier_backend", result)
            row = json.loads(log.read_text())
            self.assertEqual(row["verifier_backend"], "incremental-repl-v1")
            self.assertEqual(row["restart_reason"], "new_session")


class WiringTests(unittest.TestCase):
    BASE = dict(language="lean4", n=1, model="m", llm_base_url="http://h/v1", verifier_url="http://v:8000",
                engine="vllm", accelerator="H100", accelerator_count=1)

    def test_config_validation(self):
        config = resolve_config({**self.BASE, "agent_mode": "file-edit-v1",
                                 "lean_incremental_url": "http://inc:8002"}, {})
        self.assertEqual(config.lean_incremental_url, "http://inc:8002")
        self.assertIsNone(resolve_config(self.BASE, {}).lean_incremental_url)
        for bad in [{"lean_incremental_url": "http://inc:8002"},  # full-source mode
                    {"agent_mode": "file-edit-v1", "lean_incremental_url": "http://v:8000/"},
                    {"agent_mode": "file-edit-v1", "lean_incremental_url": "inc:8002"},
                    {"agent_mode": "file-edit-v1", "lean_incremental_url": "http://inc:8002",
                     "verify_lean_infotree": True}]:
            with self.assertRaises(ValueError, msg=bad):
                resolve_config({**self.BASE, **bad}, {})

    def test_mcp_builds_incremental_client_only_when_configured(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(lean_mcp_server.incremental_client())
        with mock.patch.dict(os.environ, {"ARIA_LEAN_INCREMENTAL_URL": "http://inc:8002/",
                                          "LEAN_TOOL_TIMEOUT_S": "7", "LEAN_SERVER_URL": "http://v:8000"}):
            client = lean_mcp_server.incremental_client()
        self.assertEqual((client.url, client.timeout, client.http_timeout), ("http://inc:8002", 7.0, 37.0))
        self.assertEqual(client.fallback.url, "http://v:8000")


if __name__ == "__main__":
    unittest.main()
