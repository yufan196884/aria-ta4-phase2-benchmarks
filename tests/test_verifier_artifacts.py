"""Contract tests with Kimina /verify envelopes and independent MCP processes."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from aria_ta4_phase2.tools.lean_mcp_server import inspect_verification
from aria_ta4_phase2.tools.verifier_artifacts import begin_call, close_interrupted_calls


class VerifierArtifactsTests(unittest.TestCase):
    def test_timing_locations_and_missing_values(self):
        for entry, expected in [({"time": 0.5, "response": {"time": 9}}, 0.5),
                                ({"response": {"time": 0}}, 0), ({"response": {}}, None)]:
            result = inspect_verification("example : True := trivial", {"results": [entry]})
            self.assertEqual(result["lean_time_s"], expected)
            self.assertIsNone(result["repl_reused"])

    def test_killed_tool_leaves_a_replayable_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "calls.jsonl"
            record = begin_call(log, "-- exact\r\n", "call", datetime.now(timezone.utc))
            close_interrupted_calls(log, record["attempt_id"])
            close_interrupted_calls(log, record["attempt_id"])
            row = json.loads(log.read_text())
            self.assertEqual(row["error_type"], "interrupted")
            self.assertEqual((log.parent / row["source_path"]).read_bytes(), b"-- exact\r\n")

    def test_concurrent_tasks_have_separate_sources_errors_and_request_ids(self):
        payloads = {}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                candidate = payload["codes"][0]
                call_id = candidate["custom_id"]
                payloads[call_id] = payload
                source = candidate["proof"]
                status = 200
                entry = {"custom_id": call_id}
                if "slow" in source:
                    entry["error"] = "Lean REPL command timed out in 120.0 seconds"
                elif "pool" in source:
                    status = 429
                elif "crash" in source:
                    status = 500
                else:
                    entry["response"] = {"time": 0.01, "env": 1}
                body = {"results": [entry]} if status == 200 else {"detail": "No available REPLs"}
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                log = Path(tmp) / "calls.jsonl"

                def worker(slot):
                    env = dict(os.environ, ARIA_TASK_ID=f"task-{slot}", ARIA_ATTEMPT_ID=f"attempt-{slot}",
                               ARIA_TASK_SLOT=str(slot), LEAN_DEBUG_INFOTREE=("true" if slot else "false"),
                               LEAN_SERVER_URL=f"http://127.0.0.1:{server.server_port}")
                    subprocess.run([sys.executable, "-c",
                                    "import sys\nfrom aria_ta4_phase2.tools.lean_mcp_server import verify_lean_code\n"
                                    "for label in ('slow','ok','pool','crash'):\n"
                                    "    verify_lean_code('-- λ ' + label, call_log=sys.argv[1])",
                                    str(log)], env=env, check=True)

                with ThreadPoolExecutor(2) as pool:
                    list(pool.map(worker, [0, 1]))
                rows = [json.loads(line) for line in log.read_text().splitlines()]
                self.assertEqual(len({r["source_path"] for r in rows}), 8)
                for slot in (0, 1):
                    calls = [r for r in rows if r["slot"] == slot]
                    self.assertEqual([r["call_index"] for r in calls], [1, 2, 3, 4])
                    self.assertEqual([r["error_type"] for r in calls],
                                     ["compile_timeout", None, "pool_unavailable", "infrastructure_error"])
                    for r in calls:
                        self.assertEqual(r["task_id"], f"task-{slot}")
                        payload = payloads[r["call_id"]]
                        self.assertEqual("infotree_type" in payload, bool(slot))
                        if slot:
                            self.assertEqual(payload["infotree_type"], "original")
                        source = (log.parent / r["source_path"]).read_bytes()
                        self.assertEqual(source.decode(), payload["codes"][0]["proof"])
                        self.assertEqual(hashlib.sha256(source).hexdigest(), r["code_sha256"])
                        self.assertTrue((log.parent / r["raw_path"]).is_file())
                        diag = json.loads((log.parent / r["diagnostic_path"]).read_text())
                        self.assertEqual(diag["diagnostics"]["status"], r["status"])
        finally:
            server.shutdown()
            server.server_close()
