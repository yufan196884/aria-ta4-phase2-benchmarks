"""Offline unit tests for Lean MCP feedback normalization."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
import time
import unittest
from unittest import mock

from aria_ta4_phase2.serving.lean_client import KiminaLeanClient
from aria_ta4_phase2.tools.lean_mcp_server import inspect_verification, tool_timeout_s, verify_lean_code


class StubClient:
    def __init__(self, response):
        self.response = response

    def verify(self, code, custom_id):
        return self.response


class LeanMcpTests(unittest.TestCase):
    def test_valid_response_is_not_claimed_as_official_grade(self):
        value = inspect_verification(
            "import Mathlib\ntheorem foo : True := by trivial",
            {"results": [{"response": {"env": 1, "time": 0.04}}]},
        )
        self.assertEqual(value["status"], "no_reported_errors")
        self.assertIn("NOT a verified", value["note"])

    def test_error(self):
        value = inspect_verification(
            "theorem bad : False := by trivial",
            {"results": [{"response": {"messages": [{"severity": "error", "data": "failure"}]}}]},
        )
        self.assertEqual(value["status"], "lean_errors")

    def test_sorry(self):
        value = inspect_verification(
            "theorem foo : True := by sorry",
            {"results": [{"response": {"sorries": [{"pos": 1}]}}]},
        )
        self.assertEqual(value["status"], "incomplete")

    def test_prohibited_axiom(self):
        value = inspect_verification(
            "axiom magic : False",
            {"results": [{"response": {"env": 1}}]},
        )
        self.assertEqual(value["status"], "incomplete")

    def test_invalid_response_and_input(self):
        self.assertEqual(inspect_verification("", {} )["status"], "protocol_error")
        self.assertEqual(verify_lean_code("", StubClient({}))["status"], "invalid_input")



class SlowVerifier:
    """A local /verify endpoint that answers after ``delay_s``."""

    def __init__(self, delay_s):
        self.payloads = []
        verifier = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_POST(self):
                verifier.payloads.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                time.sleep(delay_s)
                data = json.dumps({"results": [{"response": {"env": 0}}]}).encode()
                try:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass  # the client gave up

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class VerifyLeanTimeoutTests(unittest.TestCase):
    def test_default_and_env_timeout(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(tool_timeout_s(), 120.0)
        with mock.patch.dict(os.environ, {"LEAN_TOOL_TIMEOUT_S": "2.5"}):
            self.assertEqual(tool_timeout_s(), 2.5)

    def test_timeout_is_a_tool_error_not_an_exception(self):
        verifier = SlowVerifier(delay_s=2)
        try:
            client = KiminaLeanClient(url=verifier.url, timeout=0.3)
            result = verify_lean_code("import Mathlib\ntheorem t : True := trivial", client)
        finally:
            verifier.close()
        self.assertEqual((result["status"], result["error_type"]), ("tool_error", "http_timeout"))
        self.assertIn("timed out", result["detail"])

    def test_tool_uses_configured_timeout(self):
        verifier = SlowVerifier(delay_s=0)
        try:
            env = {"LEAN_SERVER_URL": verifier.url, "LEAN_TOOL_TIMEOUT_S": "45"}
            with mock.patch.dict(os.environ, env):
                result = verify_lean_code("import Mathlib\ntheorem t : True := trivial")
        finally:
            verifier.close()
        self.assertEqual(result["status"], "no_reported_errors")
        self.assertEqual(verifier.payloads[0]["timeout"], 45)


if __name__ == "__main__":
    unittest.main()
