"""Offline unit tests for Lean MCP feedback normalization."""
import unittest

from aria_ta4_phase2.tools.lean_mcp_server import inspect_verification, verify_lean_code


class StubClient:
    def __init__(self, response):
        self.response = response

    def verify(self, code):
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


if __name__ == "__main__":
    unittest.main()
