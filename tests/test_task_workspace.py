"""Offline MCP registration and workspace isolation contract."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aria_ta4_phase2.tools.task_workspace import initialize_workspace, WorkspaceFiles, MAX_FILE_BYTES
from aria_ta4_phase2.tools.lean_mcp_server import register_file_tools


class FakeMCP:
    def __init__(self):
        self.tools = {}

    def tool(self):
        def register(fn):
            self.tools[fn.__name__] = fn
            return fn
        return register


class Client:
    def verify(self, code, custom_id):
        self.code = code
        return {"results": [{"response": {"messages": []}}]}


class WorkspaceTests(unittest.TestCase):
    def test_edit_verify_and_immutable_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = initialize_workspace(root / "attempt-a", "example : True := by sorry\n")
            log = root / "calls.jsonl"
            server, client = FakeMCP(), Client()
            register_file_tools(server, WorkspaceFiles(ws), str(log), client)
            t = server.tools
            self.assertEqual(t["read_file"]("solution.lean", 1, 1)["content"], "example : True := by sorry\n")
            self.assertEqual(t["replace_text"]("solution.lean", "sorry", "trivial")["status"], "ok")
            with patch.dict(os.environ, {"ARIA_ATTEMPT_ID": "attempt-a"}):
                result = t["verify_file"]()
            self.assertEqual(result["status"], "no_reported_errors")
            row = json.loads(log.read_text())
            self.assertEqual(result["call_id"], row["call_id"])
            self.assertEqual(result["code_sha256"], hashlib.sha256(client.code.encode()).hexdigest())
            t["insert_lines"]("solution.lean", 1, "-- edited")
            self.assertEqual((root / row["source_path"]).read_text(), client.code)
            self.assertNotEqual((ws / "solution.lean").read_text(), client.code)

    def test_isolation_and_rejected_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = WorkspaceFiles(initialize_workspace(root / "a", "aaa"))
            b = WorkspaceFiles(initialize_workspace(root / "b", "bbb"))
            for name in ("../b/workspace/solution.lean", str(b.root / "solution.lean"), "submission.lean"):
                with self.assertRaises(ValueError):
                    a.read(name)
            for old in ("aa", "absent", ""):
                with self.assertRaises(ValueError):
                    a.replace("solution.lean", old, "x")
            with self.assertRaises(ValueError):
                a.write("solution.lean", "x" * (MAX_FILE_BYTES + 1))
            self.assertEqual(a.read("solution.lean"), "aaa")
            with ThreadPoolExecutor(2) as pool:
                list(pool.map(lambda f: f.insert("solution.lean", 1, "-- comment"), [a, b]))
            self.assertEqual(b.read("solution.lean"), "-- comment\nbbb")
            (a.root / "scratch.lean").unlink()
            (a.root / "scratch.lean").symlink_to(b.root / "solution.lean")
            with self.assertRaises(ValueError):
                a.write("scratch.lean", "forbidden")
            self.assertEqual(b.read("solution.lean"), "-- comment\nbbb")
