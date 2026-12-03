"""Offline checks for the trusted file protocol."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from aria_ta4_phase2.tools.mathlib_search import declaration_code, MathlibSource
from aria_ta4_phase2.tools.trusted_submission import SubmissionStore, digest
from aria_ta4_phase2.tasks.putnambench_prompt import task_message, task_prompt_hash
from aria_ta4_phase2.runners.grade_putnambench import DEFAULT_GRADER_CONFIG, grade_task
from aria_ta4_phase2.grading.lean_grader import GraderConfig, parse_original

ORIGINAL = "import Mathlib\n\ntheorem putnam_2000_a1 : True := sorry\n"
PROOF = ORIGINAL.replace("sorry", "by trivial")


class TrustedFileTests(unittest.TestCase):
    def test_prompt_and_name(self):
        self.assertIn("submit_solution", task_message(ORIGINAL, "file-edit-v2"))
        self.assertNotIn("submit_solution", task_message(ORIGINAL, "file-edit-v1"))
        self.assertNotEqual(task_prompt_hash("file-edit-v1"), task_prompt_hash("file-edit-v2"))
        self.assertEqual(declaration_code("Nat.add_comm"), "import Mathlib\n#check Nat.add_comm\n")
        for name in ("Nat.add_comm\n#eval 1", "../foo", "Nat..add"):
            with self.assertRaises(ValueError):
                declaration_code(name)
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                MathlibSource(root, "a"*40)

    def test_submission_and_candidate(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "original.lean").write_text(ORIGINAL)
            store = SubmissionStore(root)
            store.start(60)
            store.candidate(PROOF)
            def compile_fn(code, pid):
                line = code[:code.index("#print axioms")].count("\n")+1
                return {"results": [{"response": {"messages": [
                    {"severity": "info", "pos": {"line": line},
                     "data": "does not depend on any axioms"}]}}]}
            def submit(source):
                return store.submit(source, "putnam_2000_a1", DEFAULT_GRADER_CONFIG,
                                    "unused", 10, compile_fn=compile_fn)
            self.assertEqual(submit(ORIGINAL)["status"], "rejected")
            self.assertEqual(submit(PROOF.replace("True", "False"))["status"], "rejected")
            self.assertEqual(submit(PROOF)["status"], "accepted")
            self.assertTrue(submit(PROOF)["duplicate"])
            store.stop()
            store.candidate("late")
            self.assertEqual(store.latest_candidate(), PROOF)
            self.assertEqual(store.accepted()["source"], PROOF)
            self.assertEqual(store.accepted()["sha256"], digest(PROOF))

    def test_late_and_spoofed(self):
        with tempfile.TemporaryDirectory() as root:
            store = SubmissionStore(root)
            store.start(60)
            store.stop(0)
            self.assertIsNone(store.accepted())
            self.assertEqual(store.submit(PROOF, "x", DEFAULT_GRADER_CONFIG, "unused", 10)["status"], "rejected")
        original = parse_original("putnam_2000_a1", ORIGINAL)
        cfg = GraderConfig.load(DEFAULT_GRADER_CONFIG)
        result = grade_task({"grading_policy": "trusted-pre-cap-v1", "status": "completed",
                             "final_response": "PASS", "submitted_source": PROOF},
                            original, cfg, lambda *_: self.fail("must not compile"))
        self.assertFalse(result.solved)


if __name__ == "__main__":
    unittest.main()
