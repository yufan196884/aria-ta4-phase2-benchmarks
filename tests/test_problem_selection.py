"""Problem selection, without a live model or Verifier."""
from pathlib import Path
import tempfile
import unittest

from aria_ta4_phase2.tasks.putnambench import (
    LanguageNotImplementedError, list_problems, select_problems,
)
from aria_ta4_phase2.tasks.putnambench_prompt import (
    PROMPT_VERSION, SYSTEM_PROMPT, build_task_message, prompt_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PUTNAMBENCH = REPO_ROOT / "third_party" / "PutnamBench"


def make_fake_putnambench(root: Path, names: list[str]) -> None:
    src = root / "lean4" / "src"
    src.mkdir(parents=True)
    for name in names:
        (src / name).write_text(f"-- {name}\n", encoding="utf-8")


class FakeTreeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        make_fake_putnambench(self.root, [
            "putnam_1963_a1.lean", "putnam_1962_b2.lean", "putnam_1962_a10.lean",
            "putnam_1962_a2.lean", "lakefile.lean", "check_docstrings.lean", "notes.txt",
        ])

    def tearDown(self):
        self._tmp.cleanup()

    def test_sorted_by_problem_id_and_non_problems_excluded(self):
        ids = [p.problem_id for p in list_problems("lean4", self.root)]
        self.assertEqual(ids, ["putnam_1962_a2", "putnam_1962_a10", "putnam_1962_b2", "putnam_1963_a1"])

    def test_first_n(self):
        ids = [p.problem_id for p in select_problems("lean4", 2, self.root)]
        self.assertEqual(ids, ["putnam_1962_a2", "putnam_1962_a10"])

    def test_n_out_of_range(self):
        with self.assertRaisesRegex(ValueError, "exceeds"):
            select_problems("lean4", 5, self.root)
        with self.assertRaisesRegex(ValueError, "positive"):
            select_problems("lean4", 0, self.root)

    def test_unimplemented_languages_fail_early(self):
        for language in ("isabelle", "coq"):
            with self.assertRaisesRegex(LanguageNotImplementedError, "not implemented"):
                select_problems(language, 1, Path("/nonexistent"))

    def test_unknown_language(self):
        with self.assertRaisesRegex(ValueError, "Unknown language"):
            select_problems("agda", 1, self.root)

    def test_missing_checkout(self):
        with self.assertRaisesRegex(FileNotFoundError, "submodule"):
            select_problems("lean4", 1, self.root / "missing")


@unittest.skipUnless((PUTNAMBENCH / "lean4" / "src").is_dir(), "PutnamBench submodule not checked out")
class PinnedSubmoduleTests(unittest.TestCase):
    def test_672_lean4_problems(self):
        problems = list_problems("lean4", PUTNAMBENCH)
        self.assertEqual(len(problems), 672)
        ids = [p.problem_id for p in problems]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(ids[:2], ["putnam_1962_a1", "putnam_1962_a2"])

    def test_first_100(self):
        problems = select_problems("lean4", 100, PUTNAMBENCH)
        self.assertEqual(len(problems), 100)
        self.assertEqual(problems[0].problem_id, "putnam_1962_a1")


class PromptTests(unittest.TestCase):
    def test_problem_file_included_verbatim(self):
        source = "import Mathlib\n\nabbrev x_solution : ℕ := sorry\n-- 3\n/-- doc -/\ntheorem x : x_solution = 3 :=\n  sorry\n"
        message = build_task_message(source)
        self.assertIn(source, message)
        self.assertTrue(message.startswith(SYSTEM_PROMPT))
        # Nothing besides the fixed template depends on the Problem: no informal text is added.
        self.assertEqual(message.replace(source, "", 1), build_task_message(""))

    @unittest.skipUnless((PUTNAMBENCH / "lean4" / "src").is_dir(), "PutnamBench submodule not checked out")
    def test_real_problem_verbatim(self):
        problem = select_problems("lean4", 2, PUTNAMBENCH)[1]
        raw = problem.path.read_bytes().decode("utf-8")
        self.assertIn(raw, build_task_message(problem.read_source()))

    def test_prompt_hash_is_stable_and_versioned(self):
        self.assertEqual(prompt_sha256(), prompt_sha256())
        self.assertEqual(len(prompt_sha256()), 64)
        self.assertTrue(PROMPT_VERSION)


if __name__ == "__main__":
    unittest.main()
