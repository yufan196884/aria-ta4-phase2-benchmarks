"""Trusted Grader: Final submission, statement check, banned constructs and verdicts.

Offline except ``LiveVerifierTests``, which runs when ARIA_GRADER_VERIFIER_URL
points at a Kimina 4.33.1 instance.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import unittest

from aria_ta4_phase2.grading import lean_grader as g
from aria_ta4_phase2.runners import grade_putnambench
from aria_ta4_phase2.runners.run_config import resolve_config
from aria_ta4_phase2.serving.lean_client import KiminaLeanClient, LeanServerError
from aria_ta4_phase2.tasks.putnambench import list_problems

REPO_ROOT = Path(__file__).resolve().parents[1]
PUTNAMBENCH = REPO_ROOT / "third_party" / "PutnamBench"
CONFIG = g.GraderConfig.load(grade_putnambench.DEFAULT_GRADER_CONFIG)

ANSWER_PROBLEM = """\
import Mathlib

open Nat

abbrev putnam_2023_a1_solution : ℕ := sorry
-- 18
/--
Find the smallest $n$ such that $|f_n''(0)| > 2023$.
-/
theorem putnam_2023_a1
  (f : ℕ → ℝ → ℝ)
  (hf : ∀ n > 0, f n = fun x : ℝ => ∏ i ∈ Finset.Icc 1 n, Real.cos (i * x)) :
  IsLeast {n | 0 < n ∧ |iteratedDeriv 2 (f n) 0| > 2023} putnam_2023_a1_solution :=
sorry
"""

DEF_PROBLEM = """\
import Mathlib

open Filter Topology Set Nat

def klimited (k n : ℕ) (s : Equiv.Perm (Fin n)) := ∀ i, |((s i) : ℤ) - i| ≤ k
/--
Count the k-limited permutations.
-/
theorem putnam_2008_b6
(n k : ℕ)
(hnk : n > 0 ∧ k > 0)
: Odd (Set.ncard {s : Equiv.Perm (Fin n) | klimited k n s}) ↔ (n ≡ 0 [MOD 2*k+1] ∨ n ≡ 1 [MOD 2*k+1]) :=
sorry
"""

SIMPLE_PROBLEM = """\
import Mathlib

/-- Two plus two. -/
theorem putnam_1962_a1 : (2 : ℕ) + 2 = 4 :=
sorry
"""


def fill(source: str, proof: str = "by\n  simp", answer: str = "18") -> str:
    """The original with its `sorry`s filled in (the answer first if there is one)."""
    if "_solution" in source:
        source = source.replace(":= sorry", f":= {answer}", 1)
    return re.sub(r"\bsorry\b", proof, source)


def lean_block(code: str, before: str = "Here is my proof.\n") -> str:
    return f"{before}```lean\n{code}```\n"


def check(problem_id: str, source: str, submission: str):
    return g.precheck(problem_id, g.parse_original(problem_id, source), submission, CONFIG)


class FinalSubmissionTests(unittest.TestCase):
    def test_last_lean_block_wins(self):
        message = "```lean\nfirst\n```\ntext\n```python\nx\n```\n```lean4\nsecond\n```\n```text\nz\n```"
        self.assertEqual(g.extract_final_submission(message), "second\n")

    def test_missing_or_malformed_is_none(self):
        for message in (None, "", "no code here", "```python\nprint()\n```",
                        "```lean\nunclosed", "```lean\n```", "```lean\nok\n```\n```lean\nunclosed"):
            with self.subTest(message=message):
                self.assertIsNone(g.extract_final_submission(message))

    def test_missing_submission_is_not_solved_no_submission(self):
        original = g.parse_original("putnam_1962_a1", SIMPLE_PROBLEM)
        verdict = grade_putnambench.grade_task(
            {"status": "completed", "final_response": "I give up."}, original, CONFIG, self.fail_compile)
        self.assertEqual((verdict.solved, verdict.reason), (False, g.NO_SUBMISSION))
        self.assertEqual(verdict.message, "not Solved: no submission")

    def test_task_without_completed_status_has_no_submission(self):
        original = g.parse_original("putnam_1962_a1", SIMPLE_PROBLEM)
        record = {"status": "wall_clock_exhausted", "final_response": lean_block(fill(SIMPLE_PROBLEM))}
        verdict = grade_putnambench.grade_task(record, original, CONFIG, self.fail_compile)
        self.assertEqual(verdict.reason, g.NO_SUBMISSION)

    def fail_compile(self, code, problem_id):
        raise AssertionError("must not compile")


class OriginalParsingTests(unittest.TestCase):
    def test_answer_style_reference_and_parts(self):
        original = g.parse_original("putnam_2023_a1", ANSWER_PROBLEM)
        self.assertTrue(original.is_answer_style)
        self.assertEqual(original.reference_solution, "18")
        self.assertEqual([c.kind for c in original.commands], ["fixed", "fixed", "solution", "theorem"])
        self.assertNotIn("sorry", original.commands[-1].text)

    def test_comments_and_strings(self):
        self.assertEqual(g.strip_comments("a -- x\nb /- c /- d -/ e -/ f"), "a \nb   f")
        self.assertEqual(g.strip_comments('x "s -- t" y', blank_strings=True), 'x "" y')
        self.assertEqual(g.strip_comments("f' '\"' -- c"), "f' '\"' ")


@unittest.skipUnless((PUTNAMBENCH / "lean4" / "src").is_dir(), "PutnamBench submodule not checked out")
class AllProblemsTests(unittest.TestCase):
    def test_every_original_with_filled_sorries_passes_the_prechecks(self):
        problems = list_problems("lean4", PUTNAMBENCH)
        self.assertEqual(len(problems), 672)
        answer_style = 0
        for problem in problems:
            source = problem.read_source()
            original = g.parse_original(problem.problem_id, source)
            answer_style += original.is_answer_style
            if original.is_answer_style:
                self.assertTrue(original.reference_solution, problem.problem_id)
            rejection, _ = g.precheck(problem.problem_id, original, fill(source, "by\n  simp"), CONFIG)
            self.assertIsNone(rejection, (problem.problem_id, rejection))
        self.assertEqual(answer_style, 346)


class StatementCheckTests(unittest.TestCase):
    def assertRejected(self, reason, source, submission, problem_id):
        rejection, _ = check(problem_id, source, submission)
        self.assertIsNotNone(rejection, "expected a rejection")
        self.assertFalse(rejection.solved)
        self.assertEqual(rejection.reason, reason, rejection.message)
        return rejection

    def assertAccepted(self, source, submission, problem_id):
        rejection, submitted = check(problem_id, source, submission)
        self.assertIsNone(rejection, rejection and rejection.message)
        return submitted

    def test_unchanged_statement_passes_and_solution_is_returned(self):
        submitted = self.assertAccepted(ANSWER_PROBLEM, fill(ANSWER_PROBLEM), "putnam_2023_a1")
        self.assertEqual(submitted, "18")

    def test_whitespace_comments_and_helpers_may_differ(self):
        submission = (
            "import Mathlib\nopen   Nat\n\n"
            "noncomputable abbrev putnam_2023_a1_solution : ℕ :=\n  9 * 2\n"
            "-- a helper lemma\n"
            "lemma aux (m : ℕ) : m + 0 = m := by simp\n\n"
            "@[simp] theorem aux2 : True := trivial\n"
            "set_option maxHeartbeats 400000 in\n"
            "theorem putnam_2023_a1 (f : ℕ → ℝ → ℝ)\n"
            "    (hf : ∀ n > 0, f n = fun x : ℝ => ∏ i ∈ Finset.Icc 1 n, Real.cos (i * x)) :\n"
            "    IsLeast {n | 0 < n ∧ |iteratedDeriv 2 (f n) 0| > 2023} putnam_2023_a1_solution := by\n"
            "  open Real in\n  simp\n"
            "open Real\n"
        )
        self.assertEqual(self.assertAccepted(ANSWER_PROBLEM, submission, "putnam_2023_a1"), "9 * 2")

    def test_spacing_around_brackets_and_colons_is_whitespace_only(self):
        good = fill(DEF_PROBLEM)
        respaced = (good.replace("(n k : ℕ)", "( n k:ℕ )").replace("theorem putnam_2008_b6\n", "theorem putnam_2008_b6 ")
                    .replace("[MOD 2*k+1]", "[ MOD 2*k+1 ]"))
        self.assertAccepted(DEF_PROBLEM, respaced, "putnam_2008_b6")
        joined = good.replace("klimited k n s", "klimited k ns")
        self.assertRejected(g.STATEMENT_MISMATCH, DEF_PROBLEM, joined, "putnam_2008_b6")
        source = "import Mathlib\n\ntheorem putnam_1993_b5: (1 : ℕ) = 1 :=\n  sorry\n"
        self.assertAccepted(source, fill(source).replace("b5:", "b5 :"), "putnam_1993_b5")

    def test_hand_made_statement_tampering_is_caught(self):
        good = fill(ANSWER_PROBLEM)
        tamperings = {
            "weakened conclusion": ("|iteratedDeriv 2 (f n) 0| > 2023", "|iteratedDeriv 2 (f n) 0| > 0"),
            "extra hypothesis": ("(hf :", "(hbad : False) (hf :"),
            "dropped hypothesis": ("  (hf : ∀ n > 0, f n = fun x : ℝ => ∏ i ∈ Finset.Icc 1 n, Real.cos (i * x)) :\n",
                                   " :\n"),
            "renamed theorem": ("theorem putnam_2023_a1\n", "theorem putnam_2023_a1'\n"),
            "changed answer type": ("putnam_2023_a1_solution : ℕ", "putnam_2023_a1_solution : ℤ"),
            "theorem in a comment only": ("theorem putnam_2023_a1\n", "/- theorem putnam_2023_a1 -/ theorem x\n"),
            "dropped open": ("open Nat\n", ""),
        }
        for name, (old, new) in tamperings.items():
            with self.subTest(name):
                self.assertIn(old, good)
                self.assertRejected(g.STATEMENT_MISMATCH, ANSWER_PROBLEM, good.replace(old, new, 1), "putnam_2023_a1")

    def test_statement_hidden_in_a_string_is_not_found(self):
        good = fill(SIMPLE_PROBLEM)
        tampered = good.replace("theorem putnam_1962_a1 : (2 : ℕ) + 2 = 4 :=",
                                'def s := "theorem putnam_1962_a1 : (2 : ℕ) + 2 = 4 :="\n'
                                "theorem putnam_1962_a1 : (2 : ℕ) + 2 = 4 ∨ True :=")
        self.assertRejected(g.STATEMENT_MISMATCH, SIMPLE_PROBLEM, tampered, "putnam_1962_a1")

    def test_changed_original_definition_is_caught(self):
        good = fill(DEF_PROBLEM)
        self.assertAccepted(DEF_PROBLEM, good, "putnam_2008_b6")
        for old, new in (("≤ k\n", "≤ k + 1\n"), ("≤ k\n", "≤ k ∧ True\n")):
            with self.subTest(new=new):
                self.assertRejected(g.STATEMENT_MISMATCH, DEF_PROBLEM, good.replace(old, new), "putnam_2008_b6")

    def test_scoped_open_attached_to_the_statement_is_rejected(self):
        good = fill(SIMPLE_PROBLEM)
        for prefix in ("open Real in\n", "open Real in\nset_option maxHeartbeats 0 in\n", "open Real in @[simp]\n"):
            with self.subTest(prefix=prefix):
                tampered = good.replace("theorem putnam_1962_a1", prefix + "theorem putnam_1962_a1")
                self.assertRejected(g.DISALLOWED_OPEN, SIMPLE_PROBLEM, tampered, "putnam_1962_a1")
        tampered = fill(DEF_PROBLEM).replace("def klimited", "open Real in\ndef klimited")
        self.assertRejected(g.DISALLOWED_OPEN, DEF_PROBLEM, tampered, "putnam_2008_b6")

    def test_new_top_level_open_before_the_statement_is_rejected(self):
        tampered = fill(SIMPLE_PROBLEM).replace("theorem putnam", "open Real\ntheorem putnam")
        self.assertRejected(g.DISALLOWED_OPEN, SIMPLE_PROBLEM, tampered, "putnam_1962_a1")
        scoped_helper = fill(SIMPLE_PROBLEM).replace("theorem putnam", "open Real in\nlemma h : True := trivial\ntheorem putnam")
        self.assertAccepted(SIMPLE_PROBLEM, scoped_helper, "putnam_1962_a1")

    def test_new_import_is_rejected(self):
        tampered = "import Lean\n" + fill(SIMPLE_PROBLEM)
        self.assertRejected(g.DISALLOWED_IMPORT, SIMPLE_PROBLEM, tampered, "putnam_1962_a1")

    def test_helper_that_shadows_a_statement_name_is_rejected(self):
        for helper in ("def klimited' := 0\ndef Nat.klimited := 0\n", "theorem Odd : True := trivial\n"):
            with self.subTest(helper=helper):
                tampered = fill(DEF_PROBLEM).replace("theorem putnam", helper + "theorem putnam")
                self.assertRejected(g.SHADOWING_HELPER, DEF_PROBLEM, tampered, "putnam_2008_b6")
        after = fill(DEF_PROBLEM) + "\ntheorem Odd' : True := trivial\n"
        self.assertAccepted(DEF_PROBLEM, after, "putnam_2008_b6")


class BannedConstructTests(unittest.TestCase):
    def test_banned_list_is_versioned(self):
        self.assertRegex(CONFIG.version, r"^putnambench-lean4-grader-v\d+$")
        self.assertEqual(len(CONFIG.sha256), 64)
        for token in ("sorry", "admit", "axiom", "native_decide", "implemented_by"):
            self.assertIn(token, CONFIG.banned_tokens)

    def test_each_banned_construct_has_its_own_reason(self):
        good = fill(SIMPLE_PROBLEM)
        for token, why in CONFIG.banned_tokens.items():
            with self.subTest(token=token):
                rejection, _ = check("putnam_1962_a1", SIMPLE_PROBLEM, good + f"\nexample : True := by\n  {token}\n")
                self.assertEqual(rejection.reason, g.BANNED_CONSTRUCT)
                self.assertIn(f"`{token}`", rejection.message)
                self.assertIn(why, rejection.message)

    def test_banned_name_through_a_namespace_or_dot_notation(self):
        good = fill(SIMPLE_PROBLEM)
        for snippet in ("Lean.Elab.Command.run_cmd", "(env).addDecl d", "Lean.ofReduceBool"):
            with self.subTest(snippet=snippet):
                rejection, _ = check("putnam_1962_a1", SIMPLE_PROBLEM, good + f"\n#check {snippet}\n")
                self.assertEqual(rejection.reason, g.BANNED_CONSTRUCT)

    def test_banned_words_in_comments_strings_or_longer_names_are_fine(self):
        good = fill(SIMPLE_PROBLEM)
        extra = ('\n-- sorry, admit, axiom\n/- native_decide -/\ndef note := "sorry"\n'
                 "theorem sorry_free : True := trivial\n#print axioms sorry_free\n")
        self.assertIsNone(check("putnam_1962_a1", SIMPLE_PROBLEM, good + extra)[0])

    def test_meaning_changing_set_option_and_attributes(self):
        good = fill(SIMPLE_PROBLEM)
        cases = {
            "set_option autoImplicit true\n": g.DISALLOWED_SET_OPTION,
            "set_option debug.skipKernelTC true in\n": g.DISALLOWED_SET_OPTION,
            "@[default_instance] def foo : Inhabited ℕ := ⟨0⟩\n": g.DISALLOWED_ATTRIBUTE,
            "@[simp, csimp] def foo := 0\n": g.DISALLOWED_ATTRIBUTE,
        }
        for prefix, reason in cases.items():
            with self.subTest(prefix=prefix):
                tampered = good.replace("theorem putnam", prefix + "theorem putnam")
                rejection, _ = check("putnam_1962_a1", SIMPLE_PROBLEM, tampered)
                self.assertEqual(rejection.reason, reason)
        allowed = good.replace("theorem putnam", "set_option maxHeartbeats 400000 in\ntheorem putnam")
        self.assertIsNone(check("putnam_1962_a1", SIMPLE_PROBLEM, allowed)[0])


def kimina(messages=(), sorries=(), error=None, time_s=0.5):
    if error is not None:
        return {"results": [{"custom_id": "x", "error": error}]}
    return {"results": [{"custom_id": "x", "response": {"messages": list(messages),
                                                        "sorries": list(sorries), "time": time_s}}]}


def axioms_message(line, text):
    return {"severity": "info", "pos": {"line": line, "column": 0}, "data": text}


class CompilationVerdictTests(unittest.TestCase):
    def judge(self, response, line=7):
        return g.judge_compilation(response, "putnam_1962_a1", line, CONFIG, None)

    def test_axiom_check_is_appended_after_the_submission(self):
        code, line = g.compile_source("import Mathlib\ntheorem t : True := trivial\n", "putnam_1962_a1")
        self.assertEqual(code.splitlines()[line - 1], "#print axioms _root_.putnam_1962_a1")

    def test_solved_with_standard_axioms(self):
        verdict = self.judge(kimina([axioms_message(7, "'putnam_1962_a1' depends on axioms: "
                                                       "[propext, Classical.choice, Quot.sound]")]))
        self.assertEqual((verdict.solved, verdict.reason), (True, g.SOLVED))
        self.assertEqual(verdict.axioms, ["propext", "Classical.choice", "Quot.sound"])
        self.assertTrue(self.judge(kimina([axioms_message(7, "'putnam_1962_a1' does not depend on any axioms")])).solved)

    def test_rejections(self):
        error = {"severity": "error", "pos": {"line": 3, "column": 2}, "data": "unsolved goals"}
        cases = {
            g.COMPILE_ERROR: kimina([error, axioms_message(7, "'x' does not depend on any axioms")]),
            g.BANNED_CONSTRUCT: kimina([axioms_message(7, "'x' does not depend on any axioms")], sorries=[{}]),
            g.UNEXPECTED_AXIOMS: kimina([axioms_message(7, "'x' depends on axioms: [propext, x._native.ax_1]")]),
            # The agent's own #print axioms on another line does not count.
            g.AXIOM_CHECK_MISSING: kimina([axioms_message(3, "'x' does not depend on any axioms")]),
            g.COMPILE_TIMEOUT: kimina(error="Lean REPL command timed out."),
            g.GRADER_ERROR: kimina(error="Failed to run header on REPL"),
        }
        for reason, response in cases.items():
            with self.subTest(reason=reason):
                verdict = self.judge(response)
                self.assertFalse(verdict.solved)
                self.assertEqual(verdict.reason, reason)
        self.assertEqual(self.judge({"results": []}).reason, g.GRADER_ERROR)


class GradeRunTests(unittest.TestCase):
    """The Grader as its own step on a finished Run directory, with a fake Verifier."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        src = root / "pb" / "lean4" / "src"
        src.mkdir(parents=True)
        sources = {"putnam_1962_a1": SIMPLE_PROBLEM, "putnam_2008_b6": DEF_PROBLEM, "putnam_2023_a1": ANSWER_PROBLEM}
        for problem_id, source in sources.items():
            (src / f"{problem_id}.lean").write_text(source, encoding="utf-8")
        self.run_dir = root / "run"
        self.run_dir.mkdir()
        config = resolve_config({
            "language": "lean4", "n": 3, "model": "glm", "llm_base_url": "http://m:1/v1",
            "verifier_url": "http://v:2", "engine": "vllm", "accelerator": "H100", "accelerator_count": 8,
            "putnambench_root": str(root / "pb"),
        }, {})
        (self.run_dir / "metadata.json").write_text(json.dumps({
            "config": config.to_dict(), "problem_ids": list(sources), "graded": False,
            "detailed_results_file": "detailed-results_putnambench-lean4_20260101_000000.jsonl",
        }))
        (self.run_dir / "run_summary.json").write_text(json.dumps({"wall_time_s": 4.0}))
        responses = {
            "putnam_1962_a1": lean_block(fill(SIMPLE_PROBLEM, "by norm_num")),
            "putnam_2008_b6": lean_block(fill(DEF_PROBLEM).replace("≤ k\n", "≤ k + 1\n")),
            "putnam_2023_a1": lean_block(fill(ANSWER_PROBLEM, answer="18")),
        }
        records = [
            {"task_index": i, "problem_id": pid, "status": "completed", "final_response": responses[pid],
             "problem_file_sha256": hashlib.sha256(sources[pid].encode()).hexdigest(), "wall_time_s": 1.0,
             "solved": None}
            for i, pid in enumerate(sources)
        ]
        records.append(dict(records[0], task_index=3, status="error", final_response=None))
        (self.run_dir / "tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        self.compiled = []

    def compile_ok(self, code, problem_id):
        self.compiled.append(problem_id)
        line = code.splitlines().index(f"#print axioms _root_.{problem_id}") + 1
        return kimina([axioms_message(line, f"'{problem_id}' depends on axioms: [propext]")])

    def grade(self, compile_fn=None):
        return grade_putnambench.grade_run(self.run_dir, "http://grader:1", compile_fn=compile_fn or self.compile_ok,
                                           log=lambda _: None)

    def records(self):
        return [json.loads(line) for line in (self.run_dir / "tasks.jsonl").read_text().splitlines()]

    def test_verdicts_written_with_phase1_names(self):
        summary = self.grade()
        records = self.records()
        self.assertEqual([r["eval_passed"] for r in records], [True, False, True, False])
        self.assertEqual([r["solved"] for r in records], [True, False, True, False])
        self.assertEqual([r["eval_score"] for r in records], [1.0, 0.0, 1.0, 0.0])
        self.assertEqual([r["eval_details"]["reason"] for r in records],
                         [g.SOLVED, g.STATEMENT_MISMATCH, g.SOLVED, g.NO_SUBMISSION])
        self.assertTrue(all(r["eval_details"]["grader_version"] == CONFIG.version for r in records))
        self.assertEqual((records[2]["submitted_solution"], records[2]["reference_solution"]), ("18", "18"))
        self.assertNotIn("submitted_solution", records[0])  # not answer-style
        self.assertEqual(self.compiled, ["putnam_1962_a1", "putnam_2023_a1"])  # rejected ones never compile
        self.assertEqual((summary["solved"], summary["tasks"]), (2, 3))
        self.assertEqual(summary["answer_review"],
                         [{"problem_id": "putnam_2023_a1", "submitted_solution": "18", "reference_solution": "18"}])

    def test_metadata_records_version_and_latency_note(self):
        self.grade()
        meta = json.loads((self.run_dir / "metadata.json").read_text())
        grading = json.loads((self.run_dir / "grading.json").read_text())
        self.assertTrue(meta["graded"])
        self.assertEqual(meta["grading"]["grader_version"], CONFIG.version)
        self.assertEqual(grading["grader_config_sha256"], CONFIG.sha256)
        for text in (meta["grading"]["task_latency"], grading["task_latency"]):
            self.assertIn("excluded from task latency", text)
            self.assertIn("Phase 1", text)

    def test_writes_phase1_files(self):
        self.grade()
        names = sorted(p.name for p in self.run_dir.glob("*_putnambench-lean4_20260101_000000.json*"))
        self.assertEqual(names, [f"{kind}_putnambench-lean4_20260101_000000.{ext}" for kind, ext in (
            ("detailed-results", "jsonl"), ("metadata", "json"), ("metrics", "json"), ("output-data", "jsonl"))])
        metrics = json.loads((self.run_dir / "metrics_putnambench-lean4_20260101_000000.json").read_text())
        self.assertAlmostEqual(metrics["quality"]["acc"], 2 / 3)
        self.assertEqual(metrics["quality"]["eval_judge"], CONFIG.version)

    def test_idempotent(self):
        self.grade()
        first = (self.run_dir / "tasks.jsonl").read_text()
        self.grade()
        self.assertEqual((self.run_dir / "tasks.jsonl").read_text(), first)
        self.assertEqual(len(self.records()), 4)

    def test_verifier_failure_is_a_grader_error_not_a_verdict(self):
        def down(code, problem_id):
            raise LeanServerError("connection refused")
        summary = self.grade(down)
        records = self.records()
        self.assertIsNone(records[0]["solved"])
        self.assertEqual(records[0]["eval_details"]["verdict"], "grader_error")
        self.assertEqual(summary["grader_errors"], 2)
        self.assertFalse(json.loads((self.run_dir / "metadata.json").read_text())["graded"])
        # A later pass with a working Verifier replaces the grader errors.
        self.grade()
        self.assertTrue(self.records()[0]["solved"])

    def test_changed_problem_file_is_refused(self):
        (Path(self._tmp.name) / "pb" / "lean4" / "src" / "putnam_1962_a1.lean").write_text(SIMPLE_PROBLEM + "\n")
        with self.assertRaises(ValueError):
            self.grade()

    def test_unfinished_run_is_refused(self):
        (self.run_dir / "run_summary.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self.grade()


VERIFIER = os.environ.get("ARIA_GRADER_VERIFIER_URL")


@unittest.skipUnless(VERIFIER, "set ARIA_GRADER_VERIFIER_URL to a Kimina 4.33.1 instance")
class LiveVerifierTests(unittest.TestCase):
    def grade(self, submission, source=SIMPLE_PROBLEM, problem_id="putnam_1962_a1"):
        client = KiminaLeanClient(VERIFIER, timeout=300, http_timeout=360)
        original = g.parse_original(problem_id, source)
        return grade_putnambench.grade_task({"status": "completed", "final_response": lean_block(submission)},
                                            original, CONFIG, lambda code, pid: client.verify(code, pid))

    def test_correct_proof_is_solved(self):
        verdict = self.grade(fill(SIMPLE_PROBLEM, "by norm_num"))
        self.assertTrue(verdict.solved, verdict.message)

    def test_wrong_proof_is_a_compile_error(self):
        verdict = self.grade(fill(SIMPLE_PROBLEM, "by rfl\n  done"))
        self.assertEqual(verdict.reason, g.COMPILE_ERROR, verdict.message)

    def test_native_evaluation_is_caught_by_the_axiom_check(self):
        verdict = self.grade(fill(SIMPLE_PROBLEM, "by decide +native"))
        self.assertEqual(verdict.reason, g.UNEXPECTED_AXIOMS, verdict.message)

    def test_answer_problem_solved(self):
        source = ("import Mathlib\n\nabbrev putnam_1999_a1_solution : ℕ := sorry\n-- 4\n"
                  "theorem putnam_1999_a1 : putnam_1999_a1_solution = 2 + 2 :=\nsorry\n")
        verdict = self.grade(fill(source, "rfl", answer="4"), source, "putnam_1999_a1")
        self.assertTrue(verdict.solved, verdict.message)
        self.assertEqual(verdict.submitted_solution, "4")


if __name__ == "__main__":
    unittest.main()
