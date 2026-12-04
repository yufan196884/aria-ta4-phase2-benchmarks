"""Ablation planning and summary (#46): comparability checks and explicit unavailable metrics."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "ablations" / "putnambench_diagnostic.yaml"
DIAGNOSTIC = ROOT / "configs" / "runs" / "putnambench_lean4_diagnostic.yaml"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plan_ablations = _load("plan_ablations")
summarize_ablations = _load("summarize_ablations")
SETS = {"mathlib_revision": "a" * 40, "submission_verifier_url": "http://sub:8000",
        "lean_incremental_url": "http://inc:8002"}


class PlanTests(unittest.TestCase):
    def plan(self, manifest=None, stage="diagnostic", sets=SETS, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            path = MANIFEST
            if manifest is not None:
                path = Path(tmp) / "m.yaml"
                path.write_text(yaml.safe_dump(manifest))
            return plan_ablations.build_plan(path, stage, sets, None, kwargs.get("allow_missing", False),
                                             ROOT, Path(tmp))

    def manifest(self):
        data = yaml.safe_load(MANIFEST.read_text())
        data["base_config"] = str(DIAGNOSTIC.relative_to(ROOT))
        return data

    def test_diagnostic_settings_are_the_issue_settings(self):
        config = yaml.safe_load(DIAGNOSTIC.read_text())
        self.assertEqual({k: config[k] for k in ("n", "concurrency", "wall_clock_cap_s", "token_cap",
                                                 "verify_lean_timeout_s", "max_output_tokens_per_request",
                                                 "context_window", "compaction_threshold_ratio",
                                                 "compaction_headroom_tokens", "compaction_retain_ratio",
                                                 "thinking", "preserve_thinking")},
                         dict(n=1, concurrency=1, wall_clock_cap_s=14400, token_cap=2000000,
                              verify_lean_timeout_s=120, max_output_tokens_per_request=262144,
                              context_window=1048576, compaction_threshold_ratio=0.8,
                              compaction_headroom_tokens=65536, compaction_retain_ratio=0.16,
                              thinking=True, preserve_thinking=True))

    def test_frozen_sets_resolve_and_variants_differ_only_in_declared_factors(self):
        for stage in ("diagnostic", "ablation"):
            plan, configs = self.plan(stage=stage)
            self.assertEqual(plan["problem_ids"][0], "putnam_1962_a1")
            self.assertTrue(all(v["runnable"] for v in plan["variants"].values()))
        self.assertNotIn("agent_mode", configs["A"])  # A's checkout predates the field
        self.assertEqual(plan["variants"]["D"]["factors"], ["discovery", "submission_policy"])

    def test_refuses_confounded_or_incomplete_plans(self):
        seeded = self.manifest()
        seeded["variants"]["C"]["overrides"]["seed_base"] = 7
        undeclared = self.manifest()
        undeclared["variants"]["D"]["factors"] = ["discovery"]
        wrong_ids = self.manifest()
        wrong_ids["stages"]["diagnostic"]["problem_ids"] = ["putnam_1962_a2"]
        for manifest in (seeded, undeclared, wrong_ids):
            with self.assertRaises(SystemExit):
                self.plan(manifest)
        with self.assertRaises(SystemExit):
            self.plan(sets={})
        plan, _ = self.plan(sets={}, allow_missing=True)
        self.assertEqual(plan["variants"]["E"]["missing"],
                         ["lean_incremental_url", "mathlib_revision", "submission_verifier_url"])


class SummaryTests(unittest.TestCase):
    def run_dir(self, root: Path, name: str, config: dict, graded: bool = True, commit: str = "abc1234") -> Path:
        run = root / name
        run.mkdir()
        (run / "metadata.json").write_text(json.dumps({"config": config, "provenance": {"code": {"commit": commit}}}))
        (run / "tasks.jsonl").write_text(json.dumps({"problem_id": "putnam_1962_a1", "status": "wall_clock_exhausted",
                                                     "limitation": None}) + "\n")
        (run / "verifier-calls.jsonl").write_text(
            json.dumps({"status": "lean_errors", "lean_time_s": 1.5, "queue_time_s": None, "latency_s": 2.0}) + "\n"
            + json.dumps({"status": "tool_error", "error_type": "compile_timeout", "latency_s": 120}) + "\n")
        (run / "detailed-results_x.jsonl").write_text(json.dumps({"reasoning_tokens": None}) + "\n")
        if graded:
            (run / "metrics_x.json").write_text(json.dumps({
                "performance": {"e2e_s": 7200.0, "ttft": 0.5, "output_throughput_tok_s": 40.0,
                                "avg_e2e_latency_s": 7200.0},
                "quality": {"acc": 0.0},
                "agentic": {"total_input_tokens": 10},
                "putnambench": {"solved": 0, "avg_tool_wait_s": 3.0,
                                "requests_by_kind": {"compaction": {"requests": 2}},
                                "token_accounting": {"output_tokens_total": 900,
                                                     "cached_tokens": {"hit_rate_over_reported_requests": None}}}}))
        return run

    def test_unavailable_metrics_are_explicit_and_drift_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_dir = root / "plan"
            plan_dir.mkdir()
            base = {"model": "glm", "accelerator_count": 8, "seed_base": 42, "agent_mode": "full-source-v1"}
            (plan_dir / "B.yaml").write_text(yaml.safe_dump(base))
            (plan_dir / "C.yaml").write_text(yaml.safe_dump({**base, "agent_mode": "file-edit-v1"}))
            plan = {"manifest": "m", "stage": "diagnostic", "problem_ids": ["putnam_1962_a1"], "variants": {
                "B": {"repo_ref": "abc1234", "levels": {}, "compare_to": None, "factors": [], "optional": False},
                "C": {"repo_ref": "abc1234", "levels": {}, "compare_to": "B", "factors": ["workspace"],
                      "optional": False},
                "E": {"repo_ref": "abc1234", "levels": {}, "compare_to": "C", "factors": [], "optional": True}}}
            runs = {"B": self.run_dir(root, "b", base),
                    "C": self.run_dir(root, "c", {**base, "agent_mode": "file-edit-v1", "seed_base": 7}, graded=False)}
            summary = summarize_ablations.compare(plan, plan_dir, runs)
        b, c = summary["variants"]["B"], summary["variants"]["C"]
        self.assertTrue(b["comparable"])
        self.assertEqual(b["resources"]["gpu_hours"]["value"], 16.0)
        self.assertIn("unavailable", b["tokens"]["reasoning_tokens"])
        self.assertIn("unavailable", b["tokens"]["cache_hit_rate"])
        self.assertIn("unavailable", b["resources"]["gpu_utilization"])
        self.assertIn("unavailable", b["lean"]["verifier_wait_s"])
        self.assertEqual(b["lean"]["compile_timeouts"]["value"], 1)
        self.assertFalse(c["graded"])
        self.assertIn("unavailable", c["success"]["solved"])
        self.assertFalse(c["comparable"])
        self.assertTrue(any("seed_base" in n for n in c["notes"]))
        self.assertIn("optional", summary["variants"]["E"]["unavailable"])
        self.assertIn("| Solved | 0 | n/a | not run |", summarize_ablations.markdown(summary))


if __name__ == "__main__":
    unittest.main()
