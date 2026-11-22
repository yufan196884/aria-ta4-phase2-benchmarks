"""End-to-end Run with a fake harness agent: no live model or Verifier."""
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from aria_ta4_phase2.agents.deepseek_harness_agent import HarnessTaskResult
from aria_ta4_phase2.runners import run_putnambench
from aria_ta4_phase2.runners.run_config import resolve_config
from aria_ta4_phase2.tasks.putnambench_prompt import PROMPT_VERSION, prompt_sha256


class FakeAgent:
    messages: list[str] = []
    kwargs: dict = {}

    def __init__(self, **kwargs):
        FakeAgent.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def solve(self, task_id, prompt):
        FakeAgent.messages.append(prompt)
        if task_id.endswith("b1"):
            raise ConnectionError("engine down")
        return HarnessTaskResult(task_id, "```lean\n```", "completed", "s-" + task_id, 3)


class OfflineRunTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        src = root / "pb" / "lean4" / "src"
        src.mkdir(parents=True)
        for name in ("putnam_1962_a1", "putnam_1962_b1", "putnam_1962_a2"):
            (src / f"{name}.lean").write_text(f"theorem {name} : True :=\n  sorry\n", encoding="utf-8")
        (src / "lakefile.lean").write_text("-- not a problem\n", encoding="utf-8")
        patch = root / "patch.yml"
        patch.write_text("- id: x\n", encoding="utf-8")
        self.config = resolve_config({
            "language": "lean4", "n": 3, "model": "glm", "llm_base_url": "http://m:1/v1",
            "verifier_url": "http://v:2", "engine": "vllm", "accelerator": "H100",
            "accelerator_count": 8, "results_root": str(root / "results"),
            "putnambench_root": str(root / "pb"), "harness_patch": str(patch),
        }, {})
        FakeAgent.messages = []
        FakeAgent.kwargs = {}
        self.patches = [
            mock.patch("aria_ta4_phase2.agents.deepseek_harness_agent.DeepSeekHarnessAgent", FakeAgent),
            mock.patch.object(run_putnambench, "putnambench_commit", return_value="abc123"),
            mock.patch.object(run_putnambench, "harness_available", return_value=True),
            mock.patch.dict("os.environ", {}),
            mock.patch("builtins.print"),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self._tmp.cleanup()

    def test_run_writes_metadata_and_task_records(self):
        run_dir = run_putnambench.run(self.config)
        self.assertEqual(run_dir.parent.name, "concurrency-1")
        meta = json.loads((run_dir / "metadata.json").read_text())
        self.assertEqual(meta["config"], self.config.to_dict())
        self.assertEqual(meta["putnambench_commit"], "abc123")
        self.assertEqual(meta["prompt_version"], PROMPT_VERSION)
        self.assertEqual(meta["prompt_sha256"], prompt_sha256())
        self.assertEqual(len(meta["harness_patch_sha256"]), 64)
        self.assertEqual(meta["problem_ids"], ["putnam_1962_a1", "putnam_1962_a2", "putnam_1962_b1"])
        records = [json.loads(line) for line in (run_dir / "tasks.jsonl").read_text().splitlines()]
        self.assertEqual([r["status"] for r in records], ["completed", "completed", "error"])
        self.assertIn("theorem putnam_1962_a1 : True :=\n  sorry\n", FakeAgent.messages[0])

    def test_agent_settings_recorded_and_passed_to_harness(self):
        run_dir = run_putnambench.run(self.config)
        settings = json.loads((run_dir / "metadata.json").read_text())["agent_settings"]
        self.assertEqual(settings["verify_lean"]["timeout_s"], 60.0)
        self.assertEqual(settings["sampling"]["temperature"], 1.0)
        self.assertIsNone(settings["sampling"]["top_p"])
        self.assertEqual(settings["context_window"], 1_048_576)
        self.assertTrue(settings["compaction"]["enabled"])
        self.assertEqual(settings["compaction"]["threshold_tokens"], self.config.compaction_threshold_tokens())
        self.assertIsNone(settings["turn_limit"])
        self.assertTrue(settings["thinking"]["enabled"])
        self.assertTrue(settings["thinking"]["reasoning_tokens_counted_as_output"])

        records = [json.loads(line) for line in (run_dir / "tasks.jsonl").read_text().splitlines()]
        self.assertEqual([r["seed"] for r in records], [42, 43, 44])
        self.assertTrue(all("output_tokens" in r["usage"] for r in records))
        self.assertEqual(FakeAgent.kwargs["reasoning_effort"], "high")

        import os
        self.assertEqual(os.environ["LEAN_TOOL_TIMEOUT_S"], "60")
        self.assertEqual(os.environ["LLM_CONTEXT_WINDOW"], "1048576")
        self.assertEqual(os.environ["ARIA_PRESERVE_THINKING"], "true")
        self.assertTrue(os.environ["LLM_BASE_URL"].startswith("http://127.0.0.1:"))  # the sampling proxy
        self.assertTrue(os.environ["LLM_BASE_URL"].endswith("/v1"))

    def test_thinking_off_is_passed_to_harness(self):
        run_putnambench.run(replace(self.config, thinking=False))
        self.assertEqual(FakeAgent.kwargs["reasoning_effort"], "off")

    def test_refuses_to_overwrite_run_dir(self):
        stamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
        with mock.patch.object(run_putnambench, "datetime") as fake_dt:
            fake_dt.now.return_value = stamp
            run_putnambench.run(self.config)
            with self.assertRaises(FileExistsError):
                run_putnambench.run(self.config)

    def test_concurrency_above_one_not_implemented(self):
        with self.assertRaises(NotImplementedError):
            run_putnambench.run(replace(self.config, concurrency=2))


if __name__ == "__main__":
    unittest.main()
