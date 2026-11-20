"""Offline smoke tests for the JSONL runner and backend contract."""
import tempfile
from pathlib import Path
import unittest
from aria_ta4_phase2.runners.run_putnambench import load_tasks
from aria_ta4_phase2.agents.deepseek_harness_agent import DeepSeekHarnessAgent


class HarnessPilotTests(unittest.TestCase):
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tasks.jsonl"
            path.write_text('{"task_id":"x","prompt":"Prove True"}\n', encoding="utf-8")
            self.assertEqual(len(load_tasks(path, 1)), 1)

    def test_duplicate_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tasks.jsonl"
            path.write_text('{"task_id":"x","prompt":"a"}\n{"task_id":"x","prompt":"b"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_tasks(path, 5)

    def test_agent_requires_context_manager(self):
        agent = DeepSeekHarnessAgent(provider="eidf-glm", model="glm-local", workspace=".", dsh_home=".", patch=".")
        with self.assertRaises(RuntimeError):
            agent.solve("x", "Prove True")


if __name__ == "__main__":
    unittest.main()
