"""The shipped DeepSeek Harness patch wires every agent setting to the runner's environment."""
from pathlib import Path
import unittest

import yaml

from aria_ta4_phase2.runners.run_config import resolve_config
from aria_ta4_phase2.runners.run_putnambench import harness_environment

PATCH = Path(__file__).resolve().parents[1] / "configs/deepseek_harness/glm_openai.patch.yml"


class _Loader(yaml.SafeLoader):
    pass


_Loader.add_constructor("tag:yaml.org,2002:js", lambda loader, node: {"js": loader.construct_scalar(node)})


def load_patch():
    return yaml.load(PATCH.read_text(encoding="utf-8"), Loader=_Loader)


def row(rows, row_id):
    for item in rows:
        if item.get("id") == row_id:
            return item
        for inserted in item.get("insert", []):
            if inserted.get("id") == row_id:
                return inserted
    raise KeyError(row_id)


class HarnessPatchTests(unittest.TestCase):
    def setUp(self):
        self.rows = load_patch()
        self.text = PATCH.read_text(encoding="utf-8")

    def test_compaction_enabled_from_run_config(self):
        compaction = row(self.rows, "compaction-basic")
        self.assertNotIn("disabled", compaction)
        self.assertTrue(compaction["config"]["auto"])
        for key in ("thresholdRatio", "headroomTokens", "retainRatio"):
            self.assertIn("ARIA_COMPACTION_", compaction["config"][key]["js"])

    def test_thinking_on_with_preserved_reasoning(self):
        provider = row(self.rows, "llm-pi-ai")["config"]["providers"]["glm-openai"]
        model = provider["models"][0]
        self.assertEqual(set(model["reasoningEfforts"]), {"off", "high"})
        self.assertIn("LLM_CONTEXT_WINDOW", model["contextWindow"]["js"])
        compat = provider["compat"]
        self.assertEqual(compat["thinkingFormat"], "chat-template")
        self.assertEqual(compat["chatTemplateKwargs"]["enable_thinking"], {"$var": "thinking.enabled"})
        self.assertIn("ARIA_PRESERVE_THINKING", compat["chatTemplateKwargs"]["clear_thinking"]["js"])

    def test_lean_tool_timeout_from_run_config(self):
        lean = row(self.rows, "mcp-lean")["config"]
        self.assertIn("LEAN_TOOL_TIMEOUT_S", lean["env"]["LEAN_TOOL_TIMEOUT_S"]["js"])
        self.assertIn("LEAN_TOOL_TIMEOUT_S", lean["toolCallTimeoutMs"]["js"])

    def test_no_turn_limit(self):
        for word in ("maxSteps", "maxTurns", "maxIterations", "turnLimit"):
            self.assertNotIn(word, self.text)

    def test_every_env_var_the_patch_reads_is_set_by_the_runner(self):
        import re
        read = set(re.findall(r"process\.env\.([A-Z_]+)", self.text))
        config = resolve_config({
            "language": "lean4", "n": 1, "model": "m", "llm_base_url": "http://m/v1",
            "verifier_url": "http://v", "engine": "vllm", "accelerator": "H100", "accelerator_count": 8,
        }, {})
        self.assertEqual(read - set(harness_environment(config)), set())


if __name__ == "__main__":
    unittest.main()
