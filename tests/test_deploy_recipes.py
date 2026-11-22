"""Platform deployment recipes stay consistent with the runner and with themselves."""
from pathlib import Path
import unittest

import yaml

from aria_ta4_phase2.runners.run_config import load_yaml, resolve_config

ROOT = Path(__file__).resolve().parents[1]
EIDF = ROOT / "deploy/eidf"


def vllm_args():
    docs = [d for d in yaml.safe_load_all((EIDF / "vllm-glm53-flash.yaml").read_text()) if d]
    job = next(d for d in docs if d["kind"] == "Job")
    args = job["spec"]["template"]["spec"]["containers"][0]["args"]
    return {flag: value for flag, value in zip(args, args[1:] + [None]) if flag.startswith("--")}


class EidfRecipeTests(unittest.TestCase):
    def test_runner_code_has_no_platform_logic(self):
        for path in (ROOT / "src/aria_ta4_phase2").rglob("*.py"):
            self.assertNotIn("eidf", path.read_text(encoding="utf-8").lower(), path)

    def test_smoke_config_matches_vllm_recipe(self):
        config = resolve_config(load_yaml(EIDF / "runs/putnambench_lean4_smoke.yaml"), {})
        args = vllm_args()
        self.assertEqual(config.n, 1)
        self.assertEqual(config.model, args["--served-model-name"])
        self.assertEqual(config.context_window, int(args["--max-model-len"]))
        self.assertEqual(config.accelerator_count, int(args["--tensor-parallel-size"]))
        self.assertTrue(config.llm_base_url.endswith(f":{args['--port']}/v1"))
        self.assertTrue((ROOT / config.harness_patch).is_file())

    def test_vllm_comments_state_the_actual_context(self):
        text = (EIDF / "vllm-glm53-flash.yaml").read_text()
        self.assertNotIn("131072", text)
        self.assertIn("1,048,576", text)


if __name__ == "__main__":
    unittest.main()
