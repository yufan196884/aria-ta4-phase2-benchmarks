"""Platform deployment recipes stay consistent with the runner and with themselves."""
from pathlib import Path
import unittest

import yaml

from aria_ta4_phase2.runners.run_config import load_yaml, resolve_config

ROOT = Path(__file__).resolve().parents[1]
EIDF = ROOT / "deploy/eidf"


PINS = yaml.safe_load((EIDF / "pins.yaml").read_text())
# Recipes that are part of a Run, mapped to their entry in pins.yaml.
PINNED_RECIPES = {
    "vllm-glm53-flash.yaml": PINS["serving_engine"]["image"],
    "kimina-grader.yaml": PINS["verifiers"]["grader"]["image"],
    "kimina-verifier.yaml": PINS["verifiers"]["agent"]["image"],
    "runner-job.yaml": PINS["runner"]["image"],
    "grader-job.yaml": PINS["runner"]["image"],
}


def job_container(name):
    docs = [d for d in yaml.safe_load_all((EIDF / name).read_text()) if d]
    job = next(d for d in docs if d["kind"] == "Job")
    return job["spec"]["template"]["spec"]["containers"][0]


def vllm_arg_list():
    return [str(a) for a in job_container("vllm-glm53-flash.yaml")["args"]]


def vllm_args():
    args = vllm_arg_list()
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


class PinnedDeploymentTests(unittest.TestCase):
    """Issue #36: Runs resolve to immutable artifacts, recorded in pins.yaml."""

    def test_every_recipe_parses(self):
        for path in EIDF.rglob("*.yaml"):
            with self.subTest(path=path.name):
                self.assertTrue([d for d in yaml.safe_load_all(path.read_text()) if d] is not None)

    def test_recipes_use_exactly_the_pinned_images(self):
        for name, pinned in PINNED_RECIPES.items():
            with self.subTest(recipe=name):
                self.assertEqual(job_container(name)["image"], pinned)

    def test_images_are_pinned_by_digest_or_explicitly_pending(self):
        pending = {PINS["verifiers"]["agent"]["image"]: PINS["verifiers"]["agent"].get("pending")}
        for name, image in PINNED_RECIPES.items():
            with self.subTest(recipe=name):
                self.assertNotRegex(image, r":nightly$")  # never a mutable nightly tag alone
                if "@sha256:" in image:
                    self.assertRegex(image, r"@sha256:[0-9a-f]{64}$")
                else:
                    self.assertTrue(pending.get(image), f"{image} has no digest and no documented reason")
        self.assertIn("@sha256:", PINS["serving_engine"]["image"])
        self.assertIn("@sha256:", PINS["verifiers"]["grader"]["image"])  # independent grading is pinned

    def test_no_recipe_repulls_a_mutable_tag(self):
        for name in PINNED_RECIPES:
            with self.subTest(recipe=name):
                self.assertNotEqual(job_container(name).get("imagePullPolicy"), "Always")

    def test_serving_args_match_the_manifest(self):
        self.assertEqual(vllm_arg_list(), [str(a) for a in PINS["serving_engine"]["serving_args"]])
        env = {e["name"]: e.get("value") for e in job_container("vllm-glm53-flash.yaml")["env"]}
        for key, value in PINS["serving_engine"]["serving_env"].items():
            self.assertEqual(env[key], value)

    def test_prefix_cache_and_cached_token_reporting_enabled(self):
        args = vllm_args()
        self.assertIn("--enable-prefix-caching", args)
        self.assertIn("--enable-prompt-tokens-details", args)  # usage.prompt_tokens_details.cached_tokens

    def test_baseline_serving_configuration_preserved(self):
        args = vllm_args()
        for flag, value in {"--tensor-parallel-size": "8", "--max-model-len": "1048576", "--max-num-seqs": "16",
                            "--reasoning-parser": "glm47", "--tool-call-parser": "glm47",
                            "--tokenizer-mode": "glm5_next"}.items():
            self.assertEqual(args[flag], value)

    def test_smoke_config_records_the_manifest(self):
        config = resolve_config(load_yaml(EIDF / "runs/putnambench_lean4_smoke.yaml"), {})
        self.assertEqual(config.deployment_manifest, "deploy/eidf/pins.yaml")
        self.assertTrue((ROOT / config.deployment_manifest).is_file())

    def test_lean_pins_match_putnambench(self):
        toolchain = ROOT / "third_party/PutnamBench/lean4/lean-toolchain"
        if not toolchain.is_file():
            self.skipTest("PutnamBench submodule not checked out")
        self.assertEqual(PINS["verifiers"]["lean_toolchain"], toolchain.read_text().strip())


if __name__ == "__main__":
    unittest.main()
