"""Run provenance (issue #36): resolved identifiers, or explicitly unavailable ones, in the Run metadata."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from fake_engine import FakeEngine
from test_runner_offline import RunTestCase

from aria_ta4_phase2.metrics.phase1_files import build_phase1_metadata, engine_version
from aria_ta4_phase2.runners import provenance, run_putnambench

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"object": "list", "data": [{"id": "glm", "root": "/models/GLM", "max_model_len": 4096, "owned_by": "vllm"}]}


class EngineProvenanceTests(unittest.TestCase):
    def test_engine_reported_version_and_model(self):
        engine = FakeEngine(models=MODELS, version="0.22.1.dev3+g3d7020db")
        try:
            out = provenance.engine_provenance(engine.base_url, "glm")
        finally:
            engine.close()
        self.assertEqual(out["version"], "0.22.1.dev3+g3d7020db")
        self.assertEqual(out["served_model"],
                         {"id": "glm", "root": "/models/GLM", "max_model_len": 4096, "owned_by": "vllm"})

    def test_missing_values_are_marked_unavailable_not_guessed(self):
        engine = FakeEngine()  # no /version, and /v1/models lists nothing
        try:
            out = provenance.engine_provenance(engine.base_url, "glm")
        finally:
            engine.close()
        self.assertIsNone(out["version"]["value"])
        self.assertIn("no version", out["version"]["unavailable"])
        self.assertIn("not listed", out["served_model"]["unavailable"])

    def test_unreachable_engine_is_unavailable(self):
        def fail(url, timeout):
            raise OSError("connection refused")
        out = provenance.engine_provenance("http://127.0.0.1:9/v1", "glm", fetch=fail)
        self.assertIn("connection refused", out["version"]["unavailable"])
        self.assertIn("connection refused", out["served_model"]["unavailable"])

    def test_engine_root_drops_the_api_prefix(self):
        self.assertEqual(provenance.engine_root("http://h:18083/v1"), "http://h:18083")


class StaticProvenanceTests(unittest.TestCase):
    def test_deployment_manifest_recorded_with_hash(self):
        out = provenance.deployment_provenance(str(ROOT / "deploy/eidf/pins.yaml"))
        self.assertEqual(len(out["sha256"]), 64)
        self.assertIn("@sha256:", out["manifest"]["serving_engine"]["image"])

    def test_no_manifest_is_explicitly_unavailable(self):
        self.assertIn("deployment_manifest", provenance.deployment_provenance(None)["unavailable"])

    def test_dataset_lean_and_mathlib_pins(self):
        with tempfile.TemporaryDirectory() as tmp:
            lean = Path(tmp) / "lean4"
            lean.mkdir()
            (lean / "lean-toolchain").write_text("leanprover/lean4:v4.33.1\n")
            (lean / "lake-manifest.json").write_text(json.dumps(
                {"packages": [{"name": "mathlib", "rev": "0df444a", "inputRev": "v4.33.1"}]}))
            out = provenance.dataset_provenance(Path(tmp), "abc")
        self.assertEqual(out, {"putnambench_commit": "abc", "lean_toolchain": "leanprover/lean4:v4.33.1",
                               "mathlib": {"rev": "0df444a", "input_rev": "v4.33.1"}})
        missing = provenance.dataset_provenance(Path("/nonexistent"), None)
        self.assertIsNone(missing["lean_toolchain"]["value"])
        self.assertIsNone(missing["putnambench_commit"]["value"])

    def test_sdk_version_or_unavailable(self):
        sdk = provenance.package_version("deepseek-harness-sdk")
        self.assertTrue(isinstance(sdk, str) or sdk["value"] is None)
        self.assertIsNone(provenance.package_version("no-such-package-aria")["value"])


class RunMetadataProvenanceTests(RunTestCase):
    def test_run_metadata_has_provenance_and_engine_version_fallback(self):
        engine = FakeEngine(models={"data": [{"id": "glm", "root": "/m", "max_model_len": 1048576}]},
                            version="0.22.1")
        self.addCleanup(engine.close)
        from dataclasses import replace
        config = replace(self.config, llm_base_url=engine.base_url,
                         deployment_manifest=str(ROOT / "deploy/eidf/pins.yaml"))
        run_dir = run_putnambench.run(config)
        meta = json.loads((run_dir / "metadata.json").read_text())
        prov = meta["provenance"]
        self.assertEqual(prov["serving_engine"]["version"], "0.22.1")
        self.assertEqual(prov["serving_engine"]["served_model"]["max_model_len"], 1048576)
        self.assertEqual(prov["dataset"]["putnambench_commit"], "abc123")
        self.assertEqual(prov["harness"]["prompt_sha256"], meta["prompt_sha256"])
        self.assertEqual(len(prov["deployment"]["sha256"]), 64)
        self.assertIn("commit", prov["code"])
        # No engine_version label in the run config: the engine-reported version fills Phase 1's field.
        self.assertEqual(engine_version(meta), "0.22.1")
        metrics = {"putnambench": {"num_tasks": 3, "peak_task_concurrency": 1,
                                   "peak_simultaneous_model_requests": 1}}
        phase1 = build_phase1_metadata(meta, metrics, "putnambench-lean4_20260101_000000", "g")
        self.assertEqual(phase1["system_environment"]["vllm_version"], "0.22.1")
        self.assertEqual(phase1["putnambench"]["provenance"], prov)

    def test_label_wins_over_reported_version(self):
        meta = {"config": {"engine_version": "0.22.0"},
                "provenance": {"serving_engine": {"version": "0.22.1"}}}
        self.assertEqual(engine_version(meta), "0.22.0")
        self.assertIsNone(engine_version({"config": {}, "provenance": {"serving_engine": {"version": {
            "value": None, "unavailable": "x"}}}}))


if __name__ == "__main__":
    unittest.main()
