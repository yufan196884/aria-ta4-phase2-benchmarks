"""Run config and CLI resolution, without a live model or Verifier."""
import contextlib
import io
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest

from aria_ta4_phase2.runners.run_config import resolve_config, run_dir_for
from aria_ta4_phase2.runners.run_putnambench import parse_config
from aria_ta4_phase2.tasks.putnambench import LanguageNotImplementedError

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE = {
    "language": "lean4", "n": 100, "model": "glm-5.3-flash",
    "llm_base_url": "http://localhost:8000/v1", "verifier_url": "http://localhost:8001",
    "engine": "vllm", "accelerator": "H100", "accelerator_count": 8,
}


class ResolveConfigTests(unittest.TestCase):
    def test_defaults_applied(self):
        config = resolve_config(BASE, {})
        self.assertEqual(config.concurrency, 1)
        self.assertEqual(config.results_root, "results")

    def test_cli_overrides_win_and_none_is_ignored(self):
        config = resolve_config(BASE, {"n": 1, "engine": "sglang", "model": None})
        self.assertEqual((config.n, config.engine, config.model), (1, "sglang", "glm-5.3-flash"))

    def test_missing_required(self):
        values = dict(BASE)
        del values["llm_base_url"]
        with self.assertRaisesRegex(ValueError, "llm_base_url"):
            resolve_config(values, {})

    def test_unknown_field(self):
        with self.assertRaisesRegex(ValueError, "Unknown run config field"):
            resolve_config({**BASE, "temprature": 1.0}, {})

    def test_bad_values(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            resolve_config(BASE, {"n": 0})
        with self.assertRaisesRegex(ValueError, "integer"):
            resolve_config({**BASE, "n": "lots"}, {})
        with self.assertRaisesRegex(ValueError, "URL"):
            resolve_config({**BASE, "verifier_url": "lean-server:8000"}, {})

    def test_unimplemented_language(self):
        with self.assertRaisesRegex(LanguageNotImplementedError, "not implemented"):
            resolve_config(BASE, {"language": "coq"})

    def test_agent_setting_defaults(self):
        config = resolve_config(BASE, {})
        self.assertEqual(config.verify_lean_timeout_s, 120.0)
        self.assertEqual(config.wall_clock_cap_s, 3600.0)
        self.assertIsNone(config.token_cap)  # off by default
        self.assertEqual((config.temperature, config.top_p, config.seed_base), (1.0, None, 42))
        self.assertEqual(config.context_window, 1_048_576)
        self.assertTrue(config.thinking and config.preserve_thinking)
        self.assertEqual([config.task_seed(i) for i in (0, 1, 99)], [42, 43, 141])

    def test_agent_settings_from_yaml_and_cli_strings(self):
        config = resolve_config({**BASE, "top_p": 0.95, "thinking": False},
                                {"temperature": "0.6", "seed_base": "7", "preserve_thinking": "false",
                                 "verify_lean_timeout_s": "30"})
        self.assertEqual((config.temperature, config.top_p, config.seed_base), (0.6, 0.95, 7))
        self.assertEqual((config.thinking, config.preserve_thinking), (False, False))
        self.assertEqual(config.verify_lean_timeout_s, 30.0)
        self.assertIsNone(resolve_config({**BASE, "top_p": 0.9}, {"top_p": "null"}).top_p)
        self.assertEqual(resolve_config(BASE, {"token_cap": "200000"}).token_cap, 200_000)
        self.assertIsNone(resolve_config({**BASE, "token_cap": 5}, {"token_cap": "null"}).token_cap)

    def test_bad_agent_settings(self):
        for override, message in [
            ({"verify_lean_timeout_s": 0}, "verify_lean_timeout_s"),
            ({"wall_clock_cap_s": 0}, "wall_clock_cap_s"),
            ({"token_cap": 0}, "token_cap"),
            ({"top_p": 1.5}, "top_p"),
            ({"temperature": -1}, "temperature"),
            ({"thinking": "maybe"}, "true or false"),
            ({"compaction_threshold_ratio": 1.2}, "compaction_threshold_ratio"),
            ({"context_window": 70000}, "too small"),
        ]:
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, message):
                resolve_config({**BASE, **override}, {})

    def test_compaction_threshold_tokens(self):
        # min(0.8 * window, window - max output per request - headroom)
        self.assertEqual(resolve_config(BASE, {}).compaction_threshold_tokens(), 838_860)
        small = resolve_config(BASE, {"context_window": 131_072})
        self.assertEqual(small.compaction_threshold_tokens(), 131_072 - 8192 - 65536)

    def test_run_dir_layout(self):
        config = resolve_config({**BASE, "model": "zai-org/GLM-5.3-Flash"}, {})
        stamp = datetime(2026, 11, 22, 12, 0, 0, tzinfo=timezone.utc)
        self.assertEqual(
            run_dir_for(config, stamp),
            Path("results/zai-org_GLM-5.3-Flash/putnambench-lean4/H100-x-8/vllm/concurrency-1/20261122T120000Z"),
        )


class ParseConfigTests(unittest.TestCase):
    def test_yaml_plus_cli_flags(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "run.yaml"
            path.write_text("\n".join(f"{k}: {v}" for k, v in BASE.items()) + "\n", encoding="utf-8")
            config = parse_config(["--config", str(path), "--n", "1", "--accelerator-count", "4",
                                   "--llm-base-url", "http://10.0.0.5:8000/v1"])
        self.assertEqual(config.n, 1)
        self.assertEqual(config.accelerator_count, 4)
        self.assertEqual(config.llm_base_url, "http://10.0.0.5:8000/v1")

    def test_cli_error_exits(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "run.yaml"
            path.write_text("language: isabelle\n", encoding="utf-8")
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse_config(["--config", str(path)])

    def test_shipped_config_resolves(self):
        config = parse_config(["--config", str(REPO_ROOT / "configs/runs/putnambench_lean4.yaml")])
        self.assertEqual((config.language, config.n), ("lean4", 100))
        self.assertEqual(config, resolve_config({k: getattr(config, k) for k in BASE}, {}),
                         "shipped config should spell out the documented defaults")

    def test_cli_agent_setting_flags(self):
        config = parse_config(["--config", str(REPO_ROOT / "configs/runs/putnambench_lean4.yaml"),
                               "--top-p", "0.95", "--thinking", "false", "--verify-lean-timeout-s", "90"])
        self.assertEqual((config.top_p, config.thinking, config.verify_lean_timeout_s), (0.95, False, 90.0))


if __name__ == "__main__":
    unittest.main()
