"""Cost (tasks/$) and energy estimates against a hand-calculated H100 example."""
from dataclasses import replace
import unittest

from aria_ta4_phase2.metrics import aggregator as agg
from aria_ta4_phase2.metrics import cost_energy as ce
from aria_ta4_phase2.runners.run_config import resolve_config

from test_phase1_metrics import record, request

# Hand-calculated example: 8x H100 with two Xeon 8468 hosts, average task concurrency 2,
# each Task 900 s long, 600 s of it in model requests (LLM-active) and 300 s Tool wait.
#
#   lifetime         = 5 x 365 x 24 h x 0.9                          = 39,420 h
#   GPU $/h          = 27,000 x 8 x 1.2 / 39,420 + 700 x 8 / 1000 x 0.15
#                    = 6.575342 + 0.84                               = 7.415342
#   CPU $/h          = 7,214 x 2 x 1.2 / 39,420 + 350 x 2 / 1000 x 0.15
#                    = 0.439209 + 0.105                              = 0.544209
#   GPU $/task       = 600 x 7.415342 / 3600 / 2                     = 0.617945
#   CPU $/task       = 300 x 0.544209 / 3600 / 2                     = 0.022675
#   buy $/task       = 0.640621  ->  tasks/$ = 1.560986
#   rent at $2/GPU-h = 900 x 2 x 8 / 3600 / 2 = $2.00  ->  tasks/$ = 0.5
#   energy with a 100 W/GPU idle draw (a test value; the catalog has none):
#     J/task         = ((700 x 8 + 350 x 2) x 600 + 100 x 8 x 300) / 2 = 2,010,000 J
#     tasks/kJ       = 1000 / 2,010,000                              = 4.975124e-4
#     token/J        = 50,000 / 2,010,000                            = 0.024876
H100_X8 = {"gpu_type": "H100", "num_gpus": 8}


def h100_run(rent=None):
    """Two fully overlapping Tasks of 900 s in a 900 s Run (concurrency 2), 600 s of requests each."""
    records = [record(0, start=0, wall=900.0), record(1, start=0, wall=900.0)]
    rows = [request(task, 0, output_tokens=50_000, prefill=100.0, decode=500.0) for task in (0, 1)]
    return agg.compute_metrics(n=2, records=records, rows=rows, wall_time_s=900.0, eval_judge="g",
                               hardware=H100_X8, rent_usd_per_gpu_hour=rent)


class CatalogTests(unittest.TestCase):
    def test_h100_entry(self):
        hw = ce.resolve_hardware("H100")
        self.assertEqual((hw.key, hw.gpu_price_usd, hw.gpu_tdp_w), ("h100", 27000.0, 700))
        self.assertEqual((hw.num_cpus, hw.cpu_key, hw.cpu_tdp_w), (2, "xeon-8468", 350))
        self.assertEqual(hw.tier, "datacentre")

    def test_has_every_teasbench_entry(self):
        for key in ("a100", "h100", "h200", "b200", "b300", "gb10", "mi355x", "blackhole-p150b", "cs3"):
            self.assertIsNotNone(ce.GPU_SPECS[key]["price_per_unit_usd"], key)
            self.assertIn(key, ce.GPU_HOST_CPU)

    def test_labels_ignore_case_and_punctuation(self):
        for label in ("h100", "H100", " h-100 "):
            self.assertEqual(ce.catalog_key(label), "h100")
        self.assertEqual(ce.catalog_key("RTX 6000"), "rtx6000")
        self.assertEqual(ce.catalog_key("MI355X"), "mi355x")
        self.assertIsNone(ce.catalog_key("TPU v5"))

    def test_missing_values_are_explicit_placeholders(self):
        rtx = ce.resolve_hardware("RTX 6000")
        self.assertIsNone(rtx.gpu_price_usd)
        self.assertIsNone(rtx.gpu_tdp_w)
        self.assertTrue(any("not in the TEASBench catalog" in n for n in rtx.notes))
        self.assertIsNone(ce.resolve_hardware("H100").idle_draw_w_per_gpu)
        self.assertIn(ce.IDLE_DRAW_NOTE, ce.resolve_hardware("H100").notes)


class HandCalculatedH100Tests(unittest.TestCase):
    def setUp(self):
        self.m = h100_run(rent=2.0)
        self.cost = self.m["cost"]

    def test_time_split_and_concurrency(self):
        self.assertAlmostEqual(self.cost["average_task_concurrency"], 2.0)
        self.assertAlmostEqual(self.cost["avg_llm_active_s"], 600.0)
        self.assertAlmostEqual(self.cost["avg_tool_wait_s"], 300.0)

    def test_buy(self):
        buy = self.cost["buy"]
        self.assertAlmostEqual(buy["lifetime_hours"], 39420.0)
        self.assertAlmostEqual(buy["gpu"]["effective_hourly_rate_usd"], 7.415342, places=6)
        self.assertAlmostEqual(buy["cpu"]["effective_hourly_rate_usd"], 0.544209, places=6)
        self.assertAlmostEqual(buy["gpu_cost_per_task_usd"], 0.617945, places=6)
        self.assertAlmostEqual(buy["cpu_cost_per_task_usd"], 0.022675, places=6)
        self.assertAlmostEqual(buy["cost_per_task_usd"], 0.640621, places=6)
        self.assertAlmostEqual(buy["tasks_per_usd"], 1.560986, places=6)

    def test_rent(self):
        rent = self.cost["rent"]
        self.assertEqual(rent["price_per_gpu_hour_usd"], 2.0)
        self.assertAlmostEqual(rent["cost_per_task_usd"], 2.0)
        self.assertAlmostEqual(rent["tasks_per_usd"], 0.5)

    def test_hardware_label_recorded(self):
        self.assertEqual((self.cost["hardware_label"], self.cost["catalog_key"], self.cost["num_gpus"]),
                         ("H100", "h100", 8))

    def test_energy_is_null_while_idle_draw_is_a_placeholder(self):
        energy = self.m["energy"]
        self.assertTrue(energy["is_estimate"])
        self.assertEqual(energy["basis"], "nameplate")
        for name in ("joules_per_task", "tasks_per_kj", "decode_tokens_per_joule"):
            self.assertIsNone(energy[name], name)
        self.assertIn(ce.IDLE_DRAW_NOTE, energy["notes"])

    def test_energy_with_an_idle_draw(self):
        hw = replace(ce.resolve_hardware("H100"), idle_draw_w_per_gpu=100.0)
        energy = ce.compute_cost_energy(
            hardware_label="H100", num_gpus=8, rent_usd_per_gpu_hour=None, avg_e2e_latency_s=900.0,
            avg_llm_active_s=600.0, avg_tool_wait_s=300.0, avg_output_tokens=50_000.0,
            average_task_concurrency=2.0, hardware=hw)["energy"]
        self.assertAlmostEqual(energy["joules_per_task"], 2_010_000.0)
        self.assertAlmostEqual(energy["tasks_per_kj"], 1000 / 2_010_000)
        self.assertAlmostEqual(energy["decode_tokens_per_joule"], 50_000 / 2_010_000)

    def test_phase1_sections_unchanged(self):
        for section in ("performance", "agentic", "quality", "hardware"):
            self.assertFalse({"cost", "energy", "tasks_per_usd"} & self.m[section].keys(), section)


class NullCostTests(unittest.TestCase):
    def test_no_rent_price_means_no_rent_cost(self):
        rent = h100_run()["cost"]["rent"]
        self.assertIsNone(rent["cost_per_task_usd"])
        self.assertIsNone(rent["tasks_per_usd"])
        self.assertIn("rent_usd_per_gpu_hour", rent["note"])

    def test_placeholder_hardware_gives_null_buy_and_energy(self):
        m = agg.compute_metrics(n=1, records=[record(0, start=0, wall=10.0)], rows=[], wall_time_s=10.0,
                                eval_judge="g", hardware={"gpu_type": "RTX 6000", "num_gpus": 1},
                                rent_usd_per_gpu_hour=1.0)
        self.assertEqual(m["cost"]["catalog_key"], "rtx6000")
        self.assertIsNone(m["cost"]["buy"]["tasks_per_usd"])
        self.assertIsNone(m["cost"]["buy"]["gpu"]["effective_hourly_rate_usd"])
        self.assertIsNone(m["energy"]["joules_per_task"])
        self.assertAlmostEqual(m["cost"]["rent"]["tasks_per_usd"], 360.0)  # rent needs no catalog entry

    def test_uncatalogued_label(self):
        m = agg.compute_metrics(n=1, records=[], rows=[], wall_time_s=0.0, eval_judge="g",
                                hardware={"gpu_type": "TPU v5", "num_gpus": 4})
        self.assertIsNone(m["cost"]["catalog_key"])
        self.assertIsNone(m["cost"]["buy"])
        self.assertIsNone(m["energy"]["joules_per_task"])
        self.assertTrue(any("not in the catalog" in n for n in m["cost"]["notes"]))


class RunConfigTests(unittest.TestCase):
    BASE = {"language": "lean4", "n": 1, "model": "m", "llm_base_url": "http://m:1/v1",
            "verifier_url": "http://v:2", "engine": "vllm", "accelerator": "H100", "accelerator_count": 8}

    def test_rent_price_defaults_to_null_and_is_overridable(self):
        self.assertIsNone(resolve_config(self.BASE, {}).rent_usd_per_gpu_hour)
        self.assertEqual(resolve_config(self.BASE, {"rent_usd_per_gpu_hour": "2.16"}).rent_usd_per_gpu_hour, 2.16)

    def test_rent_price_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "rent_usd_per_gpu_hour"):
            resolve_config({**self.BASE, "rent_usd_per_gpu_hour": 0}, {})


if __name__ == "__main__":
    unittest.main()
