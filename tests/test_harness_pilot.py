"""Offline tests for the DeepSeek Harness backend contract."""
import unittest

from aria_ta4_phase2.agents.deepseek_harness_agent import DeepSeekHarnessAgent


class HarnessAgentTests(unittest.TestCase):
    def test_agent_requires_context_manager(self):
        agent = DeepSeekHarnessAgent(provider="eidf-glm", model="glm-local", workspace=".", dsh_home=".", patch=".")
        with self.assertRaises(RuntimeError):
            agent.solve("x", "Prove True")


if __name__ == "__main__":
    unittest.main()
