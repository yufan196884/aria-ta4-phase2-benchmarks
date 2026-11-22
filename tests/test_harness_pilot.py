"""Offline tests for the DeepSeek Harness backend contract."""
import tempfile
import unittest
from unittest import mock

from aria_ta4_phase2.agents import deepseek_harness_agent
from aria_ta4_phase2.agents.deepseek_harness_agent import DeepSeekHarnessAgent


class FakeRuntime:
    instances: list["FakeRuntime"] = []

    def __init__(self, **kwargs):
        self.open = False
        FakeRuntime.instances.append(self)

    def __enter__(self):
        self.open = True
        return self

    def __exit__(self, *exc):
        self.open = False

    def run(self, prompt, session_id):
        return mock.Mock(final_response="done", finish_reason="completed", session_id=session_id, events=[1])


class HarnessAgentTests(unittest.TestCase):
    def test_agent_requires_context_manager(self):
        agent = DeepSeekHarnessAgent(provider="glm-openai", model="glm-local", workspace=".", dsh_home=".", patch=".")
        with self.assertRaises(RuntimeError):
            agent.solve("x", "Prove True")

    def test_abort_closes_runtime_and_start_restarts_it(self):
        FakeRuntime.instances = []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(deepseek_harness_agent, "DeepSeekHarness", FakeRuntime):
            with DeepSeekHarnessAgent(provider="p", model="m", workspace=tmp, dsh_home=tmp, patch=tmp) as agent:
                first = FakeRuntime.instances[0]
                agent.abort()
                self.assertFalse(first.open)
                with self.assertRaises(RuntimeError):
                    agent.solve("x", "Prove True")
                agent.start()
                agent.start()  # idempotent
                self.assertEqual(len(FakeRuntime.instances), 2)
                self.assertEqual(agent.solve("x", "Prove True").final_response, "done")
            self.assertFalse(FakeRuntime.instances[1].open)


if __name__ == "__main__":
    unittest.main()
