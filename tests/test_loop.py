"""The agentic loop, driven entirely by MockClient (no network, no keys)."""

import unittest

from agent_loop.client import MockClient, assistant_text, assistant_tool_use
from agent_loop.loop import run_agent
from agent_loop.tools import build_default_registry


class LoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = build_default_registry()

    def test_terminates_on_plain_text(self) -> None:
        client = MockClient([assistant_text("The answer is 4.")])
        result = run_agent(client, self.registry, "What is 2 + 2?")
        self.assertEqual(result.stop_reason, "completed")
        self.assertEqual(result.text, "The answer is 4.")
        self.assertEqual(result.iterations, 1)

    def test_executes_tool_then_completes(self) -> None:
        client = MockClient(
            [
                assistant_tool_use("toolu_1", "calculator", {"expression": "21 * 2"}),
                assistant_text("It is 42."),
            ]
        )
        events: list[tuple[str, dict]] = []
        result = run_agent(
            client,
            self.registry,
            "What is 21 * 2?",
            on_event=lambda kind, data: events.append((kind, data)),
        )

        self.assertEqual(result.stop_reason, "completed")
        self.assertEqual(result.text, "It is 42.")
        self.assertEqual(result.iterations, 2)

        kinds = [kind for kind, _ in events]
        self.assertIn("tool_call", kinds)
        self.assertIn("tool_result", kinds)

    def test_tool_result_message_shaping(self) -> None:
        client = MockClient(
            [
                assistant_tool_use("toolu_1", "calculator", {"expression": "21 * 2"}),
                assistant_text("It is 42."),
            ]
        )
        result = run_agent(client, self.registry, "What is 21 * 2?")

        # messages: [user task, assistant tool_use, user tool_result, assistant text]
        tool_result_message = result.messages[2]
        self.assertEqual(tool_result_message["role"], "user")
        block = tool_result_message["content"][0]
        self.assertEqual(block["type"], "tool_result")
        self.assertEqual(block["tool_use_id"], "toolu_1")
        self.assertEqual(block["content"], "42")
        self.assertNotIn("is_error", block)

    def test_tool_error_sets_is_error_flag(self) -> None:
        client = MockClient(
            [
                assistant_tool_use(
                    "toolu_err", "calculator", {"expression": "__import__('os')"}
                ),
                assistant_text("That expression is not allowed."),
            ]
        )
        result = run_agent(client, self.registry, "run bad expression")
        block = result.messages[2]["content"][0]
        self.assertTrue(block.get("is_error"))

    def test_max_iteration_cutoff(self) -> None:
        # Every scripted turn asks for a tool, so the loop never gets a plain
        # text answer and must stop at the iteration budget.
        responses = [
            assistant_tool_use(f"toolu_{i}", "calculator", {"expression": "1 + 1"})
            for i in range(3)
        ]
        client = MockClient(responses)
        result = run_agent(client, self.registry, "loop forever", max_iterations=3)

        self.assertEqual(result.stop_reason, "max_iterations")
        self.assertIsNone(result.text)
        self.assertEqual(result.iterations, 3)
        self.assertEqual(len(client.calls), 3)


if __name__ == "__main__":
    unittest.main()
