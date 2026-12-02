import io, os, sys, unittest
from contextlib import redirect_stdout
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agent_loop import TOOLS, fake_model, run_agent, workflow


def run(goal, model=fake_model, tools=TOOLS, **kw):
    with redirect_stdout(io.StringIO()):
        answer, msgs = run_agent(goal, model, tools, **kw)
    return answer, [m["name"] for m in msgs if m["role"] == "tool"]


class AgentTests(unittest.TestCase):
    def test_recent_order_is_refunded(self):
        answer, calls = run("refund order A123")
        self.assertEqual(calls, ["get_order", "check_policy", "issue_refund"])
        self.assertEqual(answer, "Done, your order has been refunded.")

    def test_old_order_takes_a_different_path(self):
        answer, calls = run("refund order B456")
        self.assertEqual(calls, ["get_order", "check_policy"])
        self.assertIn("outside the 30-day", answer)

    def test_unknown_order_stops_after_lookup(self):
        answer, calls = run("refund order Z999")
        self.assertEqual(calls, ["get_order"])
        self.assertIn("could not find", answer)

    def test_step_limit(self):
        loop = lambda m: {"type": "tool_call", "name": "get_order", "args": {"order_id": "A123"}}
        answer, calls = run("refund order A123", model=loop, max_steps=3)
        self.assertEqual(answer, "Stopped: step limit reached.")
        self.assertEqual(len(calls), 3)

    def test_unknown_tool_becomes_observation(self):
        script = iter([{"type": "tool_call", "name": "delete_db", "args": {}},
                       {"type": "final", "text": "ok"}])
        with redirect_stdout(io.StringIO()):
            answer, msgs = run_agent("x", lambda m: next(script), TOOLS)
        self.assertEqual(answer, "ok")
        self.assertIn("unknown tool", msgs[-1]["content"]["error"])


class WorkflowTests(unittest.TestCase):
    def test_workflow_same_outcomes(self):
        self.assertEqual(workflow("please refund", "A123"), "Done, your order has been refunded.")
        self.assertIn("outside", workflow("please refund", "B456"))
        self.assertEqual(workflow("where is my parcel", "A123"), "Passed to a human.")
        self.assertEqual(workflow("refund", "Z999"), "Order not found.")


class MathTests(unittest.TestCase):
    def test_compounding_errors(self):
        self.assertAlmostEqual(0.9 ** 10, 0.349, places=3)
        self.assertAlmostEqual(0.95 ** 10, 0.599, places=3)
        self.assertAlmostEqual(0.99 ** 20, 0.818, places=3)
        self.assertAlmostEqual(0.9 ** 3, 0.729, places=3)

    def test_token_growth(self):
        self.assertEqual(sum(1000 * k for k in range(1, 11)), 55000)


if __name__ == "__main__":
    unittest.main()
