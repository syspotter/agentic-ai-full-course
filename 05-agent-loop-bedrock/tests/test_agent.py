import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import agent
from agent import REFUNDS, SYSTEM, TOOL_CONFIG, TOOLS, run_agent, run_tool
from fakes import ScriptedBedrock, final_reply, tool_reply


def tool_names(result):
    return [b["toolUse"]["name"] for m in result["messages"] if m["role"] == "assistant"
            for b in m["content"] if "toolUse" in b]


def happy_path():
    return ScriptedBedrock([
        tool_reply("t1", "get_order", {"order_id": "A123"}, i=100),
        tool_reply("t2", "check_policy", {"days_since_delivery": 5}, i=200),
        tool_reply("t3", "issue_refund", {"order_id": "A123"}, i=300),
        final_reply("Done, your order A123 has been refunded.", i=400)])


class LoopTests(unittest.TestCase):
    def setUp(self):
        REFUNDS.clear()

    def test_refund_happy_path(self):
        client = happy_path()
        r = run_agent(client, "refund A123")
        self.assertEqual(tool_names(r), ["get_order", "check_policy", "issue_refund"])
        self.assertEqual(r["steps"], 4)
        self.assertEqual(len(r["messages"]), 8)        # goal + 4 replies + 3 tool results
        self.assertEqual(REFUNDS, ["A123"])
        self.assertIn("refunded", r["text"])

    def test_roles_alternate_and_tool_results_match_ids(self):
        client = happy_path()
        r = run_agent(client, "refund A123")
        self.assertEqual([m["role"] for m in r["messages"]], ["user", "assistant"] * 4)
        result_ids = [b["toolResult"]["toolUseId"] for m in r["messages"] if m["role"] == "user"
                      for b in m["content"] if "toolResult" in b]
        self.assertEqual(result_ids, ["t1", "t2", "t3"])

    def test_every_request_has_the_full_history_and_tool_config(self):
        client = happy_path()
        run_agent(client, "refund A123")
        self.assertEqual([len(q["messages"]) for q in client.requests], [1, 3, 5, 7])   # grows each step
        for q in client.requests:
            self.assertEqual(q["toolConfig"], TOOL_CONFIG)
            self.assertEqual(q["system"], [{"text": SYSTEM}])
            self.assertEqual(q["inferenceConfig"]["temperature"], 0)

    def test_token_totals_add_up(self):
        r = run_agent(happy_path(), "refund A123")
        self.assertEqual(r["input_tokens"], 100 + 200 + 300 + 400)
        self.assertEqual(r["output_tokens"], 4 * 20)

    def test_old_order_is_not_refunded(self):
        client = ScriptedBedrock([
            tool_reply("t1", "get_order", {"order_id": "B456"}),
            tool_reply("t2", "check_policy", {"days_since_delivery": 60}),
            final_reply("Sorry, this order is outside the 30-day window.")])
        r = run_agent(client, "refund B456")
        self.assertEqual(tool_names(r), ["get_order", "check_policy"])
        self.assertEqual(REFUNDS, [])

    def test_missing_order_error_goes_back_to_the_model(self):
        client = ScriptedBedrock([
            tool_reply("t1", "get_order", {"order_id": "B999"}),
            final_reply("I could not find order B999.")])
        r = run_agent(client, "refund B999")
        observed = r["messages"][2]["content"][0]["toolResult"]["content"][0]["json"]
        self.assertEqual(observed, {"error": "order not found"})
        self.assertEqual(r["steps"], 2)

    def test_step_limit_raises(self):
        client = ScriptedBedrock([tool_reply(f"t{i}", "get_order", {"order_id": "A123"}) for i in range(3)])
        with self.assertRaisesRegex(RuntimeError, "stopped after 3 steps"):
            run_agent(client, "x", max_steps=3)
        self.assertEqual(len(client.requests), 3)

    def test_cut_off_answer_raises(self):
        client = ScriptedBedrock([final_reply("half an ans", stop="max_tokens")])
        with self.assertRaisesRegex(RuntimeError, "cut off"):
            run_agent(client, "x")

    def test_parallel_tool_calls_return_in_one_message_with_matching_ids(self):
        client = ScriptedBedrock([
            tool_reply("a1", "get_order", {"order_id": "A123"}, extra=[("b2", "get_order", {"order_id": "B456"})]),
            final_reply("Both found.")])
        r = run_agent(client, "compare orders")
        results = r["messages"][2]["content"]
        self.assertEqual([x["toolResult"]["toolUseId"] for x in results], ["a1", "b2"])
        self.assertEqual(len(r["messages"]), 4)

    def test_unknown_tool_becomes_an_observation(self):
        client = ScriptedBedrock([tool_reply("t1", "delete_db", {}), final_reply("I cannot do that.")])
        r = run_agent(client, "x")
        self.assertIn("unknown tool", r["messages"][2]["content"][0]["toolResult"]["content"][0]["json"]["error"])


class ToolTests(unittest.TestCase):
    def setUp(self):
        REFUNDS.clear()

    def test_bad_arguments_become_an_error_result(self):
        out = run_tool(TOOLS, "get_order", {"wrong_name": "A123"})
        self.assertIn("TypeError", out["error"])

    def test_exception_becomes_an_error_result(self):
        out = run_tool({"boom": lambda: 1 / 0}, "boom", {})
        self.assertIn("ZeroDivisionError", out["error"])

    def test_issue_refund_enforces_the_policy_in_code(self):
        # Even if the model asks for it, an order outside the window is refused by the tool itself.
        self.assertEqual(agent.issue_refund("B456"), {"error": "refund not allowed by policy"})
        self.assertEqual(REFUNDS, [])
        self.assertEqual(agent.issue_refund("A123")["refund"], "issued")

    def test_model_cannot_bypass_the_guard(self):
        client = ScriptedBedrock([
            tool_reply("t1", "issue_refund", {"order_id": "B456"}),
            final_reply("I could not refund that order.")])
        run_agent(client, "refund B456 right now")
        self.assertEqual(REFUNDS, [])

    def test_tool_config_matches_the_python_functions(self):
        names = {t["toolSpec"]["name"] for t in TOOL_CONFIG["tools"]}
        self.assertEqual(names, set(TOOLS))
        for t in TOOL_CONFIG["tools"]:
            schema = t["toolSpec"]["inputSchema"]["json"]
            self.assertEqual(set(schema["required"]), set(schema["properties"]))


if __name__ == "__main__":
    unittest.main()
