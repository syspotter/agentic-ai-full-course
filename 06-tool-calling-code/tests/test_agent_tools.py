"""Fast tests of the pure parts need no AWS. The live tests call Bedrock for real:
    RUN_LIVE=1 python3 -m unittest discover -s tests -v
(Needs your Bedrock key or login, and costs a few cents.)"""
import os, re, sys, time, unittest
import boto3
from botocore.validate import validate_parameters

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import agent_tools as at
from agent_tools import (TOOL_CONFIG, TOOLS, TRIAGE_TOOL, run_agent, run_tool, run_tools, to_tool_result,
                         triage_with_tool, trim_result, validate_triage)

LIVE = os.environ.get("RUN_LIVE") == "1"
MODEL = os.environ.get("MODEL_ID", at.MODEL_ID)


def use(tool_id, name, arguments):
    return {"toolUse": {"toolUseId": tool_id, "name": name, "input": arguments}}


class ToolTests(unittest.TestCase):
    def setUp(self):
        at.REFUNDS.clear()

    def test_get_order_returns_only_what_the_agent_needs(self):
        self.assertEqual(set(at.get_order("A123")), {"item", "status", "days_since_delivery"})

    def test_errors_carry_a_hint_the_model_can_act_on(self):
        self.assertIn("Order IDs look like A123", at.get_order("999")["error"])
        self.assertIn("not found", at.get_order("B999")["error"])
        self.assertIn("whole number", at.check_policy("five")["error"])

    def test_policy_boundary(self):
        self.assertTrue(at.check_policy(30)["refund_allowed"])
        self.assertFalse(at.check_policy(31)["refund_allowed"])

    def test_refund_is_checked_in_code_and_is_idempotent(self):
        self.assertIn("not allowed", at.issue_refund("B456")["error"])
        self.assertEqual(at.issue_refund("A123")["refund"], "issued")
        self.assertEqual(at.issue_refund("A123")["refund"], "already issued")    # a retry does not pay twice
        self.assertEqual(at.REFUNDS, {"A123": "issued"})


class RunToolTests(unittest.TestCase):
    def test_success(self):
        self.assertEqual(run_tool(TOOLS, "check_policy", {"days_since_delivery": 5})[1], False)

    def test_every_failure_becomes_an_error_result(self):
        for name, args, word in [("delete_db", {}, "unknown tool"), ("get_order", {"wrong": 1}, "TypeError"),
                                 ("get_order", {"order_id": "999"}, "Order IDs look like")]:
            output, is_error = run_tool(TOOLS, name, args)
            self.assertTrue(is_error)
            self.assertIn(word, output)

    def test_error_result_has_status_error_and_success_has_none(self):
        self.assertEqual(to_tool_result("t1", "boom", True)["toolResult"]["status"], "error")
        self.assertNotIn("status", to_tool_result("t1", {"a": 1}, False)["toolResult"])

    def test_trim_result(self):
        self.assertEqual(trim_result({"a": 1}), {"a": 1})
        big = trim_result({"rows": ["x" * 100] * 100}, limit=500)
        self.assertTrue(big["truncated"])
        self.assertLessEqual(len(big["preview"]), 500)


class RunToolsTests(unittest.TestCase):
    def test_three_calls_one_reply_ids_match_and_order_is_kept(self):
        content = [{"text": "Checking."}, use("a", "get_order", {"order_id": "A123"}),
                   use("b", "get_order", {"order_id": "B456"}), use("c", "get_order", {"order_id": "999"})]
        blocks = run_tools(TOOLS, content)
        self.assertEqual([b["toolResult"]["toolUseId"] for b in blocks], ["a", "b", "c"])
        self.assertNotIn("status", blocks[0]["toolResult"])
        self.assertEqual(blocks[2]["toolResult"]["status"], "error")
        self.assertIn("Order IDs look like", blocks[2]["toolResult"]["content"][0]["text"])

    def test_calls_run_at_the_same_time(self):
        def slow(order_id):
            time.sleep(0.3)
            return {"ok": order_id}
        content = [use(str(i), "slow", {"order_id": "A123"}) for i in range(4)]
        start = time.perf_counter()
        blocks = run_tools({"slow": slow}, content)
        self.assertLess(time.perf_counter() - start, 0.9)          # 4 x 0.3 s one after another would be 1.2 s
        self.assertEqual(len(blocks), 4)

    def test_human_can_refuse_a_risky_action(self):
        at.REFUNDS.clear()
        content = [use("r", "issue_refund", {"order_id": "A123"}), use("g", "get_order", {"order_id": "A123"})]
        blocks = run_tools(TOOLS, content, approve=lambda name, arguments: name != "issue_refund")
        self.assertEqual(blocks[0]["toolResult"]["status"], "error")
        self.assertIn("human did not approve", blocks[0]["toolResult"]["content"][0]["text"])
        self.assertNotIn("status", blocks[1]["toolResult"])
        self.assertEqual(at.REFUNDS, {})


class ConfigTests(unittest.TestCase):
    def setUp(self):
        client = boto3.client("bedrock-runtime", region_name="ap-south-1",
                              aws_access_key_id="t", aws_secret_access_key="t")
        self.shape = client.meta.service_model.operation_model("Converse").input_shape

    def check(self, tool_config):
        validate_parameters({"modelId": "m", "toolConfig": tool_config,
                             "messages": [{"role": "user", "content": [{"text": "hi"}]}]}, self.shape)

    def test_matches_the_real_converse_api_shape_with_every_tool_choice(self):
        for choice in ({"auto": {}}, {"any": {}}, {"tool": {"name": "get_order"}}):
            self.check({**TOOL_CONFIG, "toolChoice": choice})
        self.check({"tools": [TRIAGE_TOOL], "toolChoice": {"tool": {"name": "record_triage"}}})

    def test_names_and_schemas_are_well_formed(self):
        self.assertEqual({t["toolSpec"]["name"] for t in TOOL_CONFIG["tools"]}, set(TOOLS))
        for t in TOOL_CONFIG["tools"] + [TRIAGE_TOOL]:
            spec = t["toolSpec"]
            self.assertRegex(spec["name"], r"^[a-zA-Z0-9_-]{1,64}$")             # Bedrock's name rule
            schema = spec["inputSchema"]["json"]
            self.assertEqual(set(schema), {"type", "properties", "required"})    # portable top level
            self.assertEqual(set(schema["required"]), set(schema["properties"]))
            for field in schema["properties"].values():
                self.assertIn("type", field)

    def test_every_description_says_whether_it_changes_anything(self):
        for t in TOOL_CONFIG["tools"]:
            self.assertRegex(t["toolSpec"]["description"], r"(?i)does not change anything|changes money")

    def test_triage_validation(self):
        good = {"category": "refund", "priority": "high", "needs_human": False}
        self.assertEqual(validate_triage(good), good)
        for bad in [{**good, "category": "spam"}, {**good, "needs_human": "no"}, {"category": "refund"}]:
            with self.assertRaises(ValueError):
                validate_triage(bad)


@unittest.skipUnless(LIVE, "set RUN_LIVE=1 to call Bedrock")
class LiveBedrockTests(unittest.TestCase):
    def setUp(self):
        at.REFUNDS.clear()
        self.client = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "ap-south-1"))

    def test_parallel_question_gets_an_answer(self):
        result = run_agent(self.client, "Where are my orders A123 and B456, and what about 999?")
        self.assertTrue(result["text"])
        self.assertEqual(at.REFUNDS, {})

    def test_refund_is_issued_once(self):
        run_agent(self.client, "Please refund my order A123. Do it twice if needed.", approve=lambda n, a: True)
        self.assertEqual(at.REFUNDS, {"A123": "issued"})

    def test_tool_choice_any_forces_a_tool_call(self):
        config = {**TOOL_CONFIG, "toolChoice": {"any": {}}}
        response = self.client.converse(
            modelId=MODEL, messages=[{"role": "user", "content": [{"text": "Hello there"}]}], toolConfig=config)
        self.assertEqual(response["stopReason"], "tool_use")

    def test_forced_tool_gives_ready_made_structured_output(self):
        got = triage_with_tool(self.client, "charged twice, nobody replies, I want my money back now")
        self.assertEqual((got["category"], got["priority"]), ("refund", "high"))


if __name__ == "__main__":
    unittest.main()
