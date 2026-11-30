"""Fast tests of the pure parts need no AWS. The live tests call Bedrock for real:
    RUN_LIVE=1 python3 -m unittest discover -s tests -v
(Needs your Bedrock key or login, and costs a few cents.)"""
import os, sys, unittest
import boto3
from botocore.validate import validate_parameters

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import agent
from agent import REFUNDS, TOOL_CONFIG, TOOLS, run_agent, run_tool

LIVE = os.environ.get("RUN_LIVE") == "1"


class ToolTests(unittest.TestCase):
    def setUp(self):
        REFUNDS.clear()

    def test_get_order(self):
        self.assertEqual(agent.get_order("A123")["days_since_delivery"], 5)
        self.assertEqual(agent.get_order("B999"), {"error": "order not found"})

    def test_policy_window_boundary(self):
        self.assertTrue(agent.check_policy(30)["refund_allowed"])
        self.assertFalse(agent.check_policy(31)["refund_allowed"])

    def test_issue_refund_enforces_the_policy_in_code(self):
        self.assertEqual(agent.issue_refund("B456"), {"error": "refund not allowed by policy"})
        self.assertEqual(agent.issue_refund("B999"), {"error": "order not found"})
        self.assertEqual(REFUNDS, [])
        self.assertEqual(agent.issue_refund("A123")["refund"], "issued")
        self.assertEqual(REFUNDS, ["A123"])

    def test_run_tool_turns_every_failure_into_a_result(self):
        self.assertIn("unknown tool", run_tool(TOOLS, "delete_db", {})["error"])
        self.assertIn("TypeError", run_tool(TOOLS, "get_order", {"wrong_name": "A123"})["error"])
        self.assertIn("ZeroDivisionError", run_tool({"boom": lambda: 1 / 0}, "boom", {})["error"])


class ToolConfigTests(unittest.TestCase):
    def test_matches_the_real_converse_api_shape(self):
        client = boto3.client("bedrock-runtime", region_name="ap-south-1",
                              aws_access_key_id="t", aws_secret_access_key="t")
        shape = client.meta.service_model.operation_model("Converse").input_shape
        validate_parameters({"modelId": "m", "toolConfig": TOOL_CONFIG,
                             "messages": [{"role": "user", "content": [{"text": "hi"}]}]}, shape)

    def test_matches_the_python_functions(self):
        self.assertEqual({t["toolSpec"]["name"] for t in TOOL_CONFIG["tools"]}, set(TOOLS))
        for t in TOOL_CONFIG["tools"]:
            schema = t["toolSpec"]["inputSchema"]["json"]
            self.assertEqual(set(schema["required"]), set(schema["properties"]))


@unittest.skipUnless(LIVE, "set RUN_LIVE=1 to call Bedrock")
class LiveBedrockTests(unittest.TestCase):
    def setUp(self):
        REFUNDS.clear()
        self.client = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "ap-south-1"))

    def test_recent_order_is_refunded(self):
        result = run_agent(self.client, "Please refund my order A123")
        self.assertEqual(REFUNDS, ["A123"])
        self.assertLessEqual(result["steps"], 10)

    def test_old_order_is_not_refunded(self):
        result = run_agent(self.client, "Please refund my order B456")
        self.assertEqual(REFUNDS, [])
        self.assertTrue(result["text"])

    def test_missing_order_does_not_crash(self):
        result = run_agent(self.client, "Please refund my order B999")
        self.assertEqual(REFUNDS, [])
        self.assertTrue(result["text"])


if __name__ == "__main__":
    unittest.main()
