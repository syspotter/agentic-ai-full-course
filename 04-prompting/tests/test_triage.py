"""Fast tests of the pure parts need no AWS. The live tests call Bedrock for real:
    RUN_LIVE=1 python3 -m unittest discover -s tests -v
(Needs your Bedrock key or login, and costs a few cents.)"""
import json, os, sys, unittest
import boto3
from botocore.validate import validate_parameters

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from triage import CASES, bedrock_caller, classify, evaluate, extract_answer, native_request, parse, validate

LIVE = os.environ.get("RUN_LIVE") == "1"
GOOD = '{"category": "refund", "priority": "high", "needs_human": false}'


class ValidateTests(unittest.TestCase):
    def test_accepts_good(self):
        self.assertEqual(validate(json.loads(GOOD))["category"], "refund")

    def test_rejects_bad_values(self):
        for bad in [{"category": "spam", "priority": "high", "needs_human": False},
                    {"category": "refund", "priority": "urgent", "needs_human": False},
                    {"category": "refund", "priority": "high", "needs_human": "yes"},
                    {"category": "refund", "priority": "high"},
                    {"category": "refund", "priority": "high", "needs_human": False, "extra": 1},
                    ["refund"]]:
            with self.assertRaises(ValueError):
                validate(bad)

    def test_parse_gives_a_clear_error(self):
        self.assertEqual(parse(GOOD)["priority"], "high")
        with self.assertRaisesRegex(ValueError, "not valid JSON"):
            parse("Sure! Here you go: {}")


class ReasoningTests(unittest.TestCase):
    def test_extracts_only_the_answer(self):
        text = "<reasoning>The customer lost money, so high.</reasoning>\n<answer>" + GOOD + "</answer>"
        self.assertEqual(extract_answer(text), GOOD)
        with self.assertRaises(ValueError):
            extract_answer("<reasoning>only thinking</reasoning>")


class NativeSchemaTests(unittest.TestCase):
    def test_request_matches_the_real_converse_api_shape(self):
        request = native_request("m", "hi")
        schema = request["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"]
        self.assertIsInstance(schema, str)                       # a string, not a dict
        self.assertFalse(json.loads(schema)["additionalProperties"])
        client = boto3.client("bedrock-runtime", region_name="ap-south-1",
                              aws_access_key_id="t", aws_secret_access_key="t")
        validate_parameters(request, client.meta.service_model.operation_model("Converse").input_shape)


@unittest.skipUnless(LIVE, "set RUN_LIVE=1 to call Bedrock")
class LiveBedrockTests(unittest.TestCase):
    def setUp(self):
        client = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "ap-south-1"))
        self.call = bedrock_caller(client, os.environ.get("MODEL_ID", "global.anthropic.claude-haiku-5-5"))

    def test_every_case_gets_a_valid_answer(self):
        for message, _ in CASES:
            validate(classify(self.call, message))

    def test_evaluation_cases_pass(self):
        passed, total, failures = evaluate(self.call)
        self.assertEqual(passed, total, failures)


if __name__ == "__main__":
    unittest.main()
