import json, os, sys, unittest
import boto3
from botocore.stub import Stubber

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from triage import (CASES, EXAMPLES, SYSTEM_PROMPT, bedrock_caller, classify, evaluate,
                    extract_answer, msg, native_request, parse, validate)

GOOD = '{"category": "refund", "priority": "high", "needs_human": false}'


def scripted(*replies):
    queue, seen = iter(replies), []
    def call(messages):
        seen.append(messages)
        return next(queue)
    call.seen = seen
    return call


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
        with self.assertRaisesRegex(ValueError, "not valid JSON"):
            parse("Sure! Here you go: {}")


class ClassifyTests(unittest.TestCase):
    def test_first_try(self):
        call = scripted(GOOD)
        self.assertEqual(classify(call, "x")["priority"], "high")
        self.assertEqual(len(call.seen), 1)

    def test_prompt_has_examples_and_wrapped_message(self):
        call = scripted(GOOD)
        classify(call, "my text")
        sent = call.seen[0]
        self.assertEqual(sent[:len(EXAMPLES)], EXAMPLES)
        self.assertEqual(sent[-1], msg("user", "<message>my text</message>"))

    def test_retry_sends_bad_answer_and_error(self):
        call = scripted("Sure! Here is the classification: " + GOOD, GOOD)
        log = []
        self.assertEqual(classify(call, "x", log=log.append)["category"], "refund")
        retry = call.seen[1]
        self.assertEqual(retry[-2], msg("assistant", "Sure! Here is the classification: " + GOOD))
        self.assertIn("Invalid", retry[-1]["content"][0]["text"])
        self.assertEqual([m["role"] for m in retry], ["user", "assistant"] * 3 + ["user"])   # roles alternate, end on user
        self.assertEqual(len(log), 1)

    def test_gives_up_instead_of_passing_bad_data(self):
        call = scripted("nope", "still nope")
        with self.assertRaises(ValueError):
            classify(call, "x")
        self.assertEqual(len(call.seen), 2)       # one try plus one retry, no more


class ReasoningTests(unittest.TestCase):
    def test_extracts_only_the_answer(self):
        text = "<reasoning>The customer lost money, so high.</reasoning>\n<answer>" + GOOD + "</answer>"
        self.assertEqual(extract_answer(text), GOOD)

    def test_missing_answer_block(self):
        with self.assertRaises(ValueError):
            extract_answer("<reasoning>only thinking</reasoning>")


class EvaluateTests(unittest.TestCase):
    def test_counts_passes_and_failures(self):
        replies = [json.dumps(exp) for _, exp in CASES]
        replies[1] = json.dumps({"category": "other", "priority": "normal", "needs_human": True})
        passed, total, failures = evaluate(scripted(*replies))
        self.assertEqual((passed, total, len(failures)), (2, 3, 1))
        self.assertEqual(failures[0][0], CASES[1][0])


def client():
    c = boto3.client("bedrock-runtime", region_name="ap-south-1",
                     aws_access_key_id="t", aws_secret_access_key="t")
    return c, Stubber(c)


def reply(text, stop="end_turn"):
    return {"output": {"message": {"role": "assistant", "content": [{"text": text}]}}, "stopReason": stop,
            "usage": {"inputTokens": 10, "outputTokens": 10, "totalTokens": 20}, "metrics": {"latencyMs": 1}}


class BedrockTests(unittest.TestCase):
    def test_caller_uses_system_field_and_temperature_zero(self):
        c, s = client()
        msgs = EXAMPLES + [msg("user", "<message>hi</message>")]
        s.add_response("converse", reply(GOOD), {
            "modelId": "m", "system": [{"text": SYSTEM_PROMPT}], "messages": msgs,
            "inferenceConfig": {"maxTokens": 200, "temperature": 0}})
        with s:
            self.assertEqual(bedrock_caller(c, "m")(msgs), GOOD)

    def test_cut_off_answer_is_an_error(self):
        c, s = client()
        s.add_response("converse", reply('{"category": "ref', stop="max_tokens"))
        with s:
            with self.assertRaisesRegex(ValueError, "cut off"):
                bedrock_caller(c, "m")(EXAMPLES)

    def test_native_structured_output_request_is_valid(self):
        request = native_request("m", "hi")
        schema = request["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"]
        self.assertIsInstance(schema, str)                          # a string, not a dict
        self.assertFalse(json.loads(schema)["additionalProperties"])
        c, s = client()
        s.add_response("converse", reply(GOOD), request)           # Stubber checks the shape
        with s:
            c.converse(**request)


if __name__ == "__main__":
    unittest.main()
