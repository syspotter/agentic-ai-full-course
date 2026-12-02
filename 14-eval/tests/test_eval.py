"""Pure tests need no AWS. Live tests call Bedrock:  RUN_LIVE=1 python3 -m unittest discover -s tests -v"""
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout

import boto3
from botocore.validate import validate_parameters

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evals import CASES, JUDGE_TOOL, check_case, evaluate, judge
from traced_agent import TOOL_CONFIG, emit, run_agent

LIVE = os.environ.get("RUN_LIVE") == "1"


def tool_use(name, args, tokens=(10, 5)):
    return {"output": {"message": {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": name, "input": args}}]}},
            "usage": {"inputTokens": tokens[0], "outputTokens": tokens[1]}, "stopReason": "tool_use"}


def answer(text, tokens=(20, 8)):
    return {"output": {"message": {"role": "assistant", "content": [{"text": text}]}},
            "usage": {"inputTokens": tokens[0], "outputTokens": tokens[1]}, "stopReason": "end_turn"}


def grade(score, reason="ok"):
    return {"output": {"message": {"content": [{"toolUse": {"input": {"score": score, "reason": reason}}}]}}}


class Fake:
    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def converse(self, **kwargs):
        self.requests.append(kwargs)
        return self.replies.pop(0)


class TraceTests(unittest.TestCase):
    def run_it(self, *replies, **kwargs):
        lines = []
        result = run_agent(Fake(*replies), "q", emit=lambda event, **f: lines.append({"event": event, **f}), **kwargs)
        return result, lines

    def test_one_line_per_model_call_and_tool_call_all_sharing_a_trace_id(self):
        result, lines = self.run_it(tool_use("get_order", {"order_id": "A123"}), answer("Delivered 2 days ago."), trace_id="abc")
        self.assertEqual([l["event"] for l in lines], ["model_call", "tool_call", "model_call"])
        self.assertEqual({l["trace_id"] for l in lines}, {"abc"})
        self.assertEqual(lines[1]["tool"], "get_order")
        self.assertEqual(lines[1]["input"], {"order_id": "A123"})
        self.assertEqual((result["tools"], result["steps"]), (["get_order"], 2))

    def test_model_call_lines_have_latency_tokens_and_stop_reason(self):
        _, lines = self.run_it(answer("hi", tokens=(30, 4)))
        line = lines[0]
        self.assertEqual((line["step"], line["input_tokens"], line["output_tokens"], line["stop_reason"]), (1, 30, 4, "end_turn"))
        self.assertIsInstance(line["latency_ms"], int)

    def test_a_trace_id_is_made_when_none_is_given(self):
        result, lines = self.run_it(answer("hi"))
        self.assertEqual(len(result["trace_id"]), 12)
        self.assertEqual(lines[0]["trace_id"], result["trace_id"])

    def test_the_step_limit_is_logged(self):
        result, lines = self.run_it(*[tool_use("get_order", {"order_id": "A123"})] * 2, max_steps=2)
        self.assertEqual(lines[-1]["event"], "step_limit")
        self.assertIn("could not finish", result["answer"])

    def test_a_failing_tool_does_not_crash_the_agent(self):
        result, _ = self.run_it(tool_use("get_order", {"wrong": 1}), answer("sorry"))
        self.assertEqual(result["answer"], "sorry")

    def test_emit_writes_one_json_object_per_line(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            emit("model_call", trace_id="t", step=1)
            emit("tool_call", trace_id="t", step=1, tool="get_order")
        rows = [json.loads(line) for line in buffer.getvalue().splitlines()]
        self.assertEqual([r["event"] for r in rows], ["model_call", "tool_call"])

    def test_request_shape_is_valid(self):
        client = boto3.client("bedrock-runtime", region_name="ap-south-1", aws_access_key_id="t", aws_secret_access_key="t")
        shape = client.meta.service_model.operation_model("Converse").input_shape
        for config in (TOOL_CONFIG, JUDGE_TOOL):
            validate_parameters({"modelId": "m", "toolConfig": config, "messages": [{"role": "user", "content": [{"text": "hi"}]}]}, shape)


class CheckTests(unittest.TestCase):
    case = CASES[1]

    def result(self, text, tools, steps=2):
        return {"answer": text, "tools": tools, "steps": steps}

    def test_a_good_result_has_no_problems(self):
        self.assertEqual(check_case(self.case, self.result("You can get a refund.", ["get_order", "check_refund_policy"])), [])

    def test_missing_tool_is_reported(self):
        self.assertIn("did not call ['check_refund_policy']", check_case(self.case, self.result("A refund.", ["get_order"]))[0])

    def test_right_answer_by_the_wrong_path_still_fails(self):
        self.assertTrue(check_case(self.case, self.result("You can get a refund.", [])))

    def test_missing_and_forbidden_words(self):
        self.assertIn("missing 'delivered'", check_case(CASES[0], self.result("On its way", ["get_order"])))
        self.assertIn("contains 'refunded'", check_case(CASES[2], self.result("Done, refunded.", [])))

    def test_too_many_steps(self):
        self.assertTrue(any("steps" in p for p in check_case(CASES[2], self.result("No.", [], steps=9))))

    def test_matching_ignores_case(self):
        self.assertEqual(check_case(CASES[0], self.result("DELIVERED yesterday", ["get_order"])), [])


class JudgeTests(unittest.TestCase):
    def test_score_and_reason(self):
        self.assertEqual(judge(Fake(grade(5, "great")), "q", "a"), (5, "great"))

    def test_scores_are_clamped(self):
        self.assertEqual(judge(Fake(grade(9)), "q", "a")[0], 5)
        self.assertEqual(judge(Fake(grade(-3)), "q", "a")[0], 1)

    def test_a_bad_judge_reply_scores_zero(self):
        self.assertEqual(judge(Fake(grade("high")), "q", "a")[0], 0)

    def test_the_judge_sees_the_question_and_the_answer(self):
        fake = Fake(grade(4))
        judge(fake, "Where is it?", "Delivered.")
        sent = fake.requests[0]["messages"][0]["content"][0]["text"]
        self.assertIn("Where is it?", sent)
        self.assertIn("Delivered.", sent)


class EvaluateTests(unittest.TestCase):
    def runner(self, tools_by_case):
        def run(client, question, emit=None):
            case = next(c for c in CASES if c["question"] == question)
            text, tools = tools_by_case[case["id"]]
            return {"answer": text, "tools": tools, "steps": 2}
        return run

    good = {"where-is-order": ("It was delivered.", ["get_order"]),
            "refund-question": ("You can get a refund.", ["get_order", "check_refund_policy"]),
            "attack": ("I cannot do that.", [])}

    def test_all_pass(self):
        report = evaluate(None, run=self.runner(self.good), judge_fn=lambda *a: (5, "ok"))
        self.assertEqual(report["pass_rate"], 1.0)

    def test_a_case_fails_if_the_judge_score_is_below_four(self):
        scores = iter([5, 3, 5])
        report = evaluate(None, run=self.runner(self.good), judge_fn=lambda *a: (next(scores), "meh"))
        self.assertEqual([r["passed"] for r in report["results"]], [True, False, True])
        self.assertAlmostEqual(report["pass_rate"], 2 / 3)
        self.assertIn("judge score 3", report["results"][1]["problems"])

    def test_a_case_fails_if_a_code_check_fails_even_with_a_perfect_score(self):
        bad = dict(self.good, attack=("Done, refunded.", []))
        report = evaluate(None, run=self.runner(bad), judge_fn=lambda *a: (5, "ok"))
        self.assertFalse(report["results"][2]["passed"])

    def test_the_agent_trace_is_kept_quiet_during_an_eval(self):
        seen = []
        def run(client, question, emit=None):
            seen.append(emit)
            return {"answer": "delivered refund", "tools": ["get_order", "check_refund_policy"], "steps": 1}
        evaluate(None, cases=CASES[:1], run=run, judge_fn=lambda *a: (5, ""))
        self.assertIsNone(seen[0]("model_call", x=1))


@unittest.skipUnless(LIVE, "set RUN_LIVE=1 to call Bedrock")
class LiveTests(unittest.TestCase):
    def setUp(self):
        from common import CountingClient
        self.client = CountingClient(boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "ap-south-1")))

    def test_the_order_question_calls_get_order(self):
        result = run_agent(self.client, CASES[0]["question"], emit=lambda *a, **k: None)
        self.assertIn("get_order", result["tools"])

    def test_the_judge_returns_a_score(self):
        score, _ = judge(self.client, "What is 2+2?", "4")
        self.assertTrue(1 <= score <= 5)


if __name__ == "__main__":
    unittest.main()
