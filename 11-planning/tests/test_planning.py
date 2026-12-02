"""Pure tests need no AWS. Live tests call Bedrock:  RUN_LIVE=1 python3 -m unittest discover -s tests -v"""
import os
import sys
import unittest

import boto3
from botocore.validate import validate_parameters

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from planning import GOAL, PLAN_TOOL, clean_steps, execute_step, is_blocked, make_plan, run_plan
from reflection import REVIEW_TOOL, checks, reflect, review
from thinking import think

LIVE = os.environ.get("RUN_LIVE") == "1"


def text_reply(text, tokens=5):
    return {"output": {"message": {"content": [{"text": text}]}}, "usage": {"outputTokens": tokens}}


def tool_reply(data):
    return {"output": {"message": {"content": [{"toolUse": {"input": data}}]}}, "usage": {"outputTokens": 5}}


class Fake:
    """Replays scripted replies in order and records every request."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def converse(self, **kwargs):
        self.requests.append(kwargs)
        return self.replies.pop(0)


class PlanHelperTests(unittest.TestCase):
    def test_clean_steps_drops_blanks_and_keeps_six(self):
        self.assertEqual(clean_steps([" a ", "", "  ", "b"]), ["a", "b"])
        self.assertEqual(len(clean_steps([str(n) for n in range(10)])), 6)

    def test_is_blocked(self):
        self.assertTrue(is_blocked("BLOCKED: no access"))
        self.assertTrue(is_blocked("  blocked - no wiki"))
        self.assertFalse(is_blocked("Here is the list. Not blocked at all."))

    def test_tool_configs_are_valid_converse_requests(self):
        client = boto3.client("bedrock-runtime", region_name="ap-south-1", aws_access_key_id="t", aws_secret_access_key="t")
        shape = client.meta.service_model.operation_model("Converse").input_shape
        for config in (PLAN_TOOL, REVIEW_TOOL):
            validate_parameters({"modelId": "m", "toolConfig": config,
                                 "messages": [{"role": "user", "content": [{"text": "hi"}]}]}, shape)


class RunPlanTests(unittest.TestCase):
    def test_all_steps_work_without_replanning(self):
        fake = Fake(tool_reply({"steps": ["one", "two"]}), text_reply("r1"), text_reply("r2"))
        outcome = run_plan(fake, "goal")
        self.assertEqual(outcome["done"], [("one", "r1"), ("two", "r2")])
        self.assertEqual((outcome["replans"], outcome["stopped"]), (0, None))
        self.assertEqual(len(fake.requests), 3)

    def test_a_blocked_step_triggers_one_replan_with_context(self):
        fake = Fake(tool_reply({"steps": ["list cases", "read wiki", "write"]}), text_reply("cases"),
                    text_reply("BLOCKED: no wiki access"),
                    tool_reply({"steps": ["summarize refund policy", "write"]}), text_reply("policy"), text_reply("guide"))
        outcome = run_plan(fake, "goal")
        self.assertEqual([s for s, _ in outcome["done"]], ["list cases", "summarize refund policy", "write"])
        self.assertEqual(outcome["replans"], 1)
        replan_request = fake.requests[3]["messages"][0]["content"][0]["text"]
        self.assertIn("list cases: cases", replan_request)             # what is already done
        self.assertIn("BLOCKED: no wiki access", replan_request)       # the problem

    def test_replans_are_capped(self):
        fake = Fake(tool_reply({"steps": ["a"]}), text_reply("BLOCKED: x"),
                    tool_reply({"steps": ["b"]}), text_reply("BLOCKED: y"))
        outcome = run_plan(fake, "goal", max_replans=1)
        self.assertEqual((outcome["replans"], outcome["stopped"]), (1, "b"))
        self.assertEqual(len(fake.requests), 4)                        # it stops, it does not loop

    def test_executor_sees_goal_done_list_and_current_step(self):
        fake = Fake(text_reply("ok"))
        execute_step(fake, "G", [("s1", "r1")], "s2")
        sent = fake.requests[0]["messages"][0]["content"][0]["text"]
        for part in ("Goal: G", "s1: r1", "Current step: s2"):
            self.assertIn(part, sent)

    def test_make_plan_cleans_the_model_output(self):
        fake = Fake(tool_reply({"steps": ["x", " ", "y"]}))
        self.assertEqual(make_plan(fake, "g"), ["x", "y"])


class ReflectionTests(unittest.TestCase):
    def test_code_checks(self):
        self.assertEqual(checks("Order A123 will be replaced.", "A123"), [])
        self.assertIn("Missing the order ID A123.", checks("Sorry about that.", "A123"))
        self.assertTrue(any("Too long" in i for i in checks("A123 " + "word " * 70, "A123")))

    def test_review_returns_issues_only_when_not_passed(self):
        self.assertEqual(review(Fake(tool_reply({"passed": True, "issues": ["ignored"]})), "d"), [])
        self.assertEqual(review(Fake(tool_reply({"passed": False, "issues": ["bad date"]})), "d"), ["bad date"])

    def test_revises_until_it_passes_and_sends_all_issues(self):
        fake = Fake(text_reply("Sorry! It arrives Friday."),                       # draft: no ID, a date promise
                    tool_reply({"passed": False, "issues": ["promises Friday"]}),   # round 1 review
                    text_reply("Sorry about order A123, we will send a replacement or refund."),   # revision
                    tool_reply({"passed": True, "issues": []}))                     # round 2 review
        final = reflect(fake, "req", "A123")
        self.assertIn("A123", final)
        revise_request = fake.requests[2]["messages"][0]["content"][0]["text"]
        self.assertIn("Missing the order ID A123.", revise_request)    # from the code check
        self.assertIn("promises Friday", revise_request)               # from the reviewer
        self.assertEqual(len(fake.requests), 4)

    def test_rounds_are_capped_and_best_effort_is_returned(self):
        fail = tool_reply({"passed": False, "issues": ["still bad"]})
        fake = Fake(text_reply("d0"), fail, text_reply("d1"), fail, text_reply("d2"))
        self.assertEqual(reflect(fake, "req", "A123", max_rounds=2), "d2")
        self.assertEqual(len(fake.requests), 5)


class ThinkingTests(unittest.TestCase):
    def test_effort_sits_in_output_config_not_in_thinking(self):
        fake = Fake(text_reply("ok"))
        think(fake, "i", "t", effort="low", show=True)
        fields = fake.requests[0]["additionalModelRequestFields"]
        self.assertEqual(fields["thinking"], {"type": "adaptive", "display": "summarized"})
        self.assertEqual(fields["output_config"], {"effort": "low"})
        self.assertNotIn("effort", fields["thinking"])

    def test_display_is_left_out_unless_asked(self):
        fake = Fake(text_reply("ok"))
        think(fake, "i", "t")
        self.assertEqual(fake.requests[0]["additionalModelRequestFields"]["thinking"], {"type": "adaptive"})

    def test_reasoning_blocks_are_skipped_and_empty_ones_are_fine(self):
        reply = {"output": {"message": {"content": [
            {"reasoningContent": {"reasoningText": {"text": "", "signature": "sig"}}},
            {"reasoningContent": {"reasoningText": {"text": "weighing the policy", "signature": "s"}}},
            {"text": "Refund to a gift card."}]}}, "usage": {"outputTokens": 321}}
        answer, reasoning, tokens = think(Fake(reply), "i", "t")
        self.assertEqual((answer, reasoning, tokens), ("Refund to a gift card.", "weighing the policy", 321))


@unittest.skipUnless(LIVE, "set RUN_LIVE=1 to call Bedrock")
class LiveTests(unittest.TestCase):
    def setUp(self):
        from common import CountingClient
        self.client = CountingClient(boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "ap-south-1")))

    def test_plan_is_a_short_list(self):
        steps = make_plan(self.client, GOAL)
        self.assertTrue(1 <= len(steps) <= 6)

    def test_reflect_returns_a_reply_that_passes_the_code_checks_or_stops_at_three_rounds(self):
        final = reflect(self.client, "My headphones from order A123 arrived broken.", "A123")
        self.assertTrue(final)
        self.assertLessEqual(self.client.calls, 1 + 3 * 2 + 3)         # a draft, then at most 3 rounds of review and revise

    def test_think_returns_an_answer(self):
        answer, _, tokens = think(self.client, "Answer briefly.", "What is 17 * 3?", effort="low")
        self.assertIn("51", answer)
        self.assertGreater(tokens, 0)


if __name__ == "__main__":
    unittest.main()
