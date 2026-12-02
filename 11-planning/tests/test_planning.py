"""Pure tests need no AWS. Live tests call Bedrock:  RUN_LIVE=1 python3 -m unittest discover -s tests -v"""
import os
import sys
import unittest

import boto3
from botocore.validate import validate_parameters

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from planning import GOAL, PLAN_TOOL, STEP_TOOL, clean_steps, execute_step, make_plan, run_plan
from reflection import REVIEW_TOOL, checks, reflect, review

LIVE = os.environ.get("RUN_LIVE") == "1"


def text_reply(text, tokens=5):
    return {"output": {"message": {"content": [{"text": text}]}}, "usage": {"outputTokens": tokens}}


def done(result):
    return tool_reply({"status": "done", "result": result})


def blocked(result):
    return tool_reply({"status": "blocked", "result": result})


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

    def test_tool_configs_are_valid_converse_requests(self):
        client = boto3.client("bedrock-runtime", region_name="ap-south-1", aws_access_key_id="t", aws_secret_access_key="t")
        shape = client.meta.service_model.operation_model("Converse").input_shape
        for config in (PLAN_TOOL, STEP_TOOL, REVIEW_TOOL):
            validate_parameters({"modelId": "m", "toolConfig": config,
                                 "messages": [{"role": "user", "content": [{"text": "hi"}]}]}, shape)


class RunPlanTests(unittest.TestCase):
    def test_all_steps_work_without_replanning(self):
        fake = Fake(tool_reply({"steps": ["one", "two"]}), done("r1"), done("r2"))
        outcome = run_plan(fake, "goal")
        self.assertEqual(outcome["done"], [("one", "r1"), ("two", "r2")])
        self.assertEqual((outcome["replans"], outcome["stopped"]), (0, None))
        self.assertEqual(len(fake.requests), 3)

    def test_a_blocked_step_triggers_one_replan_with_context(self):
        fake = Fake(tool_reply({"steps": ["list cases", "read wiki", "write"]}), done("cases"),
                    blocked("no wiki access"),
                    tool_reply({"steps": ["summarize refund policy", "write"]}), done("policy"), done("guide"))
        outcome = run_plan(fake, "goal")
        self.assertEqual([s for s, _ in outcome["done"]], ["list cases", "summarize refund policy", "write"])
        self.assertEqual(outcome["replans"], 1)
        replan_request = fake.requests[3]["messages"][0]["content"][0]["text"]
        self.assertIn("list cases: cases", replan_request)             # what is already done
        self.assertIn("no wiki access", replan_request)                # the problem
        step_after_replan = fake.requests[4]["messages"][0]["content"][0]["text"]
        self.assertIn("was blocked", step_after_replan)                # the executor is told, so it works around it

    def test_replans_are_capped(self):
        fake = Fake(tool_reply({"steps": ["a"]}), blocked("x"), tool_reply({"steps": ["b"]}), blocked("y"))
        outcome = run_plan(fake, "goal", max_replans=1)
        self.assertEqual((outcome["replans"], outcome["stopped"]), (1, "b"))
        self.assertEqual(len(fake.requests), 4)                        # it stops, it does not loop

    def test_prose_that_mentions_blocked_does_not_stop_the_run(self):
        # a real run had the model write "BLOCKED: ..." and then do the work; the status field is what counts
        fake = Fake(tool_reply({"steps": ["a"]}), done("BLOCKED: no wiki. Here is the guide anyway."))
        self.assertEqual(run_plan(fake, "goal")["stopped"], None)

    def test_executor_sees_goal_done_list_current_step_and_notes(self):
        fake = Fake(done("ok"))
        self.assertEqual(execute_step(fake, "G", [("s1", "r1")], "s2", notes=["wiki is unavailable"])["status"], "done")
        sent = fake.requests[0]["messages"][0]["content"][0]["text"]
        for part in ("Goal: G", "s1: r1", "Current step: s2", "wiki is unavailable"):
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


if __name__ == "__main__":
    unittest.main()
