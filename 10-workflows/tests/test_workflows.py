"""Pure tests need no AWS. Live tests call Bedrock:  RUN_LIVE=1 python3 -m unittest discover -s tests -v"""
import os
import sys
import threading
import time
import unittest

import boto3
from botocore.validate import validate_parameters

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chaining import ASK_FOR_ID, FACTS_TOOL, has_order_id, write_reply
from common import CountingClient, run_parallel
from parallel import analyze, is_urgent, is_yes, majority
from routing import HANDLERS, ROUTE_TOOL, handle, route

LIVE = os.environ.get("RUN_LIVE") == "1"


class GateTests(unittest.TestCase):
    def test_order_ids(self):
        for good in ("A123", " Z999 "):
            self.assertTrue(has_order_id({"order_id": good}), good)
        for bad in ("", "123", "a123", "AB12", "A1234", "none"):
            self.assertFalse(has_order_id({"order_id": bad}), bad)
        self.assertFalse(has_order_id({}))

    def test_gate_stops_the_chain_after_one_model_call(self):
        class Fake:
            calls = 0

            def converse(self, **kwargs):
                self.calls += 1
                return {"output": {"message": {"content": [{"toolUse": {"input": {"problem": "broken", "order_id": ""}}}]}}}
        fake = Fake()
        self.assertEqual(write_reply(fake, "my headphones are broken"), ASK_FOR_ID)
        self.assertEqual(fake.calls, 1)                               # extract only; no draft, no polish

    def test_full_chain_passes_each_output_to_the_next_step(self):
        seen = []

        class Fake:
            def converse(self, **kwargs):
                seen.append(kwargs["messages"][0]["content"][0]["text"])
                if "toolConfig" in kwargs:
                    return {"output": {"message": {"content": [{"toolUse": {"input": {"problem": "broken", "order_id": "A123"}}}]}}}
                return {"output": {"message": {"content": [{"text": f"reply{len(seen)}"}]}}}
        self.assertEqual(write_reply(Fake(), "msg"), "reply3")
        self.assertEqual(seen[0], "msg")                              # step 1 gets the message
        self.assertIn("A123", seen[1])                                # step 2 gets the facts
        self.assertEqual(seen[2], "reply2")                           # step 3 gets step 2's draft


class VotingTests(unittest.TestCase):
    def test_majority(self):
        self.assertTrue(majority([True, True, False]))
        self.assertFalse(majority([True, False, False]))
        self.assertFalse(majority([True, False]))                    # a tie is not a majority
        self.assertFalse(majority([]))

    def test_yes_parsing(self):
        for yes in ("Yes", "yes.", " YES, it is urgent"):
            self.assertTrue(is_yes(yes), yes)
        for no in ("No", "Not sure", ""):
            self.assertFalse(is_yes(no), no)


class ParallelTests(unittest.TestCase):
    def test_total_time_is_the_slowest_not_the_sum(self):
        started = time.time()
        results = run_parallel({name: (lambda n=name: (time.sleep(0.3), n)[1]) for name in "abc"})
        self.assertLess(time.time() - started, 0.8)                  # three 0.3 s jobs, well under 0.9 s
        self.assertEqual(results, {"a": "a", "b": "b", "c": "c"})

    def test_an_error_in_one_job_is_raised(self):
        with self.assertRaises(ZeroDivisionError):
            run_parallel({"ok": lambda: 1, "bad": lambda: 1 / 0})

    def test_counting_is_thread_safe(self):
        class Echo:
            def converse(self, **kwargs):
                return {}
        counter = CountingClient(Echo())
        threads = [threading.Thread(target=lambda: [counter.converse() for _ in range(100)]) for _ in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(counter.calls, 800)


class ToolShapeTests(unittest.TestCase):
    def test_tool_configs_are_valid_converse_requests(self):
        client = boto3.client("bedrock-runtime", region_name="ap-south-1", aws_access_key_id="t", aws_secret_access_key="t")
        shape = client.meta.service_model.operation_model("Converse").input_shape
        for config in (FACTS_TOOL, ROUTE_TOOL):
            validate_parameters({"modelId": "m", "toolConfig": config,
                                 "messages": [{"role": "user", "content": [{"text": "hi"}]}]}, shape)

    def test_routes_match_the_handlers(self):
        enum = ROUTE_TOOL["tools"][0]["toolSpec"]["inputSchema"]["json"]["properties"]["team"]["enum"]
        self.assertEqual(sorted(enum), sorted(HANDLERS))


@unittest.skipUnless(LIVE, "set RUN_LIVE=1 to call Bedrock")
class LiveTests(unittest.TestCase):
    MESSAGE = "My headphones order A123 arrived broken, I need them for a flight tomorrow."

    def setUp(self):
        self.client = CountingClient(boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "ap-south-1")))

    def test_chain_asks_for_the_id_when_it_is_missing(self):
        reply = write_reply(self.client, "My headphones arrived broken, I need a refund.")
        self.assertEqual(reply, ASK_FOR_ID)
        self.assertEqual(self.client.calls, 1)                        # the gate stopped it after one call

    def test_chain_uses_three_calls_with_an_order_id(self):
        write_reply(self.client, self.MESSAGE)
        self.assertEqual(self.client.calls, 3)

    def test_router_picks_refunds(self):
        self.assertEqual(route(self.client, self.MESSAGE), "refunds")

    def test_handle_uses_two_calls(self):
        handle(self.client, self.MESSAGE)
        self.assertEqual(self.client.calls, 2)

    def test_analysis_has_three_parts_in_three_calls(self):
        result = analyze(self.client, self.MESSAGE)
        self.assertEqual(set(result), {"summary", "sentiment", "language"})
        self.assertEqual(self.client.calls, 3)

    def test_vote_uses_three_calls(self):
        urgent, votes = is_urgent(self.client, self.MESSAGE)
        self.assertEqual(len(votes), 3)
        self.assertEqual(self.client.calls, 3)


if __name__ == "__main__":
    unittest.main()
