"""Pure tests need no AWS. Live tests call Bedrock:  RUN_LIVE=1 python3 -m unittest discover -s tests -v"""
import os
import sys
import threading
import time
import unittest

import copy

import boto3
from botocore.validate import validate_parameters

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agent import Agent
from common import CountingClient
from handoff import MESSAGE as HANDOFF_MESSAGE, build_team, run_swarm
from orchestrator import QUESTION, SPLIT_TOOL, orchestrate
from shop import get_order, search_policy
from supervisor import MESSAGE, as_tool, build_supervisor

LIVE = os.environ.get("RUN_LIVE") == "1"


def text(answer):
    return {"output": {"message": {"role": "assistant", "content": [{"text": answer}]}}}


def calls(*tool_calls):
    return {"output": {"message": {"role": "assistant", "content": [
        {"toolUse": {"toolUseId": f"id{n}", "name": name, "input": args}} for n, (name, args) in enumerate(tool_calls)]}}}


def split(*subtasks):
    return calls(("split", {"subtasks": list(subtasks)}))


class Fake:
    """Replays scripted replies in order and records every request. Thread-safe, as agents run tools in parallel."""

    def __init__(self, *replies):
        self.replies, self.requests, self.lock = list(replies), [], threading.Lock()

    def converse(self, **kwargs):
        with self.lock:
            self.requests.append(copy.deepcopy(kwargs))                  # keep what was sent, not a list that grows later
            return self.replies.pop(0)


class ByAgent(Fake):
    """Replies by agent (found from its instructions), because parallel specialists call in any order."""

    def __init__(self, **by_agent):
        super().__init__()
        self.by_agent = {key: list(value) for key, value in by_agent.items()}

    def converse(self, **kwargs):
        with self.lock:
            self.requests.append(copy.deepcopy(kwargs))
            system = kwargs["system"][0]["text"]
            key = "orders" if "look up orders" in system else "policy" if "shop policy" in system else "supervisor"
            return self.by_agent[key].pop(0)


class ShopTests(unittest.TestCase):
    def test_tools(self):
        self.assertIn("headphones", get_order("a123"))
        self.assertIn("No order found", get_order("Z999"))
        self.assertIn("full refund", search_policy("can I get a refund?"))
        self.assertIn("No policy", search_policy("zzz qqq"))


class AgentTests(unittest.TestCase):
    def agent(self, fake, **kwargs):
        tool = {"name": "get_order", "description": "d", "properties": {"order_id": {"type": "string"}}, "run": get_order}
        return Agent(fake, "orders", "inst", tools=[tool], **kwargs)

    def test_loop_runs_the_tool_and_returns_the_final_answer(self):
        fake = Fake(calls(("get_order", {"order_id": "A123"})), text("Headphones."))
        self.assertEqual(self.agent(fake).run("task"), "Headphones.")
        result = fake.requests[1]["messages"][-1]["content"][0]["toolResult"]
        self.assertIn("headphones", result["content"][0]["text"])

    def test_every_run_starts_with_a_fresh_context(self):
        fake = Fake(text("one"), text("two"))
        agent = Agent(fake, "a", "inst")
        agent.run("first")
        agent.run("second")
        self.assertEqual(len(fake.requests[1]["messages"]), 1)          # nothing carried over
        self.assertNotIn("toolConfig", fake.requests[0])                # no tools, so no toolConfig

    def test_tool_error_becomes_a_message_for_the_model(self):
        fake = Fake(calls(("get_order", {"wrong": 1})), text("sorry"))
        self.assertEqual(self.agent(fake).run("t"), "sorry")
        self.assertIn("Error", fake.requests[1]["messages"][-1]["content"][0]["toolResult"]["content"][0]["text"])

    def test_step_limit(self):
        fake = Fake(*[calls(("get_order", {"order_id": "A123"}))] * 3)
        self.assertIn("step limit", self.agent(fake, max_steps=3).run("t"))
        self.assertEqual(len(fake.requests), 3)

    def test_tool_calls_run_in_parallel(self):
        def slow(**kwargs):
            time.sleep(0.3)
            return "ok"
        tool = {"name": "slow", "description": "d", "properties": {"x": {"type": "string"}}, "run": slow}
        fake = Fake(calls(("slow", {"x": "1"}), ("slow", {"x": "2"}), ("slow", {"x": "3"})), text("done"))
        started = time.time()
        Agent(fake, "a", "i", tools=[tool]).run("t")
        self.assertLess(time.time() - started, 0.8)


class SupervisorTests(unittest.TestCase):
    def test_specialists_context_stays_out_of_the_supervisor(self):
        fake = ByAgent(
            supervisor=[calls(("ask_orders_agent", {"task": "order A123"}), ("ask_policy_agent", {"task": "refund policy"})),
                        text("Sorry! We can replace them or refund you.")],
            orders=[calls(("get_order", {"order_id": "A123"})), text("headphones, delivered 2 days ago")],
            policy=[calls(("search_policy", {"query": "refund"})), text("replacement or full refund")])
        answer = build_supervisor(fake).run(MESSAGE)
        self.assertIn("Sorry", answer)
        self.assertEqual(len(fake.requests), 6)                          # 2 supervisor + 2 x 2 specialist calls
        final_messages = fake.requests[-1]["messages"] if "supervisor" in fake.requests[-1]["system"][0]["text"] else \
            [r for r in fake.requests if "support supervisor" in r["system"][0]["text"]][-1]["messages"]
        self.assertEqual(len(final_messages), 3)                         # task, its two delegations, the two short answers
        flat = str(final_messages)
        self.assertIn("headphones, delivered 2 days ago", flat)           # the short answer is there
        self.assertNotIn("search_policy", flat)                           # the specialists' own tool calls are not
        self.assertNotIn("get_order", flat)

    def test_as_tool_returns_only_the_answer(self):
        agent = Agent(Fake(text("short answer")), "x", "i")
        self.assertEqual(as_tool(agent, "ask_x", "d")["run"]("do it"), "short answer")


class OrchestratorTests(unittest.TestCase):
    def test_split_work_combine(self):
        fake = Fake(split("cost", "risk"), text("w1"), text("w2"), text("final"))
        subtasks, answers, final = orchestrate(fake, "q")
        self.assertEqual(subtasks, ["cost", "risk"])
        self.assertEqual(final, "final")
        self.assertEqual(len(fake.requests), 4)
        combine_request = fake.requests[-1]["messages"][0]["content"][0]["text"]
        self.assertIn("cost", combine_request)
        self.assertIn("risk", combine_request)

    def test_more_than_four_subtasks_are_cut(self):
        fake = Fake(split(*"abcdef"), *[text("w")] * 4, text("final"))
        self.assertEqual(len(orchestrate(fake, "q")[0]), 4)

    def test_nothing_to_split_just_answers(self):
        fake = Fake(split(" ", ""), text("direct"))
        self.assertEqual(orchestrate(fake, "q"), ([], [], "direct"))

    def test_split_tool_is_valid(self):
        client = boto3.client("bedrock-runtime", region_name="ap-south-1", aws_access_key_id="t", aws_secret_access_key="t")
        shape = client.meta.service_model.operation_model("Converse").input_shape
        validate_parameters({"modelId": "m", "toolConfig": SPLIT_TOOL,
                             "messages": [{"role": "user", "content": [{"text": "hi"}]}]}, shape)


class HandoffTests(unittest.TestCase):
    def test_control_passes_and_the_new_agent_sees_the_conversation(self):
        fake = Fake(calls(("hand_off", {"to": "refunds"})), calls(("search_policy", {"query": "refund"})), text("Replacement or refund."))
        name, answer = run_swarm(build_team(fake), "triage", HANDOFF_MESSAGE)
        self.assertEqual((name, answer), ("refunds", "Replacement or refund."))
        refunds_system = fake.requests[1]["system"][0]["text"]
        self.assertIn("refunds", refunds_system)                         # a different agent, with its own instructions
        self.assertIn(HANDOFF_MESSAGE, str(fake.requests[1]["messages"]))   # but the same conversation

    def test_handoffs_are_capped(self):
        names = ["refunds", "triage"] * 3
        fake = Fake(*[calls(("hand_off", {"to": n})) for n in names])
        name, answer = run_swarm(build_team(fake), "triage", "hi", max_handoffs=3)
        self.assertIn("Too many handoffs", answer)
        self.assertEqual(len(fake.requests), 4)

    def test_unknown_team_is_refused(self):
        fake = Fake(calls(("hand_off", {"to": "legal"})))
        self.assertIn("Unknown team", run_swarm(build_team(fake), "triage", "hi")[1])

    def test_every_agent_can_hand_off_so_history_stays_valid(self):
        team = build_team(Fake())
        for agent in team.values():
            names = [s["toolSpec"]["name"] for s in agent.tool_config()["tools"]]
            self.assertIn("hand_off", names)

    def test_tool_configs_are_valid_converse_requests(self):
        client = boto3.client("bedrock-runtime", region_name="ap-south-1", aws_access_key_id="t", aws_secret_access_key="t")
        shape = client.meta.service_model.operation_model("Converse").input_shape
        for agent in build_team(Fake()).values():
            validate_parameters({"modelId": "m", "toolConfig": agent.tool_config(),
                                 "messages": [{"role": "user", "content": [{"text": "hi"}]}]}, shape)


@unittest.skipUnless(LIVE, "set RUN_LIVE=1 to call Bedrock")
class LiveTests(unittest.TestCase):
    def setUp(self):
        self.client = CountingClient(boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "ap-south-1")))

    def test_supervisor_answers_with_both_facts(self):
        reply = build_supervisor(self.client).run(MESSAGE).lower()
        self.assertTrue("replace" in reply or "refund" in reply)

    def test_orchestrator_returns_subtasks_and_an_answer(self):
        subtasks, _, final = orchestrate(self.client, QUESTION)
        self.assertTrue(2 <= len(subtasks) <= 4 and final)

    def test_swarm_ends_at_a_specialist(self):
        name, answer = run_swarm(build_team(self.client), "triage", HANDOFF_MESSAGE)
        self.assertIn(name, ("refunds", "delivery"))
        self.assertTrue(answer)


if __name__ == "__main__":
    unittest.main()
