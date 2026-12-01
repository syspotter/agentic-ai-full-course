"""Pure tests need no AWS. Live tests call Bedrock:  RUN_LIVE=1 python3 -m unittest discover -s tests -v"""
import os
import sys
import tempfile
import unittest
from datetime import date

import boto3
from botocore.validate import validate_parameters

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from memory import (MemoryStore, build_system, chat_turn, compact, estimate_tokens, extract_facts, extract_request,
                    looks_secret, merge_facts, msg, split_point, summary_request, to_transcript,
                    trim_old_tool_results)

LIVE = os.environ.get("RUN_LIVE") == "1"


def tool_call(tool_id, name="get_order"):
    return {"role": "assistant", "content": [{"toolUse": {"toolUseId": tool_id, "name": name, "input": {"order_id": "A123"}}}]}


def tool_result(tool_id, text="big output " * 50):
    return {"role": "user", "content": [{"toolResult": {"toolUseId": tool_id, "content": [{"text": text}]}}]}


def history():
    """user, then two tool round trips, then plain turns"""
    return [msg("user", "refund A123"), tool_call("t1"), tool_result("t1"), tool_call("t2"), tool_result("t2"),
            msg("assistant", "done"), msg("user", "thanks"), msg("assistant", "welcome")]


class ShortTermTests(unittest.TestCase):
    def test_estimate_grows_with_text(self):
        self.assertLess(estimate_tokens([msg("user", "hi")]), estimate_tokens([msg("user", "hi " * 500)]))

    def test_transcript_includes_tool_calls_and_results(self):
        text = to_transcript(history())
        self.assertIn("tool call: get_order", text)
        self.assertIn("tool result:", text)
        self.assertIn("user: refund A123", text)

    def test_split_never_separates_a_tool_call_from_its_result(self):
        messages = history()
        for keep in range(1, len(messages) + 1):
            recent = messages[split_point(messages, keep):]
            if recent:
                self.assertEqual(recent[0]["role"], "user")                       # a conversation must start with user
                self.assertFalse(any("toolResult" in b for b in recent[0]["content"]))   # and not with an orphan result

    def test_split_keeps_at_least_the_requested_tail_when_clean(self):
        messages = [msg("user" if i % 2 == 0 else "assistant", f"m{i}") for i in range(20)]
        self.assertEqual(len(messages) - split_point(messages, 4), 4)

    def test_trim_replaces_only_old_tool_results_and_keeps_ids(self):
        messages = history()
        trimmed = trim_old_tool_results(messages, keep_recent=2)
        old_result = trimmed[2]["content"][0]["toolResult"]
        self.assertEqual(old_result["toolUseId"], "t1")
        self.assertIn("removed", old_result["content"][0]["text"])
        self.assertEqual(trimmed[-2:], messages[-2:])                              # recent messages untouched
        self.assertIn("big output", messages[2]["content"][0]["toolResult"]["content"][0]["text"])   # input not changed

    def test_compact_does_nothing_under_budget(self):
        messages = [msg("user", "hi")]
        self.assertEqual(compact(None, messages, budget=1000), (messages, None))

    def test_requests_are_valid_converse_requests(self):
        client = boto3.client("bedrock-runtime", region_name="ap-south-1", aws_access_key_id="t", aws_secret_access_key="t")
        shape = client.meta.service_model.operation_model("Converse").input_shape
        validate_parameters(summary_request(history()), shape)
        validate_parameters(extract_request(history()), shape)


class LongTermTests(unittest.TestCase):
    def test_merge_adds_skips_duplicates_and_dates_facts(self):
        old = [{"fact": "Name is Asha", "saved": "2026-01-01"}]
        merged = merge_facts(old, ["name is asha", "Prefers email"], today=date(2026, 2, 2))
        self.assertEqual([f["fact"] for f in merged], ["Name is Asha", "Prefers email"])
        self.assertEqual(merged[1]["saved"], "2026-02-02")
        self.assertEqual(merged[0]["saved"], "2026-01-01")                          # the old date is kept

    def test_secret_numbers_are_detected(self):
        self.assertTrue(looks_secret("Card 4111 1111 1111 1111"))
        self.assertTrue(looks_secret("card 4111-1111-1111-1111"))
        self.assertFalse(looks_secret("Order A123 arrived broken"))

    def test_store_keeps_users_separate_and_forgets(self):
        with tempfile.TemporaryDirectory() as folder:
            store = MemoryStore(os.path.join(folder, "m.json"))
            store.add("asha", ["Prefers email"])
            store.add("ravi", ["Prefers phone"])
            self.assertEqual([f["fact"] for f in store.recall("asha")], ["Prefers email"])
            self.assertEqual(store.recall("nobody"), [])
            store.forget("asha")
            self.assertEqual(store.recall("asha"), [])
            self.assertEqual(len(store.recall("ravi")), 1)                          # others stay

    def test_old_facts_expire(self):
        with tempfile.TemporaryDirectory() as folder:
            store = MemoryStore(os.path.join(folder, "m.json"))
            store.add("asha", ["Old issue"], today=date(2026, 1, 1))
            store.add("asha", ["New issue"], today=date(2026, 6, 1))
            facts = store.recall("asha", max_age_days=30, today=date(2026, 6, 10))
            self.assertEqual([f["fact"] for f in facts], ["New issue"])

    def test_store_survives_a_new_object(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "m.json")
            MemoryStore(path).add("asha", ["Prefers email"])
            self.assertEqual(len(MemoryStore(path).recall("asha")), 1)


class ContextTests(unittest.TestCase):
    def test_build_system_order(self):
        text = build_system("BASE", [{"fact": "Prefers email", "saved": "x"}], "SUMMARY TEXT")
        self.assertLess(text.index("BASE"), text.index("Prefers email"))
        self.assertLess(text.index("Prefers email"), text.index("SUMMARY TEXT"))

    def test_build_system_skips_empty_parts(self):
        self.assertEqual(build_system("BASE"), "BASE")


@unittest.skipUnless(LIVE, "set RUN_LIVE=1 to call Bedrock")
class LiveTests(unittest.TestCase):
    def setUp(self):
        self.client = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "ap-south-1"))

    def test_summary_keeps_the_order_id(self):
        messages = [msg("user" if i % 2 == 0 else "assistant", text) for i, text in enumerate(
            ["Hi, I'm Asha, my order A123 arrived broken.", "Sorry about that. Do you want a replacement?",
             "Yes please.", "Done. How should we update you?", "By email.", "Noted.", "Thanks.", "You're welcome."])]
        recent, summary = compact(self.client, messages, budget=10, keep=4)
        self.assertEqual(recent[0]["role"], "user")
        self.assertIn("A123", summary)

    def test_extraction_finds_the_preference(self):
        messages = [msg("user", "I'm Asha. Please email me, I can't take calls at work."), msg("assistant", "Sure.")]
        facts = extract_facts(self.client, messages)
        self.assertTrue(any("email" in fact.lower() for fact in facts))

    def test_second_session_uses_memory(self):
        facts = [{"fact": "Name is Asha", "saved": "2026-01-01"}, {"fact": "Order A123 arrived broken", "saved": "2026-01-01"}]
        _, answer = chat_turn(self.client, [], "What is my name and which order is the problem?", facts=facts)
        self.assertIn("Asha", answer)
        self.assertIn("A123", answer)


if __name__ == "__main__":
    unittest.main()
