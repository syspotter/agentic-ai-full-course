"""Fast tests of the pure parts need no AWS. The live tests call Bedrock for real:
    RUN_LIVE=1 python3 -m unittest discover -s tests -v
(Needs your Bedrock key or login, and costs a few cents.)"""
import os, sys, unittest
import boto3
from botocore.exceptions import ClientError

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bedrock_chat import Chat, ask, explain_error, extract_text, make_client

LIVE = os.environ.get("RUN_LIVE") == "1"


def error(code, message=""):
    return ClientError({"Error": {"Code": code, "Message": message}}, "Converse")


class PureTests(unittest.TestCase):
    def test_extract_text_joins_text_blocks_and_skips_others(self):
        response = {"output": {"message": {"role": "assistant", "content": [
            {"reasoningContent": {"reasoningText": {"text": "thinking", "signature": "s"}}},
            {"text": "Final "}, {"text": "answer"}]}}}
        self.assertEqual(extract_text(response), "Final answer")

    def test_errors_get_a_hint_and_the_aws_message(self):
        for code, word in [("AccessDeniedException", "access"), ("ValidationException", "model ID"),
                           ("ThrottlingException", "retry"), ("UnrecognizedClientException", "expired")]:
            msg = explain_error(error(code, "details here"))
            self.assertTrue(msg.startswith(code))
            self.assertIn(word.lower(), msg.lower())
            self.assertIn("AWS says: details here", msg)

    def test_operation_not_allowed_means_account_block(self):
        self.assertIn("ACCOUNT", explain_error(error("ValidationException", "Operation not allowed")))

    def test_unknown_error_code(self):
        self.assertIn("Unexpected error", explain_error(error("WeirdException")))


@unittest.skipUnless(LIVE, "set RUN_LIVE=1 to call Bedrock")
class LiveBedrockTests(unittest.TestCase):
    def setUp(self):
        self.client = make_client()

    def test_first_call(self):
        result = ask(self.client, "In one sentence, what is an AI agent?", system="You are a concise teacher.")
        self.assertTrue(result["text"])
        self.assertEqual(result["stop_reason"], "end_turn")
        self.assertGreater(result["input_tokens"], 0)
        self.assertGreater(result["output_tokens"], 0)

    def test_tiny_max_tokens_is_reported(self):
        result = ask(self.client, "Write a long story about a dragon.", max_tokens=5)
        self.assertEqual(result["stop_reason"], "max_tokens")

    def test_chat_remembers_only_because_we_resend_the_history(self):
        chat = Chat(self.client, system="You are a friendly assistant. Keep answers short.")
        chat.say("Hi, I'm Asha")
        self.assertIn("asha", chat.say("What's my name?").lower())
        self.assertEqual([m["role"] for m in chat.messages], ["user", "assistant"] * 2)
        fresh = Chat(self.client, system="You are a friendly assistant. Keep answers short.")
        self.assertNotIn("asha", fresh.say("What's my name?").lower())


if __name__ == "__main__":
    unittest.main()
