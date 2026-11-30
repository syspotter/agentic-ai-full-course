"""Tests use botocore's Stubber on a REAL boto3 client. Stubber checks every request and every
response against the real Bedrock Converse API model, so a wrong field name fails here."""
import os, sys, unittest
import boto3
from botocore.exceptions import ClientError
from botocore.stub import Stubber

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bedrock_chat import MODEL_ID, Chat, ask, explain_error, extract_text


def client():
    c = boto3.client("bedrock-runtime", region_name="ap-south-1",
                     aws_access_key_id="test", aws_secret_access_key="test")
    return c, Stubber(c)


def reply(text, stop="end_turn", i=30, o=12, blocks=None):
    content = blocks or [{"text": text}]
    return {"output": {"message": {"role": "assistant", "content": content}}, "stopReason": stop,
            "usage": {"inputTokens": i, "outputTokens": o, "totalTokens": i + o},
            "metrics": {"latencyMs": 400}}


class AskTests(unittest.TestCase):
    def test_request_and_response_shape(self):
        c, s = client()
        s.add_response("converse", reply("An agent uses tools in a loop."), {
            "modelId": MODEL_ID,
            "messages": [{"role": "user", "content": [{"text": "What is an agent?"}]}],
            "inferenceConfig": {"maxTokens": 300, "temperature": 0.2},
            "system": [{"text": "Be brief."}]})
        with s:
            r = ask(c, "What is an agent?", system="Be brief.")
        self.assertEqual(r, {"text": "An agent uses tools in a loop.", "input_tokens": 30,
                             "output_tokens": 12, "stop_reason": "end_turn"})

    def test_max_tokens_stop_reason_is_returned(self):
        c, s = client()
        s.add_response("converse", reply("cut off", stop="max_tokens"))
        with s:
            self.assertEqual(ask(c, "x")["stop_reason"], "max_tokens")

    def test_switching_model_changes_only_the_model_id(self):
        c, s = client()
        s.add_response("converse", reply("ok"), {
            "modelId": "global.anthropic.claude-sonnet-5-5",
            "messages": [{"role": "user", "content": [{"text": "hi"}]}],
            "inferenceConfig": {"maxTokens": 300, "temperature": 0.2}})
        with s:
            ask(c, "hi", model_id="global.anthropic.claude-sonnet-5-5")

    def test_extract_text_skips_non_text_blocks(self):
        r = reply("", blocks=[{"reasoningContent": {"reasoningText": {"text": "thinking", "signature": "s"}}},
                              {"text": "Final "}, {"text": "answer"}])
        self.assertEqual(extract_text(r), "Final answer")


class ChatTests(unittest.TestCase):
    def test_second_call_resends_the_first_exchange(self):
        c, s = client()
        cfg = {"maxTokens": 300, "temperature": 0.2}
        m1 = {"role": "user", "content": [{"text": "Hi, I'm Asha"}]}
        a1 = {"role": "assistant", "content": [{"text": "Hello Asha!"}]}
        m2 = {"role": "user", "content": [{"text": "What's my name?"}]}
        s.add_response("converse", reply("Hello Asha!"), {"modelId": MODEL_ID, "messages": [m1], "inferenceConfig": cfg})
        s.add_response("converse", reply("Your name is Asha."), {"modelId": MODEL_ID, "messages": [m1, a1, m2], "inferenceConfig": cfg})
        chat = Chat(c)
        with s:
            chat.say("Hi, I'm Asha")
            self.assertEqual(chat.say("What's my name?"), "Your name is Asha.")
        self.assertEqual([m["role"] for m in chat.messages], ["user", "assistant", "user", "assistant"])

    def test_system_prompt_is_sent_every_call(self):
        c, s = client()
        cfg = {"maxTokens": 300, "temperature": 0.2}
        m1 = {"role": "user", "content": [{"text": "hi"}]}
        s.add_response("converse", reply("hey"), {"modelId": MODEL_ID, "messages": [m1],
                       "inferenceConfig": cfg, "system": [{"text": "Be kind."}]})
        with s:
            Chat(c, system="Be kind.").say("hi")


class ErrorTests(unittest.TestCase):
    def test_errors_get_a_hint(self):
        for code, word in [("AccessDeniedException", "access"), ("ValidationException", "model ID"),
                           ("ThrottlingException", "retry")]:
            c, s = client()
            s.add_client_error("converse", service_error_code=code, http_status_code=400)
            with s:
                with self.assertRaises(ClientError) as cm:
                    ask(c, "x")
            msg = explain_error(cm.exception)
            self.assertTrue(msg.startswith(code))
            self.assertIn(word.lower(), msg.lower())

    def test_unknown_error_code(self):
        c, s = client()
        s.add_client_error("converse", service_error_code="WeirdException")
        with s:
            with self.assertRaises(ClientError) as cm:
                ask(c, "x")
        self.assertIn("Unexpected error", explain_error(cm.exception))


if __name__ == "__main__":
    unittest.main()
