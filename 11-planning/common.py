"""Shared helpers for lesson 11. Each technique file imports from here."""
import os
import threading

MODEL_ID = os.environ.get("MODEL_ID", "global.anthropic.claude-haiku-5-5")


class CountingClient:
    """Wraps the real Bedrock client and counts model calls, so we can see what a workflow costs."""

    def __init__(self, client):
        self.client, self.calls, self._lock = client, 0, threading.Lock()

    def converse(self, **kwargs):
        with self._lock:
            self.calls += 1
        return self.client.converse(**kwargs)


def demo_client():
    import boto3
    return CountingClient(boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "ap-south-1")))


# region helpers
def say(client, instruction, text, temperature=0.0, model_id=MODEL_ID, max_tokens=600):
    """One small, focused model call: an instruction and some text."""
    response = client.converse(modelId=model_id, system=[{"text": instruction}],
                               messages=[{"role": "user", "content": [{"text": text}]}],
                               inferenceConfig={"maxTokens": max_tokens, "temperature": temperature})
    return "".join(block["text"] for block in response["output"]["message"]["content"] if "text" in block).strip()


def ask_tool(client, tool_config, instruction, text, model_id=MODEL_ID, max_tokens=300):
    """A forced tool call (lesson 6): the model must answer with the tool's input. Depends on the model."""
    response = client.converse(modelId=model_id, system=[{"text": instruction}],
                               messages=[{"role": "user", "content": [{"text": text}]}],
                               toolConfig=tool_config, inferenceConfig={"maxTokens": max_tokens, "temperature": 0})
    for block in response["output"]["message"]["content"]:
        if "toolUse" in block:
            return block["toolUse"]["input"]
    raise ValueError("the model did not call the tool")
