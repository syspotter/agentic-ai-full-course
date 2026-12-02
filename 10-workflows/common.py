"""Shared helpers for lesson 10. Each pattern file imports from here."""
import os
import threading
from concurrent.futures import ThreadPoolExecutor

MODEL_ID = os.environ.get("MODEL_ID", "global.anthropic.claude-haiku-5-5")
DEMO_MESSAGE = "My headphones order A123 arrived broken, I need them for a flight tomorrow."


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


def demo_message(argv):
    return " ".join(argv[1:]) or DEMO_MESSAGE


# region helpers
def say(client, instruction, text, temperature=0.0, model_id=MODEL_ID):
    """One small, focused model call: an instruction and some text."""
    response = client.converse(modelId=model_id, system=[{"text": instruction}],
                               messages=[{"role": "user", "content": [{"text": text}]}],
                               inferenceConfig={"maxTokens": 400, "temperature": temperature})
    return "".join(block["text"] for block in response["output"]["message"]["content"] if "text" in block).strip()


def ask_tool(client, tool_config, instruction, text, model_id=MODEL_ID):
    """A forced tool call (lesson 6): the model must answer with the tool's input. Depends on the model."""
    response = client.converse(modelId=model_id, system=[{"text": instruction}],
                               messages=[{"role": "user", "content": [{"text": text}]}],
                               toolConfig=tool_config, inferenceConfig={"maxTokens": 300, "temperature": 0})
    for block in response["output"]["message"]["content"]:
        if "toolUse" in block:
            return block["toolUse"]["input"]
    raise ValueError("the model did not call the tool")


def run_parallel(jobs):
    """Run independent jobs at the same time. Total time is the slowest job, not the sum."""
    with ThreadPoolExecutor(max_workers=max(len(jobs), 1)) as pool:
        futures = {name: pool.submit(job) for name, job in jobs.items()}
        return {name: future.result() for name, future in futures.items()}
# endregion helpers
