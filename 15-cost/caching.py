"""Prompt caching: send the same long guide twice.  Run: python3 caching.py"""
import os
import time
from pathlib import Path

from common import MODEL_ID
from cost import total_input
from reliability import make_client

GUIDE = Path(__file__).with_name("policy_guide.md").read_text()


# region cachepoint
def cache_point():
    """A checkpoint. Set CACHE_TTL=1h only on models that support it (some Claude models). Leave it unset for Nova: it only has 5 minutes."""
    point = {"type": "default"}
    if os.environ.get("CACHE_TTL"):
        point["ttl"] = os.environ["CACHE_TTL"]
    return {"cachePoint": point}


def ask_cached(client, question, model_id=MODEL_ID):
    """Stable text first, then the checkpoint, then the part that changes. Everything before the checkpoint is cached."""
    response = client.converse(
        modelId=model_id,
        system=[{"text": GUIDE}, cache_point()],
        messages=[{"role": "user", "content": [{"text": question}]}],
        inferenceConfig={"maxTokens": 200})
    return response["usage"], response["metrics"]["latencyMs"]
# endregion cachepoint


# region report
def describe(usage):
    return (f"input={usage.get('inputTokens', 0)} cache_write={usage.get('cacheWriteInputTokens', 0)} "
            f"cache_read={usage.get('cacheReadInputTokens', 0)} total_in={total_input(usage)}")
# endregion report


if __name__ == "__main__":
    client = make_client()
    print("model:", MODEL_ID)
    for question in ("My parcel arrived broken. What happens now?", "How long do card refunds take?",
                     "Can I cancel an order that has shipped?"):
        usage, latency = ask_cached(client, question)
        print(f"{latency:>5} ms  {describe(usage)}")
        time.sleep(3)
