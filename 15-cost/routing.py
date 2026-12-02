"""Send easy work to a small model and hard work to a big one.  Run: python3 routing.py"""
import os

from common import MODEL_ID
from reliability import make_client

SMALL = os.environ.get("SMALL_MODEL_ID", MODEL_ID)
BIG = os.environ.get("BIG_MODEL_ID", MODEL_ID)


# region route
EASY = {"classify", "extract", "format"}


def pick_model(task_kind, small=SMALL, big=BIG):
    """Routing by task type is a plain lookup, with no model call. Unknown kinds go to the big model."""
    return small if task_kind in EASY else big


def run_task(client, task_kind, text, max_tokens=200):
    model_id = pick_model(task_kind)
    response = client.converse(modelId=model_id, messages=[{"role": "user", "content": [{"text": text}]}],
                               inferenceConfig={"maxTokens": max_tokens})
    reply = "".join(b["text"] for b in response["output"]["message"]["content"] if "text" in b).strip()
    return model_id, reply, response["usage"]
# endregion route


# region tier
def with_tier(request, tier):
    """Same request, different speed and price. 'priority' is faster and costs more, 'flex' is cheaper and slower.
    Check the model card first: not every model supports every tier."""
    return {**request, "serviceTier": {"type": tier}}
# endregion tier


if __name__ == "__main__":
    client = make_client()
    if SMALL == BIG:
        print("Note: SMALL_MODEL_ID and BIG_MODEL_ID are not set, so both tasks use", BIG, "\n")
    tasks = (("classify", "Reply with one word only: billing, delivery or other.\nMessage: Where is my parcel?", 5),
             ("reason", "A customer was charged twice and the parcel is late. Which should we handle first and why? "
                        "Answer in three sentences.", 150))
    for kind, text, max_tokens in tasks:
        model_id, reply, usage = run_task(client, kind, text, max_tokens)
        print(f"[{kind}] -> {model_id}\n{reply}\nusage: {usage['inputTokens']} in, {usage['outputTokens']} out\n")
