"""Adaptive thinking on Bedrock.  Run: python3 thinking.py"""
from common import MODEL_ID, demo_client

POLICY = ("Refund policy: damaged items get a replacement or full refund within 30 days of delivery. "
          "Gift-card purchases are refunded to a new gift card. Items marked final sale are not refundable "
          "unless damaged on arrival, which needs a photo. Orders over 500 need manager approval.")
CASE = ("Case: a final-sale jacket, paid with a gift card, 520 in total, delivered 12 days ago. "
        "The customer says the zip was broken on arrival and has sent a photo. What should we do?")


# region think
def think(client, instruction, text, effort="medium", show=False, model_id=MODEL_ID):
    """One call with adaptive thinking. Returns the answer, the reasoning summary and the output tokens."""
    thinking = {"type": "adaptive"}
    if show:
        thinking["display"] = "summarized"                    # otherwise the reasoning text comes back empty
    response = client.converse(
        modelId=model_id, system=[{"text": instruction}],
        messages=[{"role": "user", "content": [{"text": text}]}],
        inferenceConfig={"maxTokens": 4000},
        additionalModelRequestFields={"thinking": thinking, "output_config": {"effort": effort}})
    answer, reasoning = [], []
    for block in response["output"]["message"]["content"]:
        if "reasoningContent" in block:                       # skip reasoning blocks, keep only the answer
            reasoning.append(block["reasoningContent"].get("reasoningText", {}).get("text", ""))
        elif "text" in block:
            answer.append(block["text"])
    return "".join(answer).strip(), " ".join(reasoning).strip(), response["usage"]["outputTokens"]
# endregion think


if __name__ == "__main__":
    client = demo_client()
    for effort in ("low", "high"):
        answer, reasoning, tokens = think(client, "You are a careful support lead. Decide and explain briefly.",
                                          f"{POLICY}\n\n{CASE}", effort=effort, show=True)
        print(f"--- effort: {effort} | output tokens: {tokens} | reasoning summary: {len(reasoning)} characters")
        print(answer, "\n")
