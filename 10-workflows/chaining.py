"""Pattern 1: prompt chaining.  Run: python3 chaining.py [your message]"""
import json
import re

from common import ask_tool, demo_client, demo_message, say


# region chain
FACTS_TOOL = {"tools": [{"toolSpec": {
    "name": "save_facts", "description": "Save the facts from a customer message.",
    "inputSchema": {"json": {"type": "object", "properties": {
        "problem": {"type": "string", "description": "The customer's problem in one sentence"},
        "order_id": {"type": "string", "description": "Order ID such as A123, or an empty string if none is given"}},
        "required": ["problem", "order_id"]}}}}],
    "toolChoice": {"tool": {"name": "save_facts"}}}

ASK_FOR_ID = "Thanks for getting in touch. Could you tell us your order ID (for example A123) so we can look into it?"


def has_order_id(facts):
    """The gate: a plain code check, no model needed."""
    return bool(re.fullmatch(r"[A-Z]\d{3}", facts.get("order_id", "").strip()))


def extract_facts(client, message):
    """Step 1: free text in, a small dict out, for example {"problem": "headphones arrived broken", "order_id": "A123"}."""
    return ask_tool(client, FACTS_TOOL, "Extract the facts from the customer message.", message)


def write_reply(client, message):
    """Prompt chaining: each step's output is the next step's input."""
    facts = extract_facts(client, message)                                             # step 1: message -> facts
    if not has_order_id(facts):                                                        # gate: plain code, no model
        return ASK_FOR_ID
    draft = say(client, "Write a short reply to the customer that solves this problem.", json.dumps(facts))  # step 2: facts -> draft
    return say(client, "Rewrite this reply in a warm, simple tone. Keep it short.", draft)                 # step 3: draft -> final reply
# endregion chain


if __name__ == "__main__":
    import sys
    client, message = demo_client(), demo_message(sys.argv)
    print("message:", message)
    print("reply:", write_reply(client, message))
    print("model calls:", client.calls)
