"""Article 6: tool calling on Amazon Bedrock. Good tool design, errors, parallel calls, forced tools."""
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

MODEL_ID = os.environ.get("MODEL_ID", "global.anthropic.claude-haiku-5-5")

# region tools
ORDER_ID = re.compile(r"^[A-Z]\d{3}$")
REFUND_WINDOW_DAYS = 30
ORDERS = {   # extra fields the agent does not need, to show why we trim
    "A123": {"item": "headphones", "status": "delivered", "days_since_delivery": 5,
             "shipping_address": "12 Park Street", "card_last4": "4242"},
    "B456": {"item": "speaker", "status": "delivered", "days_since_delivery": 60,
             "shipping_address": "9 Lake Road", "card_last4": "1111"},
}
REFUNDS = {}          # order_id -> status. Stands in for your payment service.


def get_order(order_id):
    if not ORDER_ID.match(order_id):                       # validate INSIDE the tool
        return {"error": f"invalid order ID '{order_id}'. Order IDs look like A123: "
                         "one capital letter and three digits."}
    order = ORDERS.get(order_id)
    if order is None:
        return {"error": f"order {order_id} not found. Ask the customer to check the ID."}
    return {key: order[key] for key in ("item", "status", "days_since_delivery")}   # only what the agent needs


def check_policy(days_since_delivery):
    if not isinstance(days_since_delivery, int) or days_since_delivery < 0:
        return {"error": "days_since_delivery must be a whole number, 0 or more. Use the value from get_order."}
    return {"refund_allowed": days_since_delivery <= REFUND_WINDOW_DAYS, "window_days": REFUND_WINDOW_DAYS}


def issue_refund(order_id):
    order = get_order(order_id)
    if "error" in order:
        return order
    if order["days_since_delivery"] > REFUND_WINDOW_DAYS:              # the rule lives in code
        return {"error": f"refund not allowed: delivered {order['days_since_delivery']} days ago, "
                         f"the window is {REFUND_WINDOW_DAYS} days."}
    if order_id in REFUNDS:                                            # idempotent: a retry does not pay twice
        return {"refund": "already issued", "order_id": order_id}
    REFUNDS[order_id] = "issued"
    return {"refund": "issued", "order_id": order_id}


TOOLS = {"get_order": get_order, "check_policy": check_policy, "issue_refund": issue_refund}
# endregion tools


# region toolconfig
TOOL_CONFIG = {"tools": [
    {"toolSpec": {
        "name": "get_order",
        "description": ("Look up one order by its ID. Use this whenever the customer mentions an order. "
                        "Returns the item, the status and the days since delivery. Does not change anything."),
        "inputSchema": {"json": {
            "type": "object",
            "properties": {"order_id": {"type": "string",
                                        "description": "Order ID: one capital letter and three digits, for example A123"}},
            "required": ["order_id"]}}}},
    {"toolSpec": {
        "name": "check_policy",
        "description": ("Check whether a refund is allowed, given the days since delivery from get_order. "
                        "Returns refund_allowed and the window in days. Does not change anything."),
        "inputSchema": {"json": {
            "type": "object",
            "properties": {"days_since_delivery": {"type": "integer", "description": "Whole days, for example 5"}},
            "required": ["days_since_delivery"]}}}},
    {"toolSpec": {
        "name": "issue_refund",
        "description": ("Refund one order in full. Use only after check_policy says a refund is allowed. "
                        "CHANGES MONEY and cannot be undone."),
        "inputSchema": {"json": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "Order ID, for example A123"}},
            "required": ["order_id"]}}}},
]}
# endregion toolconfig


# region run_tool
MAX_RESULT_CHARS = 2000


def trim_result(output, limit=MAX_RESULT_CHARS):
    """Everything a tool returns is re-sent on every step. Keep it small."""
    text = json.dumps(output)
    if len(text) <= limit:
        return output
    return {"truncated": True, "preview": text[:limit], "note": f"result cut to {limit} characters, narrow the request"}


def run_tool(tools, name, arguments):
    """Returns (output, is_error). Never raises."""
    if name not in tools:
        return f"unknown tool {name}. Available tools: {sorted(tools)}", True
    try:
        output = tools[name](**arguments)
    except Exception as error:                                  # bad arguments, or a bug in the tool
        return f"{type(error).__name__}: {error}", True
    if isinstance(output, dict) and "error" in output:          # the tool reported a problem, with a hint
        return output["error"], True
    return trim_result(output), False


def to_tool_result(tool_use_id, output, is_error):
    if is_error:
        return {"toolResult": {"toolUseId": tool_use_id, "content": [{"text": output}], "status": "error"}}
    return {"toolResult": {"toolUseId": tool_use_id, "content": [{"json": output}]}}

# endregion run_tool


# region run_tools
def run_tools(tools, content, approve=lambda name, arguments: True):
    """Run EVERY toolUse block in a reply at the same time. One toolResult per request, in order."""
    calls = [block["toolUse"] for block in content if "toolUse" in block]
    allowed = [approve(call["name"], call["input"]) for call in calls]       # ask a human first, one at a time
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(run_tool, tools, call["name"], call["input"]) if ok else None
                   for call, ok in zip(calls, allowed)]
    blocks = []
    for call, future in zip(calls, futures):
        output, is_error = future.result() if future else ("a human did not approve this action", True)
        blocks.append(to_tool_result(call["toolUseId"], output, is_error))   # each result keeps its own ID
    return blocks
# endregion run_tools


# region loop
SYSTEM = "You are a support agent for an online store. Look up the order and check the policy before any refund."


def run_agent(client, goal, tools=TOOLS, tool_config=TOOL_CONFIG, tool_choice=None, model_id=MODEL_ID,
              max_steps=10, approve=lambda name, arguments: True, log=lambda *args: None):
    config = {**tool_config, "toolChoice": tool_choice} if tool_choice else tool_config
    messages = [{"role": "user", "content": [{"text": goal}]}]
    for step in range(1, max_steps + 1):
        response = client.converse(modelId=model_id, system=[{"text": SYSTEM}], messages=messages,
                                   toolConfig=config, inferenceConfig={"maxTokens": 1000, "temperature": 0})
        reply = response["output"]["message"]
        messages.append(reply)
        text = "".join(b["text"] for b in reply["content"] if "text" in b)
        if response["stopReason"] != "tool_use":
            if response["stopReason"] == "max_tokens":
                raise RuntimeError("answer was cut off")
            return {"text": text, "messages": messages, "steps": step}
        for block in reply["content"]:
            if "toolUse" in block:
                log(f"act: {block['toolUse']['name']}({block['toolUse']['input']})")
        results = run_tools(tools, reply["content"], approve)                  # ACT, in parallel
        for block in results:
            log(f"observe: {block['toolResult']['content'][0]}")
        messages.append({"role": "user", "content": results})                  # OBSERVE
    raise RuntimeError(f"stopped after {max_steps} steps")
# endregion loop


# region forced
TRIAGE_TOOL = {"toolSpec": {
    "name": "record_triage",
    "description": "Record the triage result for one customer message. Call this exactly once.",
    "inputSchema": {"json": {
        "type": "object",
        "properties": {
            "category": {"type": "string", "enum": ["refund", "delivery", "account", "other"]},
            "priority": {"type": "string", "enum": ["high", "normal"]},
            "needs_human": {"type": "boolean"}},
        "required": ["category", "priority", "needs_human"]}}}}

TRIAGE_SYSTEM = """You are a support triage assistant for an online store.
priority is "high" if money is lost or the customer is angry. needs_human is true if the customer
asks for a person or threatens legal action. If unsure, use category "other"."""


def triage_with_tool(client, message, model_id=MODEL_ID):
    """Force the model to answer through a tool, so the answer arrives as a ready dictionary."""
    response = client.converse(
        modelId=model_id, system=[{"text": TRIAGE_SYSTEM},],
        messages=[{"role": "user", "content": [{"text": f"<message>{message}</message>"}]}],
        toolConfig={"tools": [TRIAGE_TOOL], "toolChoice": {"tool": {"name": "record_triage"}}},
        inferenceConfig={"maxTokens": 300, "temperature": 0})
    for block in response["output"]["message"]["content"]:
        if "toolUse" in block:
            return validate_triage(block["toolUse"]["input"])             # still validate in code
    raise ValueError("the model did not call the tool")


def validate_triage(data):
    schema = TRIAGE_TOOL["toolSpec"]["inputSchema"]["json"]["properties"]
    if set(data) != set(schema):
        raise ValueError(f"fields must be exactly {sorted(schema)}")
    for field in ("category", "priority"):
        if data[field] not in schema[field]["enum"]:
            raise ValueError(f"{field} must be one of {schema[field]['enum']}")
    if not isinstance(data["needs_human"], bool):
        raise ValueError("needs_human must be true or false")
    return data
# endregion forced


if __name__ == "__main__":
    import sys
    import boto3
    client = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "ap-south-1"))

    def ask_human(name, arguments):
        if name != "issue_refund":
            return True
        return input(f"Approve {name}({arguments})? [y/N] ").strip().lower() == "y"

    goal = sys.argv[1] if len(sys.argv) > 1 else "Where are my orders A123 and B456, and what about 999?"
    result = run_agent(client, goal, approve=ask_human, log=print)
    print("reply:", result["text"])
