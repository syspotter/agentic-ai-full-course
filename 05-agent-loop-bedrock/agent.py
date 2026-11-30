"""Article 5: the agent loop (ReAct) on Amazon Bedrock, plain Python and boto3."""
import os

# region tools
ORDERS = {
    "A123": {"item": "headphones", "status": "delivered", "days_since_delivery": 5},
    "B456": {"item": "speaker", "status": "delivered", "days_since_delivery": 60},
}
REFUND_WINDOW_DAYS = 30
REFUNDS = []          # stands in for your payment service


def get_order(order_id):
    return ORDERS.get(order_id, {"error": "order not found"})


def check_policy(days_since_delivery):
    return {"refund_allowed": days_since_delivery <= REFUND_WINDOW_DAYS, "window_days": REFUND_WINDOW_DAYS}


def issue_refund(order_id):
    order = ORDERS.get(order_id)
    if order is None:
        return {"error": "order not found"}
    if order["days_since_delivery"] > REFUND_WINDOW_DAYS:     # the real check lives in CODE
        return {"error": "refund not allowed by policy"}
    REFUNDS.append(order_id)
    return {"refund": "issued", "order_id": order_id}


TOOLS = {"get_order": get_order, "check_policy": check_policy, "issue_refund": issue_refund}
# endregion tools


# region toolconfig
TOOL_CONFIG = {"tools": [
    {"toolSpec": {
        "name": "get_order",
        "description": "Look up an order by its ID. Returns the item, status and days since delivery.",
        "inputSchema": {"json": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "The order ID, for example A123"}},
            "required": ["order_id"]}}}},
    {"toolSpec": {
        "name": "check_policy",
        "description": "Check whether a refund is allowed for an order delivered this many days ago.",
        "inputSchema": {"json": {
            "type": "object",
            "properties": {"days_since_delivery": {"type": "integer"}},
            "required": ["days_since_delivery"]}}}},
    {"toolSpec": {
        "name": "issue_refund",
        "description": "Refund an order. Use only after check_policy says a refund is allowed.",
        "inputSchema": {"json": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"]}}}},
]}
# endregion toolconfig


# region loop
SYSTEM = "You are a support agent for an online store. Look up the order and check the policy before any refund."
MODEL_ID = os.environ.get("MODEL_ID", "global.anthropic.claude-haiku-5-5")


def run_agent(client, goal, tools=TOOLS, tool_config=TOOL_CONFIG, model_id=MODEL_ID,
              max_steps=10, log=lambda *args: None):
    messages = [{"role": "user", "content": [{"text": goal}]}]
    totals = {"input_tokens": 0, "output_tokens": 0}
    for step in range(1, max_steps + 1):
        response = client.converse(
            modelId=model_id, system=[{"text": SYSTEM}], messages=messages, toolConfig=tool_config,
            inferenceConfig={"maxTokens": 1000, "temperature": 0})          # THINK
        reply = response["output"]["message"]
        messages.append(reply)                                              # keep the model's own reply
        totals["input_tokens"] += response["usage"]["inputTokens"]
        totals["output_tokens"] += response["usage"]["outputTokens"]
        text = "".join(b["text"] for b in reply["content"] if "text" in b)
        if text:
            log(f"think: {text}")

        if response["stopReason"] != "tool_use":                            # DONE
            if response["stopReason"] == "max_tokens":
                raise RuntimeError("answer was cut off")
            return {"text": text, "messages": messages, "steps": step, **totals}

        results = []
        for block in reply["content"]:
            if "toolUse" not in block:
                continue
            call = block["toolUse"]
            log(f"act: {call['name']}({call['input']})")
            output = run_tool(tools, call["name"], call["input"])           # ACT: our code runs it
            log(f"observe: {output}")
            results.append({"toolResult": {"toolUseId": call["toolUseId"],  # same ID as the request
                                           "content": [{"json": output}]}})
        messages.append({"role": "user", "content": results})               # OBSERVE
    raise RuntimeError(f"stopped after {max_steps} steps")                  # the safety stop


def run_tool(tools, name, arguments):
    if name not in tools:
        return {"error": f"unknown tool {name}"}
    try:
        return tools[name](**arguments)
    except Exception as error:                      # bad arguments or a bug: tell the model, do not crash
        return {"error": f"{type(error).__name__}: {error}"}
# endregion loop


if __name__ == "__main__":
    import sys
    import boto3
    goal = sys.argv[1] if len(sys.argv) > 1 else "Please refund my order A123"
    client = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "ap-south-1"))
    result = run_agent(client, goal, log=print)
    print("reply:", result["text"])
    print(f"{result['steps']} model calls, {len(result['messages'])} messages, "
          f"{result['input_tokens']} input tokens, {result['output_tokens']} output tokens")
