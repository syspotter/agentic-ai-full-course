"""An agent that logs one JSON line per step.  Run: python3 traced_agent.py [question]"""
import json
import sys
import time
import uuid

from common import MODEL_ID, demo_client
from shop import check_refund_policy, get_order

SYSTEM = ("You are a support agent for an online shop. Use your tools to look up facts, and answer only from them. "
          "You can look up orders and the refund policy. You cannot issue refunds. Keep answers short.")
TOOLS = {"get_order": get_order, "check_refund_policy": check_refund_policy}
TOOL_CONFIG = {"tools": [
    {"toolSpec": {"name": "get_order", "description": "Look up an order by its ID.",
                  "inputSchema": {"json": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}}},
    {"toolSpec": {"name": "check_refund_policy", "description": "Get the refund policy.",
                  "inputSchema": {"json": {"type": "object", "properties": {"question": {"type": "string"}}}}}}]}


# region trace
def emit(event, **fields):
    """One JSON object per line on stdout. On Lambda, containers or AgentCore it goes to CloudWatch Logs."""
    print(json.dumps({"event": event, **fields}), flush=True)


def run_agent(client, question, trace_id=None, model_id=MODEL_ID, max_steps=5, emit=emit):
    """The agent loop. Every line from one conversation carries the same trace_id."""
    trace_id, tools_called = trace_id or uuid.uuid4().hex[:12], []
    messages = [{"role": "user", "content": [{"text": question}]}]
    for step in range(1, max_steps + 1):
        started = time.perf_counter()
        response = client.converse(modelId=model_id, system=[{"text": SYSTEM}], messages=messages, toolConfig=TOOL_CONFIG,
                                   inferenceConfig={"maxTokens": 500, "temperature": 0})
        emit("model_call", trace_id=trace_id, step=step, latency_ms=round((time.perf_counter() - started) * 1000),
             input_tokens=response["usage"]["inputTokens"], output_tokens=response["usage"]["outputTokens"],
             stop_reason=response["stopReason"])
        message = response["output"]["message"]
        messages.append(message)
        calls = [b["toolUse"] for b in message["content"] if "toolUse" in b]
        if not calls:
            answer = "".join(b["text"] for b in message["content"] if "text" in b).strip()
            return {"trace_id": trace_id, "answer": answer, "tools": tools_called, "steps": step}
        results = []
        for call in calls:
            emit("tool_call", trace_id=trace_id, step=step, tool=call["name"], input=call["input"])
            tools_called.append(call["name"])
            try:
                result = str(TOOLS[call["name"]](**call["input"]))
            except Exception as error:
                result = f"Error: {error}"
            results.append({"toolResult": {"toolUseId": call["toolUseId"], "content": [{"text": result}]}})
        messages.append({"role": "user", "content": results})
    emit("step_limit", trace_id=trace_id, max_steps=max_steps)
    return {"trace_id": trace_id, "answer": "I could not finish in time.", "tools": tools_called, "steps": max_steps}
# endregion trace


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "My headphones from order A123 arrived broken. Can I get a refund?"
    result = run_agent(demo_client(), question)
    print("\nanswer:", result["answer"])
