"""A complete support agent in one file: plain Python and boto3, no framework.  Run: python3 agent.py"""
import inspect
import json
import os
import re
import time
import typing
import uuid
from concurrent.futures import ThreadPoolExecutor

MODEL_ID = os.environ.get("MODEL_ID", "global.anthropic.claude-haiku-5-5")
JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


# region decorator
def tool(risky=False):
    """Turn a normal Python function into a tool. Type hints become the input schema, the docstring the description."""
    def wrap(fn):
        hints = typing.get_type_hints(fn)
        params = {name: {"type": JSON_TYPES.get(hints.get(name, str), "string")} for name in inspect.signature(fn).parameters}
        fn.risky = risky
        fn.spec = {"toolSpec": {"name": fn.__name__, "description": inspect.getdoc(fn),
                                "inputSchema": {"json": {"type": "object", "properties": params, "required": list(params)}}}}
        return fn
    return wrap
# endregion decorator


def ask_in_terminal(name, args):
    return input(f"Approve {name} {args}? [y/N] ").strip().lower() == "y"


def log(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)


class Agent:
# region init
    def __init__(self, client, system, tools, approve=ask_in_terminal, max_steps=8, token_budget=6000,
                 model_id=MODEL_ID, log=log):
        self.client, self.system, self.approve, self.log = client, system, approve, log
        self.max_steps, self.token_budget, self.model_id = max_steps, token_budget, model_id
        self.tools = {t.__name__: t for t in tools}
        self.tool_config = {"tools": [t.spec for t in tools]}
        self.messages = []                      # short-term memory for this session
        self.last_input_tokens = 0
# endregion init

# region chat
    def chat(self, text):
        trace = uuid.uuid4().hex[:8]            # every log line from this request carries it
        self.messages.append({"role": "user", "content": [{"text": text}]})
        for step in range(1, self.max_steps + 1):
            started = time.perf_counter()
            response = self.client.converse(
                modelId=self.model_id, system=[{"text": self.system}], messages=self.messages,
                toolConfig=self.tool_config, inferenceConfig={"maxTokens": 500, "temperature": 0})
            usage, message = response["usage"], response["output"]["message"]
            self.last_input_tokens = usage["inputTokens"]
            self.log("model_call", trace=trace, step=step, ms=round((time.perf_counter() - started) * 1000),
                     input_tokens=usage["inputTokens"], output_tokens=usage["outputTokens"], stop=response["stopReason"])
            self.messages.append(message)
            calls = [b["toolUse"] for b in message["content"] if "toolUse" in b]
            if not calls:                       # no tool requested: this is the final answer
                self.compact()
                text = "".join(b["text"] for b in message["content"] if "text" in b)
                return re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.S).strip()   # some models print their notes
            with ThreadPoolExecutor(max_workers=len(calls)) as pool:
                results = list(pool.map(lambda call: self.run_tool(call, trace), calls))
            self.messages.append({"role": "user", "content": results})
        self.log("step_limit", trace=trace, max_steps=self.max_steps)
        return "I could not finish this. A person will follow up with you."
# endregion chat

# region run_tool
    def run_tool(self, call, trace):
        name, args = call["name"], call["input"]
        status, output = "ok", None
        if name not in self.tools:
            status, output = "error", {"type": "UnknownTool", "message": f"No tool named {name}."}
        elif self.tools[name].risky and not self.approve(name, args):
            status, output = "error", {"type": "PermissionError", "message": "A person did not approve this action."}
        else:
            try:
                output = self.tools[name](**args)
            except Exception as error:          # the model can read this and recover
                status, output = "error", {"type": type(error).__name__, "message": str(error)}
        self.log("tool_call", trace=trace, tool=name, input=args, status=status)
        text = json.dumps({"status": status, "result": output} if status == "ok" else {"status": status, **output})
        return {"toolResult": {"toolUseId": call["toolUseId"], "content": [{"text": text}]}}
# endregion run_tool

# region memory
    def compact(self):
        """If the input grew past the budget, summarize the older turns and keep the latest turn whole."""
        if self.last_input_tokens <= self.token_budget:
            return
        starts = [i for i, m in enumerate(self.messages)
                  if m["role"] == "user" and any("text" in b for b in m["content"])]
        if len(starts) < 2:
            return
        old, latest = self.messages[:starts[-1]], self.messages[starts[-1]:]
        transcript = "\n".join(f"{m['role']}: {b['text']}" for m in old for b in m["content"] if "text" in b)
        summary = self.client.converse(
            modelId=self.model_id, system=[{"text": "Summarize this support conversation in two sentences. Keep order IDs and amounts."}],
            messages=[{"role": "user", "content": [{"text": transcript}]}], inferenceConfig={"maxTokens": 150, "temperature": 0}
        )["output"]["message"]["content"][0]["text"]
        latest[0] = {"role": "user", "content": [{"text": f"Earlier in this conversation: {summary}"}] + latest[0]["content"]}
        self.messages = latest
        self.log("compacted", dropped_messages=len(old))
# endregion memory


# region tools
ORDERS = {"A123": {"item": "headphones", "amount": 1499, "status": "delivered 2 days ago"}}
REFUNDED = set()


@tool()
def get_order(order_id: str):
    """Look up an order by its ID."""
    order = ORDERS.get(order_id.strip().upper())
    if not order:
        raise LookupError(f"No order {order_id}. Ask the customer to check the ID, for example A123.")
    return order


@tool()
def check_refund_policy(topic: str):
    """Get the refund policy. Read only."""
    return "Refunds within 30 days of delivery. The money arrives in 5 to 7 business days."


@tool(risky=True)
def issue_refund(order_id: str, amount: int):
    """Refund an order, in rupees. Only after the order and the policy confirm it is allowed."""
    key = order_id.strip().upper()
    if key in REFUNDED:
        return f"Order {key} was already refunded."
    REFUNDED.add(key)
    return {"refund_id": f"R-{key}-1", "amount": amount}
# endregion tools

SYSTEM = ("You are a support agent for an online shop. Look up any order ID the customer mentions with get_order. "
          "Check the order and the refund policy before any refund, "
          "and refund only when both allow it. Answer only from tool results, and say plainly when something failed. "
          "Keep replies short.")


if __name__ == "__main__":
    import boto3
    agent = Agent(boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "ap-south-1")),
                  SYSTEM, [get_order, check_refund_policy, issue_refund])
    for line in ("Hi, I am Asha. My headphones, order A123, arrived broken. I would like a refund.",
                 "Thanks. When will I get the money?",
                 "Can you check the status of order Z999?"):
        print(f"\nAsha: {line}")
        print("Agent:", agent.chat(line))
