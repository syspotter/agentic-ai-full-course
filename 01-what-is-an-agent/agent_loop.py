"""Article 1: chatbot vs workflow vs agent, with a fake model (no AWS needed)."""

# region tools
ORDERS = {
    "A123": {"status": "delivered", "days_since_delivery": 5},
    "B456": {"status": "delivered", "days_since_delivery": 60},
}
REFUND_WINDOW_DAYS = 30


def get_order(order_id):
    return ORDERS.get(order_id, {"error": "order not found"})


def check_policy(order_id):
    order = ORDERS[order_id]
    return {"refund_allowed": order["days_since_delivery"] <= REFUND_WINDOW_DAYS}


def issue_refund(order_id):
    return {"refund": "issued", "order_id": order_id}


TOOLS = {"get_order": get_order, "check_policy": check_policy, "issue_refund": issue_refund}
# endregion tools


# region workflow
def classify_ticket(text):
    # LLM call 1. In a real workflow this is a model call. Here it is a stub.
    return "refund_request" if "refund" in text.lower() else "other"


def write_reply(outcome):
    # LLM call 2. In a real workflow the model turns the outcome into a friendly reply.
    replies = {
        "refunded": "Done, your order has been refunded.",
        "refused": "Sorry, this order is outside the 30-day refund window.",
        "not_found": "Order not found.",
    }
    return replies[outcome]


def workflow(ticket_text, order_id):
    if classify_ticket(ticket_text) != "refund_request":      # step 1: LLM classifies
        return "Passed to a human."
    order = get_order(order_id)                                # step 2: code looks up the order
    if "error" in order:
        return write_reply("not_found")
    if check_policy(order_id)["refund_allowed"]:               # step 3: code checks the policy
        issue_refund(order_id)
        return write_reply("refunded")                         # step 4: LLM writes the reply
    return write_reply("refused")                              # step 4: LLM writes the reply
# endregion workflow


# region fake_model
def fake_model(messages):
    """Stands in for the LLM. Reads the last message and picks the next step."""
    last = messages[-1]
    if last["role"] == "user":
        order_id = last["content"].split()[-1]
        return {"type": "tool_call", "name": "get_order", "args": {"order_id": order_id}}
    obs, order_id = last["content"], last["args"]["order_id"]
    if last["name"] == "get_order":
        if "error" in obs:
            return {"type": "final", "text": "I could not find that order."}
        return {"type": "tool_call", "name": "check_policy", "args": {"order_id": order_id}}
    if last["name"] == "check_policy":
        if obs["refund_allowed"]:
            return {"type": "tool_call", "name": "issue_refund", "args": {"order_id": order_id}}
        return {"type": "final", "text": "Sorry, this order is outside the 30-day refund window."}
    return {"type": "final", "text": "Done, your order has been refunded."}
# endregion fake_model


# region agent
def run_agent(goal, model, tools, max_steps=8):
    messages = [{"role": "user", "content": goal}]
    for step in range(1, max_steps + 1):
        reply = model(messages)                                   # think
        if reply["type"] == "final":                              # goal met: stop
            return reply["text"], messages
        name, args = reply["name"], reply["args"]
        if name in tools:
            result = tools[name](**args)                          # act: OUR code runs the tool
        else:
            result = {"error": f"unknown tool {name}"}            # tell the model, do not crash
        print(f"step {step}: {name}({args}) -> {result}")
        messages.append({"role": "tool", "name": name, "args": args, "content": result})  # observe
    return "Stopped: step limit reached.", messages
# endregion agent


if __name__ == "__main__":
    for order in ("A123", "B456", "Z999"):
        print(f"--- goal: refund order {order}")
        answer, _ = run_agent(f"refund order {order}", fake_model, TOOLS)
        print("reply:", answer)
