"""Pattern: a supervisor with specialists as tools.  Run: python3 supervisor.py [message]"""
import os
import sys

from agent import Agent
from common import MODEL_ID, demo_client
from shop import get_order, search_policy

MESSAGE = "My order A123 arrived broken, what can you do?"


# region specialists
ORDERS_AGENT = "You look up orders. Use get_order, then reply with the facts only, in one line."
POLICY_AGENT = "You answer questions about shop policy. Use search_policy and answer only from its results, in one line."


def build_specialists(client, log=lambda *a: None):
    orders = Agent(client, "orders", ORDERS_AGENT, log=log, tools=[{
        "name": "get_order", "description": "Look up an order by its ID.",
        "properties": {"order_id": {"type": "string"}}, "run": get_order}])
    policy = Agent(client, "policy", POLICY_AGENT, log=log, tools=[{
        "name": "search_policy", "description": "Search the shop policy.",
        "properties": {"query": {"type": "string"}}, "run": search_policy}])
    return orders, policy
# endregion specialists


# region supervisor
def as_tool(agent, name, description):
    """Agents as tools: calling the tool runs the whole agent and returns only its answer."""
    return {"name": name, "description": description,
            "properties": {"task": {"type": "string", "description": "What to ask this agent, with the facts it needs"}},
            "run": lambda task: agent.run(task)}


SUPERVISOR = ("You are a support supervisor. Delegate to your specialists, then write a short, friendly reply to the "
              "customer using only what they tell you. Ask each specialist for what it needs, including the order ID.")


def build_supervisor(client, log=lambda *a: None, model_id=MODEL_ID):
    orders, policy = build_specialists(client, log)
    return Agent(client, "supervisor", SUPERVISOR, model_id=model_id, log=log, tools=[
        as_tool(orders, "ask_orders_agent", "Ask the orders agent about an order: what it is and its delivery status."),
        as_tool(policy, "ask_policy_agent", "Ask the policy agent what the shop policy says, for example about refunds.")])
# endregion supervisor


if __name__ == "__main__":
    client = demo_client()
    message = " ".join(sys.argv[1:]) or MESSAGE
    print("customer:", message, "\n")
    supervisor = build_supervisor(client, log=print, model_id=os.environ.get("SUPERVISOR_MODEL_ID", MODEL_ID))
    print("\nreply:", supervisor.run(message))
    print("model calls:", client.calls)
