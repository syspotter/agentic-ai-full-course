"""Pattern: handoff (a swarm).  Run: python3 handoff.py [message]"""
import sys

from agent import Agent
from common import demo_client
from shop import get_order, search_policy

MESSAGE = "My order A123 arrived broken. Can I get my money back?"


# region swarm
def build_team(client, log=lambda *a: None):
    team = ["triage", "refunds", "delivery"]
    def others(name):
        return [n for n in team if n != name]
    return {
        "triage": Agent(client, "triage", "You greet the customer and pass them to the right team with hand_off: refunds for "
                        "damaged items and money back, delivery for shipping questions. Do not answer yourself.",
                        handoffs=others("triage"), log=log),
        "refunds": Agent(client, "refunds", "You handle refunds. Use search_policy, then answer the customer in two sentences.",
                         handoffs=others("refunds"), log=log, tools=[{
                             "name": "search_policy", "description": "Search the shop policy.",
                             "properties": {"query": {"type": "string"}}, "run": search_policy}]),
        "delivery": Agent(client, "delivery", "You handle delivery. Use get_order, then answer the customer in two sentences.",
                          handoffs=others("delivery"), log=log, tools=[{
                              "name": "get_order", "description": "Look up an order by its ID.",
                              "properties": {"order_id": {"type": "string"}}, "run": get_order}]),
    }


def run_swarm(agents, start, task, max_handoffs=3, log=lambda *a: None):
    """One conversation, passed between agents. The new agent continues with the same messages."""
    messages, name = [{"role": "user", "content": [{"text": task}]}], start
    for _ in range(max_handoffs + 1):
        answer, target = agents[name].step(messages)
        if target is None:
            return name, answer
        if target not in agents:
            return name, f"Unknown team {target}."
        log(f"handoff: {name} -> {target}")
        name = target
        messages[-1]["content"].append({"text": f"You are now the {name} agent. Follow your own instructions, "
                                                 "use your tools, and answer the customer directly."})
    return name, "Too many handoffs, stopping."                    # the cap stops agents passing it around forever
# endregion swarm


if __name__ == "__main__":
    client = demo_client()
    message = " ".join(sys.argv[1:]) or MESSAGE
    print("customer:", message, "\n")
    name, answer = run_swarm(build_team(client, log=print), "triage", message, log=print)
    print(f"\nanswered by: {name}\nreply: {answer}")
    print("model calls:", client.calls)
