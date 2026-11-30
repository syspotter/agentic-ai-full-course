"""Runs the loop with scripted model replies (no AWS). The replies have the shape of Bedrock's."""
from agent import run_agent
from fakes import ScriptedBedrock, final_reply, tool_reply

print("--- goal: refund order A123")
client = ScriptedBedrock([
    tool_reply("t1", "get_order", {"order_id": "A123"}, text="I'll look up the order first."),
    tool_reply("t2", "check_policy", {"days_since_delivery": 5}, text="Delivered 5 days ago. Is a refund allowed?"),
    tool_reply("t3", "issue_refund", {"order_id": "A123"}),
    final_reply("Done, your order A123 has been refunded."),
])
result = run_agent(client, "Please refund my order A123", log=print)
print("reply:", result["text"])
print(f"{result['steps']} model calls, {len(result['messages'])} messages")

print("--- goal: refund order B999 (does not exist)")
client = ScriptedBedrock([
    tool_reply("t1", "get_order", {"order_id": "B999"}),
    final_reply("I could not find order B999. Please check the order ID."),
])
result = run_agent(client, "Please refund my order B999", log=print)
print("reply:", result["text"])
