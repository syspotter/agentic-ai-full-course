"""Pattern 2: routing.  Run: python3 routing.py [your message]"""
from common import ask_tool, demo_client, demo_message, say


# region route
ROUTE_TOOL = {"tools": [{"toolSpec": {
    "name": "route", "description": "Choose the team that should handle this message.",
    "inputSchema": {"json": {"type": "object", "properties": {
        "team": {"type": "string", "enum": ["refunds", "delivery", "other"]}}, "required": ["team"]}}}}],
    "toolChoice": {"tool": {"name": "route"}}}

HANDLERS = {
    "refunds": "You handle refunds. Policy: damaged items get a free replacement or a full refund within 30 days of delivery.",
    "delivery": "You handle delivery questions. Standard delivery takes 3 to 5 business days.",
    "other": "You handle general questions. If you are not sure, say so and offer to pass it to a person.",
}


def route(client, message):
    """Routing: classify once, with a forced tool and an enum so the answer is always one of three teams."""
    team = ask_tool(client, ROUTE_TOOL, "Choose the team for this customer message.", message).get("team")
    return team if team in HANDLERS else "other"


def handle(client, message):
    team = route(client, message)
    return team, say(client, HANDLERS[team] + " Reply in two sentences.", message)
# endregion route


if __name__ == "__main__":
    import sys
    client, message = demo_client(), demo_message(sys.argv)
    print("message:", message)
    team, reply = handle(client, message)
    print("team:", team)
    print("reply:", reply)
    print("model calls:", client.calls)
