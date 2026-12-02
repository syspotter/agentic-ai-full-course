"""Reflection: write, review, revise.  Run: python3 reflection.py"""
from common import ask_tool, demo_client, say

REQUEST = "Hi, my headphones from order A123 arrived broken and I fly on Friday. Can you help?"
ORDER_ID = "A123"


# region checks
def checks(draft, order_id):
    """Rules that need no model: plain code is free, fast and always right."""
    issues = []
    if order_id not in draft:
        issues.append(f"Missing the order ID {order_id}.")
    words = len(draft.split())
    if words > 60:
        issues.append(f"Too long: {words} words, the limit is 60.")
    return issues
# endregion checks


# region review
CRITERIA = """A good reply:
- mentions the order ID
- offers a replacement or a refund
- is at most 60 words
- makes no promise about an exact delivery date"""

REVIEW_TOOL = {"tools": [{"toolSpec": {
    "name": "review", "description": "Report whether the draft meets every criterion.",
    "inputSchema": {"json": {"type": "object", "properties": {
        "passed": {"type": "boolean"},
        "issues": {"type": "array", "items": {"type": "string"}}}, "required": ["passed", "issues"]}}}}],
    "toolChoice": {"tool": {"name": "review"}}}


def review(client, draft):
    """The reviewer has its own instruction, different from the writer's, and a list of criteria."""
    result = ask_tool(client, REVIEW_TOOL, "You review customer replies strictly against these criteria.\n" + CRITERIA, draft)
    return [] if result.get("passed") else [str(issue) for issue in result.get("issues", [])]
# endregion review


# region reflect
def reflect(client, request, order_id, max_rounds=3, log=lambda *args: None):
    """Write a draft, then review and revise it until it passes or the rounds run out."""
    draft = say(client, "Write a short, friendly reply to this customer.", f"{request}\nOrder ID: {order_id}")
    for round_number in range(1, max_rounds + 1):
        issues = checks(draft, order_id) + review(client, draft)          # code checks plus the model's review
        log(f"round {round_number}: {issues or 'passed'}")
        if not issues:
            return draft
        fixes = "\n".join(f"- {issue}" for issue in issues)
        draft = say(client, "Revise the reply to fix every issue. Keep it short and friendly. Return only the reply.",
                    f"Reply:\n{draft}\n\nIssues:\n{fixes}\n\nCriteria:\n{CRITERIA}")
    return draft                                                           # best effort after the last round
# endregion reflect


if __name__ == "__main__":
    client = demo_client()
    print("request:", REQUEST)
    final = reflect(client, REQUEST, ORDER_ID, log=print)
    print("\nfinal reply:\n" + final)
    print("\nchecks on the final reply:", checks(final, ORDER_ID) or "ok")
    print("model calls:", client.calls)
