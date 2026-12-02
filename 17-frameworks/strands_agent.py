"""The support agent in Strands Agents.  Run: python3 strands_agent.py"""
from strands import Agent, tool
from strands.models import BedrockModel

import shop


# region strands
@tool
def get_order(order_id: str) -> dict:
    """Look up an order by its ID."""
    return shop.get_order(order_id)


@tool
def check_refund_policy(topic: str) -> str:
    """Get the refund policy. Read only."""
    return shop.check_refund_policy(topic)


@tool
def issue_refund(order_id: str, amount: int) -> dict:
    """Refund an order, in rupees. Only after the order and the policy confirm it is allowed."""
    if input(f"Approve issue_refund {order_id}, {amount}? [y/N] ").strip().lower() != "y":
        return {"status": "error", "message": "A person did not approve this action."}
    return shop.issue_refund(order_id, amount)


def build_agent(model=None, **options):
    model = model or BedrockModel(model_id=shop.MODEL_ID, region_name=shop.REGION, temperature=0)
    return Agent(model=model, tools=[get_order, check_refund_policy, issue_refund], system_prompt=shop.SYSTEM, **options)
# endregion strands


if __name__ == "__main__":
    agent = build_agent()
    for line in shop.MESSAGES:
        print(f"\nAsha: {line}")
        agent(line)          # the reply streams to the terminal; the agent keeps the conversation
    print()
