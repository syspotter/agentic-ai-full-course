"""The support agent's tools. In the cloud there is no terminal, so large refunds wait for a person."""
import os

MODEL_ID = os.environ.get("MODEL_ID", "global.anthropic.claude-haiku-5-5")
REGION = os.environ.get("AWS_REGION", "ap-south-1")
AUTO_REFUND_LIMIT = 2000        # rupees: above this, a person must approve

SYSTEM = ("You are a support agent for an online shop. Look up any order ID the customer mentions with get_order. "
          "Check the order and the refund policy before any refund, and refund only when both allow it. "
          "If a refund is pending approval, say that a person will review it. "
          "Answer only from tool results, and say plainly when something failed. Keep replies short.")

ORDERS = {"A123": {"item": "headphones", "amount": 1499, "status": "delivered 2 days ago"},
          "B456": {"item": "laptop", "amount": 54999, "status": "delivered 3 days ago"}}
REFUNDED, PENDING = set(), {}


def get_order(order_id: str) -> dict:
    """Look up an order by its ID."""
    order = ORDERS.get(order_id.strip().upper())
    if not order:
        raise LookupError(f"No order {order_id}. Ask the customer to check the ID, for example A123.")
    return order


def check_refund_policy(topic: str) -> str:
    """Get the refund policy. Read only."""
    return "Refunds within 30 days of delivery. The money arrives in 5 to 7 business days."


# region refund
def issue_refund(order_id: str, amount: int) -> dict:
    """Refund an order, in rupees. Only after the order and the policy confirm it is allowed."""
    key = order_id.strip().upper()
    if key in REFUNDED:
        return {"message": f"Order {key} was already refunded."}
    if amount > AUTO_REFUND_LIMIT:              # no human at a terminal in the cloud: queue it for review
        PENDING[key] = amount
        return {"status": "pending_approval", "message": "A person will review this refund."}
    REFUNDED.add(key)
    return {"refund_id": f"R-{key}-1", "amount": amount}
# endregion refund
