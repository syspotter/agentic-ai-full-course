"""The support agent's tools as plain Python functions. Each framework wraps these in its own way."""
import os

MODEL_ID = os.environ.get("MODEL_ID", "global.anthropic.claude-haiku-5-5")
REGION = os.environ.get("AWS_REGION", "ap-south-1")

SYSTEM = ("You are a support agent for an online shop. Look up any order ID the customer mentions with get_order. "
          "Check the order and the refund policy before any refund, and refund only when both allow it. "
          "Answer only from tool results, and say plainly when something failed. Keep replies short.")

ORDERS = {"A123": {"item": "headphones", "amount": 1499, "status": "delivered 2 days ago"}}
REFUNDED = set()


def get_order(order_id: str) -> dict:
    """Look up an order by its ID."""
    order = ORDERS.get(order_id.strip().upper())
    if not order:
        raise LookupError(f"No order {order_id}. Ask the customer to check the ID, for example A123.")
    return order


def check_refund_policy(topic: str) -> str:
    """Get the refund policy. Read only."""
    return "Refunds within 30 days of delivery. The money arrives in 5 to 7 business days."


def issue_refund(order_id: str, amount: int) -> dict:
    """Refund an order, in rupees. Only after the order and the policy confirm it is allowed."""
    key = order_id.strip().upper()
    if key in REFUNDED:
        return {"message": f"Order {key} was already refunded."}
    REFUNDED.add(key)
    return {"refund_id": f"R-{key}-1", "amount": amount}


MESSAGES = ("Hi, I am Asha. My headphones, order A123, arrived broken. I would like a refund.",
            "Thanks. When will I get the money?",
            "Can you check the status of order Z999?")
