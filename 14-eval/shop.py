"""The shop's two tools, with local data."""
ORDERS = {"A123": "headphones, delivered 2 days ago", "B456": "phone case, shipped yesterday, arrives in 3 days"}


def get_order(order_id):
    return ORDERS.get(order_id.strip().upper(), f"No order found with ID {order_id}.")


def check_refund_policy(question=""):
    return "Damaged items get a free replacement or a full refund within 30 days of delivery."
