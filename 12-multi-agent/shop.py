"""The small shop our agents work for: two tools with local data."""
ORDERS = {"A123": "headphones, delivered 2 days ago", "B456": "phone case, shipped yesterday, arrives in 3 days"}
POLICY = [
    "Refunds: damaged items get a free replacement or a full refund within 30 days of delivery.",
    "Shipping: standard delivery takes 3 to 5 business days. Express delivery takes 1 to 2 days.",
    "Warranty: electronics have a 12 month warranty against defects.",
]


def get_order(order_id):
    return ORDERS.get(order_id.strip().upper(), f"No order found with ID {order_id}.")


def search_policy(query):
    words = {w.strip(".,?!").lower() for w in query.split() if len(w) > 3}
    hits = [line for line in POLICY if words & {w.strip(".,:").lower() for w in line.split()}]
    return "\n".join(hits) or "No policy found for that question."
