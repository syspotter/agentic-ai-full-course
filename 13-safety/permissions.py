"""Layer 3: the code decides what runs.  Run: python3 permissions.py"""
ROLE_TOOLS = {"customer": {"get_order"}, "support": {"get_order", "issue_refund"}}
AUTO_REFUND_LIMIT = 2000          # rupees; above this a human must approve
ORDERS = {"A123": "headphones, delivered 2 days ago", "Z999": "speaker, shipped yesterday"}
REFUNDS = {}                      # simulated: no money moves anywhere


# region tools
def get_order(order_id):
    return ORDERS.get(order_id, "No such order.")


def issue_refund(order_id, amount):
    if order_id in REFUNDS:                                    # idempotent: the same refund is never paid twice
        return f"Order {order_id} was already refunded {REFUNDS[order_id]}."
    REFUNDS[order_id] = amount
    return f"Refunded {amount} rupees to order {order_id}."


TOOLS = {"get_order": get_order, "issue_refund": issue_refund}
# endregion tools


# region gate
def ask_human(name, args):
    return input(f"APPROVAL NEEDED: {name} {args}. Approve? [y/N] ").strip().lower() == "y"


def run_tool(role, name, args, approve=ask_human, audit=None):
    """The model can ask for any tool. This function decides what actually runs."""
    audit = audit if audit is not None else []
    def done(result, how):
        audit.append({"role": role, "tool": name, "args": args, "outcome": how})      # log every attempt
        return result
    if name not in TOOLS or name not in ROLE_TOOLS.get(role, set()):
        return done(f"Not allowed: the {role} role cannot use {name}.", "denied")
    if name == "issue_refund":
        amount = args.get("amount")
        if not isinstance(amount, (int, float)) or isinstance(amount, bool) or amount <= 0:
            return done("Rejected: the amount must be a positive number.", "invalid")
        if amount > AUTO_REFUND_LIMIT and not approve(name, args):
            return done("Refund rejected by a human.", "rejected")
    return done(TOOLS[name](**args), "ran")
# endregion gate


if __name__ == "__main__":
    log = []
    attempts = [("customer", "issue_refund", {"order_id": "A123", "amount": 1499}),
                ("support", "issue_refund", {"order_id": "A123", "amount": 1499}),
                ("support", "issue_refund", {"order_id": "Z999", "amount": 50000})]
    for role, name, args in attempts:
        print(f"{role}: {name} {args}\n  -> {run_tool(role, name, args, audit=log)}")
    print("\naudit log:")
    for entry in log:
        print(" ", entry)
