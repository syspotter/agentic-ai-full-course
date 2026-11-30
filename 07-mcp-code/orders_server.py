"""An MCP server for orders. Any MCP client can use it."""
import re
from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

# region server
mcp = MCPServer("orders")

ORDERS = {
    "A123": {"item": "headphones", "status": "delivered", "days_since_delivery": 5},
    "B456": {"item": "speaker", "status": "delivered", "days_since_delivery": 60},
}


OrderId = Annotated[str, Field(description="Order ID: one capital letter and three digits, for example A123")]


@mcp.tool()
def get_order(order_id: OrderId) -> dict:
    """Look up one order by its ID. Use this whenever the customer mentions an order.
    Returns the item, the status and the days since delivery. Does not change anything."""
    if not re.fullmatch(r"[A-Z]\d{3}", order_id):
        raise ToolError(f"invalid order ID '{order_id}'. Order IDs look like A123.")
    if order_id not in ORDERS:
        raise ToolError(f"order {order_id} not found. Ask the customer to check the ID.")
    return ORDERS[order_id]


if __name__ == "__main__":
    import sys
    if "--http" in sys.argv:
        mcp.run(transport="streamable-http", host="127.0.0.1", port=8000)   # remote: serves at /mcp
    else:
        mcp.run()                                                           # standard I/O by default
# endregion server
