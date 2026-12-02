"""Talk to the orders MCP server directly, with no model: list its tools and call one."""
import asyncio
import json
import os
import sys

from mcp import Client, StdioServerParameters


# region inspect
async def main():
    here = os.path.dirname(os.path.abspath(__file__))
    server = StdioServerParameters(command=sys.executable, args=[os.path.join(here, "orders_server.py")])
    async with Client(server) as client:
        for tool in (await client.list_tools()).tools:
            print("tool:", tool.name)
            print("description:", " ".join(tool.description.split()))
            print("schema:", json.dumps(tool.input_schema))
        for order_id in ("A123", "Z999"):
            result = await client.call_tool("get_order", {"order_id": order_id})
            print(f"get_order({order_id}) is_error={result.is_error}:", " ".join(result.content[0].text.split()))
# endregion inspect


asyncio.run(main())
