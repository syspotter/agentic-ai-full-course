"""These tests start the REAL orders MCP server and talk to it with the real MCP client. No AWS needed.
The live tests also call Bedrock:
    RUN_LIVE=1 python3 -m unittest discover -s tests -v
(Needs your Bedrock key or login, and costs a few cents.)"""
import asyncio, os, re, subprocess, sys, time, unittest

import boto3
from botocore.validate import validate_parameters
from mcp import Client, StdioServerParameters

HERE = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, HERE)
from mcp_agent import call_mcp_tool, run_agent, to_bedrock_tool

SERVER = os.path.join(HERE, "orders_server.py")
LIVE = os.environ.get("RUN_LIVE") == "1"


def use(tool_id, name, arguments):
    return {"toolUseId": tool_id, "name": name, "input": arguments}


def orders_client():
    """A real MCP client connected to a freshly started orders server (standard I/O)."""
    return Client(StdioServerParameters(command=sys.executable, args=[SERVER]))


def with_client(test):
    """Open the client inside the test's own task (the client must be opened and closed in one task)."""
    async def wrapper(self):
        async with orders_client() as client:
            await test(self, client)
    wrapper.__name__ = test.__name__
    return wrapper


class ServerTests(unittest.IsolatedAsyncioTestCase):
    @with_client
    async def test_server_offers_one_tool_built_from_the_function(self, client):
        tools = (await client.list_tools()).tools
        self.assertEqual([t.name for t in tools], ["get_order"])
        self.assertIn("Does not change anything", tools[0].description)             # docstring -> description
        self.assertEqual(tools[0].input_schema["required"], ["order_id"])           # type hints -> schema
        self.assertEqual(tools[0].input_schema["properties"]["order_id"]["type"], "string")

    @with_client
    async def test_success_and_tool_errors(self, client):
        ok = await client.call_tool("get_order", {"order_id": "A123"})
        self.assertFalse(ok.is_error)
        self.assertIn("headphones", ok.content[0].text)
        for order_id, hint in [("Z999", "not found"), ("999", "Order IDs look like A123")]:
            bad = await client.call_tool("get_order", {"order_id": order_id})
            self.assertTrue(bad.is_error)
            self.assertIn(hint, bad.content[0].text)

    @with_client
    async def test_bridge_maps_results_to_bedrock_blocks(self, client):
        ok = await call_mcp_tool(client, use("t1", "get_order", {"order_id": "A123"}))
        self.assertEqual(ok["toolResult"]["toolUseId"], "t1")
        self.assertNotIn("status", ok["toolResult"])
        self.assertIn("headphones", ok["toolResult"]["content"][0]["text"])
        bad = await call_mcp_tool(client, use("t2", "get_order", {"order_id": "Z999"}))
        self.assertEqual(bad["toolResult"]["status"], "error")
        self.assertIn("not found", bad["toolResult"]["content"][0]["text"])

    @with_client
    async def test_unknown_tool_and_bad_arguments_become_error_results(self, client):
        for call in (use("t3", "delete_db", {}), use("t4", "get_order", {"wrong": 1})):
            result = await call_mcp_tool(client, call)
            self.assertEqual(result["toolResult"]["status"], "error")
            self.assertEqual(result["toolResult"]["toolUseId"], call["toolUseId"])

    @with_client
    async def test_parallel_calls_keep_their_ids(self, client):
        calls = [use(f"id{i}", "get_order", {"order_id": o}) for i, o in enumerate(["A123", "B456", "Z999"])]
        results = await asyncio.gather(*(call_mcp_tool(client, c) for c in calls))
        self.assertEqual([r["toolResult"]["toolUseId"] for r in results], ["id0", "id1", "id2"])
        self.assertEqual([("status" in r["toolResult"]) for r in results], [False, False, True])

    @with_client
    async def test_converted_tool_matches_the_real_converse_api_shape(self, client):
        tool = (await client.list_tools()).tools[0]
        spec = to_bedrock_tool(tool)
        schema = spec["toolSpec"]["inputSchema"]["json"]
        self.assertEqual(set(schema), {"type", "properties", "required"})           # extra top-level keys dropped
        self.assertRegex(spec["toolSpec"]["name"], r"^[a-zA-Z0-9_-]{1,64}$")
        client = boto3.client("bedrock-runtime", region_name="ap-south-1",
                              aws_access_key_id="t", aws_secret_access_key="t")
        validate_parameters({"modelId": "m", "toolConfig": {"tools": [spec]},
                             "messages": [{"role": "user", "content": [{"text": "hi"}]}]},
                            client.meta.service_model.operation_model("Converse").input_shape)


class HttpTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_same_server_over_streamable_http(self):
        process = subprocess.Popen([sys.executable, SERVER, "--http"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(50):                                   # wait for the server to start
                try:
                    async with Client("http://127.0.0.1:8000/mcp") as client:
                        result = await client.call_tool("get_order", {"order_id": "A123"})
                        self.assertIn("headphones", result.content[0].text)
                        return
                except Exception:
                    time.sleep(0.2)
            self.fail("HTTP server did not start")
        finally:
            process.terminate()
            process.wait(timeout=10)


@unittest.skipUnless(LIVE, "set RUN_LIVE=1 to call Bedrock")
class LiveBedrockTests(unittest.IsolatedAsyncioTestCase):
    async def test_agent_uses_the_mcp_server(self):
        bedrock = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "ap-south-1"))
        params = StdioServerParameters(command=sys.executable, args=[SERVER])
        async with Client(params) as mcp_client:
            result = await run_agent(bedrock, mcp_client, "Where are my orders A123 and Z999?")
        calls = [b["toolUse"]["name"] for m in result["messages"] if m["role"] == "assistant"
                 for b in m["content"] if "toolUse" in b]
        self.assertEqual(calls, ["get_order", "get_order"])
        self.assertIn("headphones", result["text"].lower())


if __name__ == "__main__":
    unittest.main()
