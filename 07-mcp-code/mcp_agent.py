"""Article 7: a Bedrock agent whose tools come from an MCP server. Same loop as lesson 5."""
import asyncio
import os
import sys

MODEL_ID = os.environ.get("MODEL_ID", "global.anthropic.claude-haiku-5-5")
SYSTEM = "You are a support agent for an online store. Use the tools to answer questions about orders."
HERE = os.path.dirname(os.path.abspath(__file__))


# region convert
def to_bedrock_tool(tool):
    """MCP tool -> Bedrock tool spec. Name, description and schema map across directly."""
    schema = {key: value for key, value in tool.input_schema.items()
              if key in ("type", "properties", "required")}       # some models reject other top-level keys
    return {"toolSpec": {"name": tool.name, "description": tool.description or "",
                         "inputSchema": {"json": schema}}}
# endregion convert


# region call
async def call_mcp_tool(mcp_client, call):
    """Run one Bedrock toolUse on the MCP server. Returns a Bedrock toolResult block."""
    try:
        result = await mcp_client.call_tool(call["name"], call["input"])
    except Exception as error:                                     # server gone, protocol error
        return {"toolResult": {"toolUseId": call["toolUseId"], "status": "error",
                               "content": [{"text": f"{type(error).__name__}: {error}"}]}}
    text = "\n".join(block.text for block in result.content if block.type == "text")   # text blocks only
    block = {"toolUseId": call["toolUseId"], "content": [{"text": text or "(no output)"}]}
    if result.is_error:
        block["status"] = "error"                                  # the server says it failed
    return {"toolResult": block}
# endregion call


# region loop
async def run_agent(bedrock, mcp_client, goal, model_id=MODEL_ID, max_steps=10, log=lambda *args: None):
    listed = await mcp_client.list_tools()                         # discover what the server offers
    tool_config = {"tools": [to_bedrock_tool(tool) for tool in listed.tools]}
    log("tools:", [tool.name for tool in listed.tools])
    messages = [{"role": "user", "content": [{"text": goal}]}]
    for step in range(1, max_steps + 1):
        response = await asyncio.to_thread(                        # boto3 is blocking
            bedrock.converse, modelId=model_id, system=[{"text": SYSTEM}], messages=messages,
            toolConfig=tool_config, inferenceConfig={"maxTokens": 1000, "temperature": 0})
        reply = response["output"]["message"]
        messages.append(reply)
        text = "".join(block["text"] for block in reply["content"] if "text" in block)
        if response["stopReason"] != "tool_use":
            if response["stopReason"] == "max_tokens":
                raise RuntimeError("answer was cut off")
            return {"text": text, "messages": messages, "steps": step}
        calls = [block["toolUse"] for block in reply["content"] if "toolUse" in block]
        for call in calls:
            log(f"act: {call['name']}({call['input']})")
        results = await asyncio.gather(*(call_mcp_tool(mcp_client, call) for call in calls))   # in parallel
        for block in results:
            log("observe:", block["toolResult"]["content"][0]["text"].replace("\n", " "))
        messages.append({"role": "user", "content": list(results)})
    raise RuntimeError(f"stopped after {max_steps} steps")
# endregion loop


if __name__ == "__main__":
    import boto3
    from mcp import Client, StdioServerParameters

    async def main():
        goal = sys.argv[1] if len(sys.argv) > 1 else "Where are my orders A123 and Z999?"
        bedrock = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "ap-south-1"))
        server = StdioServerParameters(command=sys.executable, args=[os.path.join(HERE, "orders_server.py")])
        async with Client(server) as mcp_client:                   # starts the server as a subprocess
            result = await run_agent(bedrock, mcp_client, goal, log=print)
        print("reply:", result["text"])

    asyncio.run(main())
