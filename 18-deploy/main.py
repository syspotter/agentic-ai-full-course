"""The support agent as an AgentCore Runtime app.  Local: python3 main.py   Deploy: copy to app/agent/main.py"""
import re

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from strands import Agent, tool
from strands.models import BedrockModel

import shop

# region app
app = BedrockAgentCoreApp()
AGENTS = {}                                     # session ID -> agent: each session keeps its own conversation


def build_agent():
    tools = [tool(shop.get_order), tool(shop.check_refund_policy), tool(shop.issue_refund)]
    model = BedrockModel(model_id=shop.MODEL_ID, region_name=shop.REGION, temperature=0)
    return Agent(model=model, tools=tools, system_prompt=shop.SYSTEM, callback_handler=None)


@app.entrypoint
def invoke(payload, context=None):
    """AgentCore calls this for every request with the JSON payload."""
    session = getattr(context, "session_id", None) or "local"
    if session not in AGENTS:
        AGENTS[session] = build_agent()
    reply = str(AGENTS[session](payload.get("prompt", "")))
    return {"response": re.sub(r"<thinking>.*?</thinking>", "", reply, flags=re.S).strip()}   # some models print notes
# endregion app


if __name__ == "__main__":
    app.run()            # serves POST /invocations and GET /ping on port 8080