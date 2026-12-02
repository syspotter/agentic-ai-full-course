"""The support agent in LangGraph (through LangChain's create_agent).  Run: python3 langgraph_agent.py"""
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware, ToolErrorMiddleware
from langchain_aws import ChatBedrockConverse
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import shop


# region langgraph
def build_agent(model=None):
    model = model or ChatBedrockConverse(model_id=shop.MODEL_ID, region_name=shop.REGION, temperature=0)
    return create_agent(
        model,
        [tool(shop.get_order), tool(shop.check_refund_policy), tool(shop.issue_refund)],
        system_prompt=shop.SYSTEM,
        checkpointer=InMemorySaver(),                                        # state saved after every step
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"issue_refund": True}),       # pause before this tool
                    ToolErrorMiddleware(lambda error, request: f"{type(error).__name__}: {error}")])  # errors go to the model


def chat(agent, text, thread_id="asha", approve=lambda request: input(f"Approve {request}? [y/N] ").strip().lower() == "y"):
    """Send a message. If the graph pauses for approval, ask, then resume it from its saved state."""
    config = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
    while result.get("__interrupt__"):
        requests = result["__interrupt__"][0].value["action_requests"]
        decisions = [{"type": "approve"} if approve(f"{r['name']} {r['args']}")
                     else {"type": "reject", "message": "A person did not approve this action."} for r in requests]
        result = agent.invoke(Command(resume={"decisions": decisions}), config)
    return result["messages"][-1].text
# endregion langgraph


if __name__ == "__main__":
    agent = build_agent()
    for line in shop.MESSAGES:
        print(f"\nAsha: {line}")
        print("Agent:", chat(agent, line))
