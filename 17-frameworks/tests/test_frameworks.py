import asyncio, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pytest

import shop


def setup_function(_):
    shop.REFUNDED.clear()


# ---- the plain tools ----
def test_get_order_found_and_missing():
    assert shop.get_order(" a123 ")["item"] == "headphones"
    with pytest.raises(LookupError, match="Z999"):
        shop.get_order("Z999")


def test_refund_is_idempotent():
    assert shop.issue_refund("A123", 1499)["refund_id"] == "R-A123-1"
    assert "already refunded" in shop.issue_refund("A123", 1499)["message"]


# ---- Strands ----
strands = pytest.importorskip("strands")
from strands.models import Model
import strands_agent


class FakeStrandsModel(Model):
    """Replays scripted replies: a string is an answer, a (name, input) tuple is a tool call."""

    def __init__(self, script):
        self.script, self.requests = list(script), []

    def update_config(self, **kw): pass
    def get_config(self): return {}
    async def structured_output(self, *a, **kw):
        raise NotImplementedError
        yield

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kw):
        self.requests.append({"messages": list(messages), "tools": [s["name"] for s in tool_specs or []], "system": system_prompt})
        step = self.script.pop(0)
        yield {"messageStart": {"role": "assistant"}}
        if isinstance(step, str):
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": step}}}
            yield {"contentBlockStop": {}}
            stop = "end_turn"
        else:
            name, args = step
            yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "t1", "name": name}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": __import__("json").dumps(args)}}}}
            yield {"contentBlockStop": {}}
            stop = "tool_use"
        yield {"messageStop": {"stopReason": stop}}
        yield {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}, "metrics": {"latencyMs": 1}}}


def test_strands_tool_specs_come_from_hints_and_docstrings():
    spec = strands_agent.issue_refund.tool_spec
    assert spec["name"] == "issue_refund" and spec["description"].startswith("Refund an order")
    schema = spec["inputSchema"]["json"]
    assert schema["properties"]["amount"]["type"] == "integer" and set(schema["required"]) == {"order_id", "amount"}


def test_strands_loop_memory_and_approval(monkeypatch):
    model = FakeStrandsModel([("get_order", {"order_id": "A123"}), ("issue_refund", {"order_id": "A123", "amount": 1499}),
                              "Refunded.", "In 5 to 7 days."])
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    agent = strands_agent.build_agent(model, callback_handler=None)
    agent("Refund A123")
    assert "A123" in shop.REFUNDED
    agent("When?")
    assert model.requests[0]["tools"] == ["get_order", "check_refund_policy", "issue_refund"]
    assert model.requests[0]["system"] == shop.SYSTEM
    assert len(model.requests[-1]["messages"]) > 5                      # the follow-up sees the first request


def test_strands_rejection_means_no_refund(monkeypatch):
    model = FakeStrandsModel([("issue_refund", {"order_id": "A123", "amount": 1499}), "Not approved."])
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    agent = strands_agent.build_agent(model, callback_handler=None)
    agent("Refund A123")
    assert not shop.REFUNDED


# ---- LangGraph ----
pytest.importorskip("langgraph")
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
import langgraph_agent


class FakeChatModel(BaseChatModel):
    script: list
    seen: list = []

    @property
    def _llm_type(self): return "fake"

    def bind_tools(self, tools, **kw): return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        self.seen.append(len(messages))
        step = self.script.pop(0)
        message = AIMessage(content=step) if isinstance(step, str) else AIMessage(
            content="", tool_calls=[{"name": step[0], "args": step[1], "id": f"c{len(self.seen)}", "type": "tool_call"}])
        return ChatResult(generations=[ChatGeneration(message=message)])


def lg_agent(script):
    return langgraph_agent.build_agent(FakeChatModel(script=script, seen=[]))


def test_langgraph_pauses_for_approval_then_resumes():
    agent = lg_agent([("get_order", {"order_id": "A123"}), ("issue_refund", {"order_id": "A123", "amount": 1499}), "Refunded."])
    asked = []
    answer = langgraph_agent.chat(agent, "Refund A123", approve=lambda r: asked.append(r) or True)
    assert answer == "Refunded." and "A123" in shop.REFUNDED
    assert len(asked) == 1 and asked[0].startswith("issue_refund") and "1499" in asked[0]


def test_langgraph_rejection_runs_no_refund():
    agent = lg_agent([("issue_refund", {"order_id": "A123", "amount": 1499}), "Not approved."])
    assert langgraph_agent.chat(agent, "Refund A123", approve=lambda r: False) == "Not approved."
    assert not shop.REFUNDED


def test_langgraph_safe_tools_need_no_approval():
    agent = lg_agent([("get_order", {"order_id": "A123"}), "Delivered."])
    assert langgraph_agent.chat(agent, "Where is A123?", approve=lambda r: pytest.fail("asked")) == "Delivered."


def test_langgraph_tool_error_reaches_the_model():
    agent = lg_agent([("get_order", {"order_id": "Z999"}), "No such order."])
    assert langgraph_agent.chat(agent, "Z999?") == "No such order."
    tool_messages = [m for m in agent.get_state({"configurable": {"thread_id": "asha"}}).values["messages"] if m.type == "tool"]
    assert "Z999" in tool_messages[0].content


def test_langgraph_threads_keep_separate_memory():
    agent = lg_agent(["Hi Asha", "Hi Ravi", "Hello again"])
    langgraph_agent.chat(agent, "I am Asha", thread_id="a")
    langgraph_agent.chat(agent, "I am Ravi", thread_id="b")
    langgraph_agent.chat(agent, "Hi again", thread_id="a")
    assert agent.get_state({"configurable": {"thread_id": "a"}}).values["messages"][0].content == "I am Asha"
    assert len(agent.get_state({"configurable": {"thread_id": "a"}}).values["messages"]) == 4
    assert len(agent.get_state({"configurable": {"thread_id": "b"}}).values["messages"]) == 2
