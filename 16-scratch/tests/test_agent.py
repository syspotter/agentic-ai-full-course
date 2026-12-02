import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pytest
import agent as A


def reply(text=None, calls=(), usage=(10, 5)):
    content = [{"text": text}] if text else []
    content += [{"toolUse": {"toolUseId": f"id{i}", "name": n, "input": a}} for i, (n, a) in enumerate(calls)]
    return {"output": {"message": {"role": "assistant", "content": content}}, "stopReason": "tool_use" if calls else "end_turn",
            "usage": {"inputTokens": usage[0], "outputTokens": usage[1]}}


class Fake:
    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def converse(self, **kw):
        self.requests.append(json.loads(json.dumps(kw)))
        return self.replies.pop(0)


def make(replies, approve=lambda n, a: True, **kw):
    A.REFUNDED.clear()
    logs = []
    agent = A.Agent(Fake(replies), "sys", [A.get_order, A.check_refund_policy, A.issue_refund], approve=approve,
                    log=lambda e, **f: logs.append((e, f)), **kw)
    return agent, logs


def result_of(agent, index=-1):
    return json.loads(agent.messages[index]["content"][0]["toolResult"]["content"][0]["text"])


def test_decorator_builds_schema_from_hints_and_docstring():
    spec = A.issue_refund.spec["toolSpec"]
    assert spec["name"] == "issue_refund" and spec["description"].startswith("Refund an order")
    assert spec["inputSchema"]["json"]["properties"] == {"order_id": {"type": "string"}, "amount": {"type": "integer"}}
    assert spec["inputSchema"]["json"]["required"] == ["order_id", "amount"]
    assert A.issue_refund.risky and not A.get_order.risky


def test_decorator_maps_all_types():
    @A.tool()
    def t(a: str, b: int, c: float, d: bool):
        """x"""
    props = t.spec["toolSpec"]["inputSchema"]["json"]["properties"]
    assert [p["type"] for p in props.values()] == ["string", "integer", "number", "boolean"]


def test_request_shape_is_valid_for_bedrock():
    import boto3
    from botocore.validate import validate_parameters
    agent, _ = make([reply("hi")])
    agent.chat("hello")
    model = boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="a", aws_secret_access_key="b").meta.service_model
    validate_parameters(agent.client.requests[0], model.operation_model("Converse").input_shape)


def test_plain_answer_and_memory_across_turns():
    agent, _ = make([reply("Hello"), reply("5 to 7 days")])
    assert agent.chat("hi") == "Hello"
    assert agent.chat("when?") == "5 to 7 days"
    assert len(agent.client.requests[1]["messages"]) == 3        # the second call sees the first turn


def test_tool_loop_and_trace_id():
    agent, logs = make([reply(calls=[("get_order", {"order_id": "a123"})]), reply("It is delivered.")])
    assert agent.chat("where?") == "It is delivered."
    assert result_of(agent, -2)["status"] == "ok" and result_of(agent, -2)["result"]["item"] == "headphones"
    assert len({f["trace"] for e, f in logs if "trace" in f}) == 1
    assert [e for e, _ in logs] == ["model_call", "tool_call", "model_call"]


def test_missing_order_returns_error_to_model():
    agent, _ = make([reply(calls=[("get_order", {"order_id": "Z999"})]), reply("Not found.")])
    agent.chat("Z999?")
    out = result_of(agent, -2)
    assert out["status"] == "error" and out["type"] == "LookupError" and "Z999" in out["message"]


def test_unknown_tool_is_an_error():
    agent, _ = make([reply(calls=[("delete_everything", {})]), reply("sorry")])
    agent.chat("x")
    assert result_of(agent, -2)["type"] == "UnknownTool"


def test_risky_tool_needs_approval():
    asked = []
    agent, _ = make([reply(calls=[("issue_refund", {"order_id": "A123", "amount": 1499})]), reply("done")],
                    approve=lambda n, a: asked.append((n, a)) or False)
    agent.chat("refund")
    assert asked == [("issue_refund", {"order_id": "A123", "amount": 1499})]
    assert result_of(agent, -2)["type"] == "PermissionError" and not A.REFUNDED


def test_approved_refund_runs_once():
    agent, _ = make([reply(calls=[("issue_refund", {"order_id": "A123", "amount": 1499})]),
                     reply(calls=[("issue_refund", {"order_id": "A123", "amount": 1499})]), reply("done")])
    agent.chat("refund")
    assert result_of(agent, -4)["result"]["refund_id"] == "R-A123-1"
    assert "already refunded" in result_of(agent, -2)["result"]


def test_safe_tools_need_no_approval():
    agent, _ = make([reply(calls=[("check_refund_policy", {"topic": "x"})]), reply("ok")], approve=lambda n, a: pytest.fail("asked"))
    agent.chat("policy?")


def test_parallel_calls_all_answered_in_one_message():
    agent, _ = make([reply(calls=[("get_order", {"order_id": "A123"}), ("check_refund_policy", {"topic": "x"})]), reply("ok")])
    agent.chat("both")
    ids = [b["toolResult"]["toolUseId"] for b in agent.messages[-2]["content"]]
    assert ids == ["id0", "id1"]


def test_step_limit_returns_safe_message():
    loop = [reply(calls=[("get_order", {"order_id": "A123"})]) for _ in range(5)]
    agent, logs = make(loop, max_steps=3)
    assert "person will follow up" in agent.chat("x")
    assert logs[-1][0] == "step_limit" and len(agent.client.requests) == 3


def test_no_compaction_under_budget():
    agent, logs = make([reply("a"), reply("b")], token_budget=100)
    agent.chat("one"); agent.chat("two")
    assert "compacted" not in [e for e, _ in logs] and len(agent.messages) == 4


def test_compaction_keeps_latest_turn_and_tool_pairs():
    agent, logs = make([reply("first answer", usage=(50, 5)),
                        reply(calls=[("get_order", {"order_id": "A123"})], usage=(60, 5)),
                        reply("It is delivered.", usage=(9000, 5)), reply("SUMMARY TEXT")], token_budget=100)
    agent.chat("hello"); agent.chat("order?")
    assert [e for e, _ in logs][-1] == "compacted"
    assert agent.messages[0]["role"] == "user" and agent.messages[0]["content"][0]["text"].endswith("SUMMARY TEXT")
    assert agent.messages[0]["content"][1]["text"] == "order?"
    kinds = [list(b)[0] for m in agent.messages[1:] for b in m["content"]]
    assert kinds == ["toolUse", "toolResult", "text"]                      # the pair stays together
    roles = [m["role"] for m in agent.messages]
    assert all(a != b for a, b in zip(roles, roles[1:]))


def test_first_turn_is_not_compacted():
    agent, logs = make([reply("a", usage=(9000, 5))], token_budget=100)
    agent.chat("one")
    assert len(agent.messages) == 2


@pytest.mark.skipif(os.environ.get("RUN_LIVE") != "1", reason="live")
def test_live_unknown_order():
    import boto3
    agent = A.Agent(boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "ap-south-1")), A.SYSTEM,
                    [A.get_order, A.check_refund_policy, A.issue_refund], approve=lambda n, a: False)
    assert "Z999" in agent.chat("Where is order Z999?")
