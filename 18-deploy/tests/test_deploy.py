import io, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pytest
pytest.importorskip("bedrock_agentcore")
pytest.importorskip("strands")
from starlette.testclient import TestClient
from strands import Agent
from strands.models import Model

import client as C
import main, shop

SESSION = "X-Amzn-Bedrock-AgentCore-Runtime-Session-Id"


class FakeModel(Model):
    def __init__(self, script): self.script, self.requests = list(script), []
    def update_config(self, **kw): pass
    def get_config(self): return {}
    async def structured_output(self, *a, **kw):
        raise NotImplementedError
        yield

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kw):
        self.requests.append(len(messages))
        step = self.script.pop(0)
        yield {"messageStart": {"role": "assistant"}}
        if isinstance(step, str):
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": step}}}
            yield {"contentBlockStop": {}}
            stop = "end_turn"
        else:
            yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "t1", "name": step[0]}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(step[1])}}}}
            yield {"contentBlockStop": {}}
            stop = "tool_use"
        yield {"messageStop": {"stopReason": stop}}
        yield {"metadata": {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}, "metrics": {"latencyMs": 1}}}


@pytest.fixture(autouse=True)
def clean():
    main.AGENTS.clear(); shop.REFUNDED.clear(); shop.PENDING.clear()
    yield


def use_models(monkeypatch, scripts):
    """Each new session gets the next scripted model."""
    models = [FakeModel(s) for s in scripts]
    def build():
        return Agent(model=models.pop(0), tools=[main.tool(shop.get_order), main.tool(shop.check_refund_policy),
                                                  main.tool(shop.issue_refund)], system_prompt=shop.SYSTEM, callback_handler=None)
    monkeypatch.setattr(main, "build_agent", build)


def post(web, prompt, session):
    return web.post("/invocations", json={"prompt": prompt}, headers={SESSION: session})


# ---- the refund rule ----
def test_small_refund_is_issued():
    assert shop.issue_refund("A123", 1499)["refund_id"] == "R-A123-1"


def test_large_refund_waits_for_a_person():
    result = shop.issue_refund("B456", 54999)
    assert result["status"] == "pending_approval" and shop.PENDING == {"B456": 54999} and not shop.REFUNDED


def test_limit_is_inclusive():
    assert "refund_id" in shop.issue_refund("A123", shop.AUTO_REFUND_LIMIT)


# ---- the AgentCore contract ----
def test_ping_is_healthy():
    with TestClient(main.app) as web:
        response = web.get("/ping")
    assert response.status_code == 200 and response.json()["status"] == "Healthy"


def test_invocations_runs_the_agent_and_returns_json(monkeypatch):
    use_models(monkeypatch, [[("get_order", {"order_id": "A123"}), ("issue_refund", {"order_id": "A123", "amount": 1499}), "Refunded."]])
    with TestClient(main.app) as web:
        response = post(web, "Refund A123", "s" * 33)
    assert response.status_code == 200 and response.json() == {"response": "Refunded."} and "A123" in shop.REFUNDED


def test_same_session_remembers_and_other_session_does_not(monkeypatch):
    use_models(monkeypatch, [["Hello Asha", "You are Asha"], ["Hello Ravi"]])
    with TestClient(main.app) as web:
        post(web, "I am Asha", "a" * 33)
        post(web, "I am Ravi", "b" * 33)
        post(web, "Who am I?", "a" * 33)
    assert sorted(main.AGENTS) == ["a" * 33, "b" * 33]
    assert len(main.AGENTS["a" * 33].messages) == 4 and len(main.AGENTS["b" * 33].messages) == 2


def test_missing_session_header_uses_local_session(monkeypatch):
    use_models(monkeypatch, [["Hi"]])
    with TestClient(main.app) as web:
        web.post("/invocations", json={"prompt": "hello"})
    assert list(main.AGENTS) == ["local"]


# ---- the client ----
def test_session_ids_are_long_enough_and_unique():
    ids = {C.new_session_id() for _ in range(5)}
    assert len(ids) == 5 and all(len(i) >= 33 for i in ids)


class FakeRuntime:
    def __init__(self): self.calls = []
    def invoke_agent_runtime(self, **kw):
        self.calls.append(kw)
        return {"response": io.BytesIO(json.dumps({"response": "Hi Asha"}).encode())}


def test_ask_builds_a_valid_request_and_parses_the_reply():
    import boto3
    from botocore.validate import validate_parameters
    fake = FakeRuntime()
    session = C.new_session_id()
    assert C.ask(fake, "arn:aws:bedrock-agentcore:ap-south-1:123456789012:runtime/support-abc", session, "hi") == "Hi Asha"
    kw = fake.calls[0]
    assert json.loads(kw["payload"]) == {"prompt": "hi"} and kw["runtimeSessionId"] == session
    model = boto3.client("bedrock-agentcore", region_name="us-east-1", aws_access_key_id="a", aws_secret_access_key="b").meta.service_model
    validate_parameters(kw, model.operation_model("InvokeAgentRuntime").input_shape)
