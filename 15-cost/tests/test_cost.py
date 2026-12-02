import os, sys, types
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pytest
from botocore.exceptions import ClientError, ReadTimeoutError

import caching, cost, reliability, routing, streaming


def err(code):
    return ClientError({"Error": {"Code": code, "Message": "x"}}, "Converse")


class Fake:
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), []

    def converse(self, **kw):
        self.calls.append(kw)
        o = self.outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o

    def converse_stream(self, **kw):
        self.calls.append(kw)
        return {"stream": iter([{"messageStart": {}}, {"contentBlockDelta": {"delta": {"text": "Hi"}}},
                                {"contentBlockDelta": {"delta": {"text": " there"}}}, {"metadata": {}}])}


def ok(text="done", usage=None):
    return {"output": {"message": {"content": [{"text": text}]}}, "usage": usage or {"inputTokens": 5, "outputTokens": 2},
            "metrics": {"latencyMs": 10}}


def test_total_input_adds_cache_fields():
    assert cost.total_input({"inputTokens": 14, "cacheReadInputTokens": 1500, "cacheWriteInputTokens": 0}) == 1514


def test_cost_of_uses_prices():
    usages = [{"inputTokens": 1_000_000, "outputTokens": 0}, {"inputTokens": 0, "outputTokens": 1_000_000, "cacheReadInputTokens": 1_000_000}]
    assert cost.cost_of(usages, {"input": 1, "output": 5, "cache_read": 0.1, "cache_write": 1.25}) == pytest.approx(6.1)


def test_cache_point_default_has_no_ttl(monkeypatch):
    monkeypatch.delenv("CACHE_TTL", raising=False)
    assert caching.cache_point() == {"cachePoint": {"type": "default"}}


def test_cache_point_ttl_from_env(monkeypatch):
    monkeypatch.setenv("CACHE_TTL", "1h")
    assert caching.cache_point()["cachePoint"]["ttl"] == "1h"


def test_guide_is_long_enough_and_request_valid(monkeypatch):
    from botocore.validate import validate_parameters
    import boto3
    monkeypatch.delenv("CACHE_TTL", raising=False)
    assert len(caching.GUIDE.split()) > 800
    fake = Fake([ok(usage={"inputTokens": 12, "outputTokens": 3, "cacheReadInputTokens": 1400, "cacheWriteInputTokens": 0})])
    usage, latency = caching.ask_cached(fake, "hi", "m")
    kw = fake.calls[0]
    assert kw["system"][1] == {"cachePoint": {"type": "default"}} and kw["system"][0]["text"] == caching.GUIDE
    model = boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="a", aws_secret_access_key="b").meta.service_model
    validate_parameters(kw, model.operation_model("Converse").input_shape)
    assert usage["cacheReadInputTokens"] == 1400 and latency == 10


def test_pick_model_routes_by_kind():
    assert routing.pick_model("classify", "S", "B") == "S"
    assert routing.pick_model("reason", "S", "B") == "B"
    assert routing.pick_model("unknown", "S", "B") == "B"


def test_with_tier_shape_is_valid():
    from botocore.validate import validate_parameters
    import boto3
    req = routing.with_tier({"modelId": "m", "messages": [{"role": "user", "content": [{"text": "x"}]}]}, "flex")
    model = boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="a", aws_secret_access_key="b").meta.service_model
    validate_parameters(req, model.operation_model("Converse").input_shape)


def test_run_task_uses_picked_model(monkeypatch):
    fake = Fake([ok("billing")])
    monkeypatch.setattr(routing, "SMALL", "S"); monkeypatch.setattr(routing, "BIG", "B")
    monkeypatch.setattr(routing, "pick_model", lambda k, small="S", big="B": small if k == "classify" else big)
    model_id, reply, usage = routing.run_task(fake, "classify", "x")
    assert (model_id, reply) == ("S", "billing")


def test_fallback_on_throttle():
    fake = Fake([err("ThrottlingException"), ok("from small")])
    text, used = reliability.ask_with_fallback(fake, "q", "big", "small")
    assert (text, used) == ("from small", "small")


def test_no_fallback_on_bad_request():
    fake = Fake([err("ValidationException")])
    with pytest.raises(ClientError):
        reliability.ask_with_fallback(fake, "q", "big", "small")
    assert len(fake.calls) == 1


def test_fallback_on_timeout():
    fake = Fake([ReadTimeoutError(endpoint_url="u"), ok("ok")])
    assert reliability.ask_with_fallback(fake, "q", "big", "small")[1] == "small"


def test_both_fail_raises():
    fake = Fake([err("ThrottlingException"), err("ThrottlingException")])
    with pytest.raises(ClientError):
        reliability.ask_with_fallback(fake, "q", "big", "small")


def test_client_config():
    c = reliability.make_client("us-east-1")
    r = c.meta.config.retries
    assert r["mode"] == "adaptive" and r["total_max_attempts"] == 4
    assert c.meta.config.read_timeout == 30 and c.meta.config.connect_timeout == 3


def test_stream_reply_measures_first_token():
    seen = []
    text, first, total = streaming.stream_reply(Fake([]), "q", on_text=seen.append, model_id="m")
    assert text == "Hi there" and seen == ["Hi", " there"] and 0 <= first <= total


@pytest.mark.skipif(os.environ.get("RUN_LIVE") != "1", reason="live")
def test_live_cache_fields_present():
    usage, _ = caching.ask_cached(reliability.make_client(), "How long do card refunds take?")
    assert "inputTokens" in usage
