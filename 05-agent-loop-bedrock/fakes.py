"""A scripted stand-in for Bedrock. Every scripted response and every request is checked against
the REAL Converse API model by botocore's Stubber, so wrong field names fail."""
import copy
import boto3
from botocore.stub import Stubber


def tool_reply(tool_id, name, arguments, text=None, i=100, o=20, extra=()):
    content = ([{"text": text}] if text else []) + [{"toolUse": {"toolUseId": tool_id, "name": name, "input": arguments}}]
    for extra_id, extra_name, extra_args in extra:
        content.append({"toolUse": {"toolUseId": extra_id, "name": extra_name, "input": extra_args}})
    return _reply(content, "tool_use", i, o)


def final_reply(text, i=100, o=20, stop="end_turn"):
    return _reply([{"text": text}], stop, i, o)


def _reply(content, stop, i, o):
    return {"output": {"message": {"role": "assistant", "content": content}}, "stopReason": stop,
            "usage": {"inputTokens": i, "outputTokens": o, "totalTokens": i + o}, "metrics": {"latencyMs": 1}}


class ScriptedBedrock:
    def __init__(self, responses):
        self._real = boto3.client("bedrock-runtime", region_name="ap-south-1",
                                  aws_access_key_id="t", aws_secret_access_key="t")
        self._stub = Stubber(self._real)
        for response in responses:
            self._stub.add_response("converse", response)      # validates the response shape
        self._stub.activate()
        self.requests = []

    def converse(self, **request):
        self.requests.append(copy.deepcopy(request))            # what was sent at this step
        return self._real.converse(**request)                   # validates the request shape
