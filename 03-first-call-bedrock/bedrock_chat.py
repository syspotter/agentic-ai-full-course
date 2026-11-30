"""Article 3: first calls to Amazon Bedrock with the Converse API."""
import os

import boto3
from botocore.exceptions import ClientError

# region setup
REGION = os.environ.get("AWS_REGION", "ap-south-1")                      # Mumbai
MODEL_ID = os.environ.get("MODEL_ID", "global.anthropic.claude-haiku-5-5")  # "global." = inference profile


def make_client(region=REGION):
    # Credentials are NOT in the code. boto3 finds them itself: the AWS_BEARER_TOKEN_BEDROCK
    # environment variable, SSO, a profile, or an IAM role.
    return boto3.client("bedrock-runtime", region_name=region)
# endregion setup


# region ask
def ask(client, question, system=None, model_id=MODEL_ID, max_tokens=300, temperature=0.2):
    request = {
        "modelId": model_id,
        "messages": [{"role": "user", "content": [{"text": question}]}],
        "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature},
    }
    if system:
        request["system"] = [{"text": system}]
    response = client.converse(**request)
    return {
        "text": extract_text(response),
        "input_tokens": response["usage"]["inputTokens"],
        "output_tokens": response["usage"]["outputTokens"],
        "stop_reason": response["stopReason"],
    }


def extract_text(response):
    # Take every text block. With reasoning turned on, the first block may be reasoning, not text.
    blocks = response["output"]["message"]["content"]
    return "".join(block["text"] for block in blocks if "text" in block)
# endregion ask


# region chat
class Chat:
    """The model has no memory, so WE keep the messages and send them all every time."""

    def __init__(self, client, system=None, model_id=MODEL_ID, max_tokens=300, temperature=0.2):
        self.client, self.model_id = client, model_id
        self.system = [{"text": system}] if system else None
        self.config = {"maxTokens": max_tokens, "temperature": temperature}
        self.messages = []

    def say(self, text):
        self.messages.append({"role": "user", "content": [{"text": text}]})
        request = {"modelId": self.model_id, "messages": self.messages, "inferenceConfig": self.config}
        if self.system:
            request["system"] = self.system
        response = self.client.converse(**request)
        self.messages.append(response["output"]["message"])      # save the reply, or it is forgotten
        return extract_text(response)
# endregion chat


# region errors
HINTS = {
    "AccessDeniedException": "Credentials or model access are not set up. Check your key or role, and the model's access status.",
    "ValidationException": "Bad request. Usually a wrong model ID, or a model not available through this region's profile.",
    "ResourceNotFoundException": "The model or profile was not found. Check the model ID and the region.",
    "ThrottlingException": "Too many requests too fast. Wait and retry (lesson 15 builds retries).",
    "ModelTimeoutException": "The model took too long. Retry, or ask for a shorter answer.",
    "ServiceUnavailableException": "Bedrock is busy or down for a moment. Retry later.",
}


def explain_error(error):
    code = error.response["Error"]["Code"]
    message = error.response["Error"].get("Message", "")
    hint = HINTS.get(code, "Unexpected error. Read the message.")
    if "Operation not allowed" in message:
        hint = "The ACCOUNT is blocked, not your code. A new account may still be in verification (up to 2 days). Contact AWS Support if it lasts."
    return f"{code}: {hint} AWS says: {message}"
# endregion errors


if __name__ == "__main__":
    client = make_client()
    try:
        result = ask(client, "In one sentence, what is an AI agent?", system="You are a concise teacher.")
        print(result["text"])
        print(result["input_tokens"], "tokens in,", result["output_tokens"], "out, stop:", result["stop_reason"])

        chat = Chat(client, system="You are a friendly assistant.")
        print(chat.say("Hi, I'm Asha"))
        print(chat.say("What's my name?"))
    except ClientError as error:
        print(explain_error(error))
