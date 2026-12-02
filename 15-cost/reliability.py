"""Retries, timeouts and a fallback model.  Run: python3 reliability.py"""
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, ConnectTimeoutError, ReadTimeoutError

from common import MODEL_ID, REGION


# region client
def make_client(region=REGION):
    """total_max_attempts counts the first try too, so 4 means one try and up to three retries. Adaptive mode also slows down when it sees throttling. Timeouts stop a call hanging."""
    return boto3.client("bedrock-runtime", region_name=region, config=Config(
        retries={"mode": "adaptive", "total_max_attempts": 4}, connect_timeout=3, read_timeout=30))
# endregion client


# region fallback
RETRYABLE = {"ThrottlingException", "ServiceUnavailableException", "ModelTimeoutException", "InternalServerException"}


def worth_a_fallback(error):
    """Only capacity and availability problems. A bad request would fail on the small model too."""
    if isinstance(error, (ConnectTimeoutError, ReadTimeoutError)):
        return True
    return isinstance(error, ClientError) and error.response["Error"]["Code"] in RETRYABLE


def ask_with_fallback(client, question, primary, fallback, max_tokens=300):
    """Try the big model. If it is still failing after the retries, answer with the small one."""
    for model_id in (primary, fallback):
        try:
            response = client.converse(modelId=model_id, messages=[{"role": "user", "content": [{"text": question}]}],
                                       inferenceConfig={"maxTokens": max_tokens})
            text = "".join(b["text"] for b in response["output"]["message"]["content"] if "text" in b).strip()
            return text, model_id
        except Exception as error:
            if model_id == fallback or not worth_a_fallback(error):
                raise
    raise RuntimeError("unreachable")
# endregion fallback


if __name__ == "__main__":
    import os
    fallback = os.environ.get("FALLBACK_MODEL_ID", MODEL_ID)
    text, used = ask_with_fallback(make_client(), "In one sentence, why should a program that calls an AI model set a timeout?", MODEL_ID, fallback)
    print(f"answered by: {used}\n{text}")
    print("retry settings:", make_client().meta.config.retries)
