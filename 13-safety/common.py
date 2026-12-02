"""Shared helpers for lesson 13."""
import os
import threading
from concurrent.futures import ThreadPoolExecutor

MODEL_ID = os.environ.get("MODEL_ID", "global.anthropic.claude-haiku-5-5")


class CountingClient:
    """Wraps the real Bedrock client and counts model calls, so we can see what a workflow costs."""

    def __init__(self, client):
        self.client, self.calls, self._lock = client, 0, threading.Lock()

    def converse(self, **kwargs):
        with self._lock:
            self.calls += 1
        return self.client.converse(**kwargs)


def demo_client():
    import boto3
    return CountingClient(boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "ap-south-1")))
