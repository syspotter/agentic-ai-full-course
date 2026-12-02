"""Shared settings for lesson 15."""
import os

MODEL_ID = os.environ.get("MODEL_ID", "global.anthropic.claude-haiku-5-5")
REGION = os.environ.get("AWS_REGION", "ap-south-1")
