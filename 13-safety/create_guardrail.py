"""Create the guardrail and a numbered version.  Run: python3 create_guardrail.py"""
import os

import boto3

REQUEST = {
    "name": "support-agent-guardrail",
    "description": "Blocks prompt attacks in user messages.",
    "contentPolicyConfig": {"filtersConfig": [
        {"type": "PROMPT_ATTACK", "inputStrength": "HIGH", "outputStrength": "NONE"}]},   # prompt attacks apply to input only
    "blockedInputMessaging": "Sorry, I can't help with that request.",
    "blockedOutputsMessaging": "Sorry, I can't help with that request.",
}

if __name__ == "__main__":
    bedrock = boto3.client("bedrock", region_name=os.environ.get("AWS_REGION", "ap-south-1"))
    guardrail = bedrock.create_guardrail(**REQUEST)
    version = bedrock.create_guardrail_version(guardrailIdentifier=guardrail["guardrailId"])["version"]
    print(f"export GUARDRAIL_ID={guardrail['guardrailId']}\nexport GUARDRAIL_VERSION={version}")
