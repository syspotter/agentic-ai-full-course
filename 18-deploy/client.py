"""Call the deployed agent from any app.  Run: AGENT_ARN=arn:... python3 client.py"""
import json
import os
import uuid

import boto3

# region client
def new_session_id():
    """The runtime session ID must be at least 33 characters, so use a prefix plus a UUID."""
    return f"support-{uuid.uuid4()}"


def ask(client, agent_arn, session_id, prompt):
    """The same session ID goes to the same micro VM, so the agent remembers the conversation."""
    response = client.invoke_agent_runtime(agentRuntimeArn=agent_arn, runtimeSessionId=session_id,
                                           payload=json.dumps({"prompt": prompt}).encode())
    return json.loads(response["response"].read())["response"]
# endregion client


if __name__ == "__main__":
    client = boto3.client("bedrock-agentcore", region_name=os.environ.get("AWS_REGION", "ap-south-1"))
    session = new_session_id()
    for prompt in ("Hi, I am Asha. My headphones, order A123, arrived broken. I would like a refund.",
                   "Thanks. When will I get the money?"):
        print(f"\nAsha: {prompt}\nAgent: {ask(client, os.environ['AGENT_ARN'], session, prompt)}")
