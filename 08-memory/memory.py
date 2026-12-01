"""Article 8: short-term memory (compact the history) and long-term memory (facts that survive sessions)."""
import json
import os
import re
from datetime import date, timedelta

MODEL_ID = os.environ.get("MODEL_ID", "global.anthropic.claude-haiku-5-5")
BASE_SYSTEM = "You are a friendly support agent for an online store. Keep answers short."


def msg(role, text):
    return {"role": role, "content": [{"text": text}]}


def reply_text(response):
    return "".join(block["text"] for block in response["output"]["message"]["content"] if "text" in block)


# region short
def estimate_tokens(messages):
    """Rough size: about 4 characters per token. The real count is in response['usage']."""
    return len(json.dumps(messages)) // 4


def to_transcript(messages):
    """Flatten messages, including tool calls and results, into plain text for the summarizer."""
    lines = []
    for message in messages:
        for block in message["content"]:
            if "text" in block:
                lines.append(f"{message['role']}: {block['text']}")
            elif "toolUse" in block:
                lines.append(f"tool call: {block['toolUse']['name']}({json.dumps(block['toolUse']['input'])})")
            elif "toolResult" in block:
                lines.append(f"tool result: {json.dumps(block['toolResult']['content'])}")
    return "\n".join(lines)


def is_plain_user_message(message):
    """A safe place for a conversation to start: a user message that is not a tool result."""
    return message["role"] == "user" and not any("toolResult" in block for block in message["content"])


def split_point(messages, keep=4):
    """Index where the recent messages start. Never splits a tool call from its result."""
    index = max(len(messages) - keep, 0)
    while index < len(messages) and not is_plain_user_message(messages[index]):
        index += 1                      # move forward to the next clean user message
    return index


def trim_old_tool_results(messages, keep_recent=4, placeholder="[old tool result removed]"):
    """Replace tool results in older messages with a short placeholder. Keeps every toolUseId."""
    cutoff = len(messages) - keep_recent
    trimmed = []
    for position, message in enumerate(messages):
        if position >= cutoff or not any("toolResult" in block for block in message["content"]):
            trimmed.append(message)
            continue
        blocks = []
        for block in message["content"]:
            if "toolResult" in block:
                result = {**block["toolResult"], "content": [{"text": placeholder}]}
                blocks.append({"toolResult": result})
            else:
                blocks.append(block)
        trimmed.append({**message, "content": blocks})
    return trimmed


def summary_request(old_messages, model_id=MODEL_ID):
    return {
        "modelId": model_id,
        "system": [{"text": "Summarize the conversation in two sentences. Keep names, order IDs and decisions."}],
        "messages": [msg("user", to_transcript(old_messages))],
        "inferenceConfig": {"maxTokens": 300, "temperature": 0},
    }


def compact(client, messages, budget=2000, keep=4, model_id=MODEL_ID):
    """Return (recent_messages, summary). Under budget, nothing changes and the summary is None."""
    if estimate_tokens(messages) <= budget:
        return messages, None
    index = split_point(messages, keep)
    old, recent = messages[:index], messages[index:]
    if not old:
        return messages, None
    summary = reply_text(client.converse(**summary_request(old, model_id)))
    return recent, summary
# endregion short


# region long
def merge_facts(old, new, today=None):
    """Add new facts, skip duplicates, keep the date each fact was saved. Newer wording wins."""
    today = (today or date.today()).isoformat()
    merged = {fact["fact"].strip().lower(): fact for fact in old}
    for text in new:
        key = text.strip().lower()
        if key and key not in merged:
            merged[key] = {"fact": text.strip(), "saved": today}
    return list(merged.values())


SECRET = re.compile(r"\b(?:\d[ -]?){13,19}\b")          # a card-like number


def looks_secret(text):
    return bool(SECRET.search(text))


SAVE_TOOL = {"tools": [{"toolSpec": {
    "name": "save_memories",
    "description": "Save lasting facts about the user: name, preferences, ongoing issues. Skip small talk.",
    "inputSchema": {"json": {
        "type": "object",
        "properties": {"facts": {"type": "array", "items": {"type": "string"},
                                 "description": "Short standalone facts, for example: Prefers email, cannot take calls at work"}},
        "required": ["facts"]}}}}],
    "toolChoice": {"tool": {"name": "save_memories"}}}


def extract_request(messages, model_id=MODEL_ID):
    return {
        "modelId": model_id,
        "system": [{"text": "Extract only lasting facts worth remembering for the next session: "
                            "the user's name, preferences, ongoing issues. Skip small talk. "
                            "Never include card numbers, passwords or other secrets."}],
        "messages": [msg("user", to_transcript(messages))],
        "toolConfig": SAVE_TOOL,
        "inferenceConfig": {"maxTokens": 500, "temperature": 0},
    }


def extract_facts(client, messages, model_id=MODEL_ID):
    response = client.converse(**extract_request(messages, model_id))
    for block in response["output"]["message"]["content"]:
        if "toolUse" in block:
            facts = block["toolUse"]["input"].get("facts", [])
            return [fact for fact in facts if isinstance(fact, str) and not looks_secret(fact)]
    return []


class MemoryStore:
    """Facts per user in a JSON file. In production this is a database keyed by user ID."""

    def __init__(self, path):
        self.path = path

    def _load(self):
        if not os.path.exists(self.path):
            return {}
        with open(self.path) as handle:
            return json.load(handle)

    def _save(self, data):
        with open(self.path, "w") as handle:
            json.dump(data, handle, indent=2)

    def recall(self, user_id, max_age_days=None, today=None):
        facts = self._load().get(user_id, [])
        if max_age_days is not None:
            limit = ((today or date.today()) - timedelta(days=max_age_days)).isoformat()
            facts = [fact for fact in facts if fact["saved"] >= limit]     # old facts expire
        return facts

    def add(self, user_id, new_facts, today=None):
        data = self._load()
        data[user_id] = merge_facts(data.get(user_id, []), new_facts, today)
        self._save(data)

    def remember(self, client, user_id, messages, model_id=MODEL_ID):
        self.add(user_id, extract_facts(client, messages, model_id))
        return self.recall(user_id)

    def forget(self, user_id):
        data = self._load()
        data.pop(user_id, None)
        self._save(data)
# endregion long


# region context
def build_system(base, facts=(), summary=None):
    """Fixed order: instructions, then what we know about the user, then the earlier conversation."""
    parts = [base]
    if facts:
        parts.append("What you know about this user:\n" + "\n".join(f"- {fact['fact']}" for fact in facts))
    if summary:
        parts.append("Summary of the earlier conversation:\n" + summary)
    return "\n\n".join(parts)


def chat_turn(client, messages, user_text, facts=(), summary=None, model_id=MODEL_ID):
    """Add the user's message, ask the model, add its reply. System prompt is rebuilt every call."""
    messages = messages + [msg("user", user_text)]
    response = client.converse(
        modelId=model_id, system=[{"text": build_system(BASE_SYSTEM, facts, summary)}], messages=messages,
        inferenceConfig={"maxTokens": 400, "temperature": 0.2})
    return messages + [response["output"]["message"]], reply_text(response)
# endregion context


if __name__ == "__main__":
    import sys
    import boto3
    client = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "ap-south-1"))
    store = MemoryStore("memory.json")
    user = "asha"

    if sys.argv[1:] == ["--forget"]:
        store.forget(user)
        print("forgot", user)
        sys.exit()

    if sys.argv[1:] == ["--compact"]:
        lines = ["Hi, I'm Asha. My headphones, order A123, arrived broken.", "Can I get a replacement?",
                 "Yes, please send a replacement.", "How long will it take?", "Please update me by email.",
                 "Do I need to return the broken pair?", "OK, I will keep them.", "Thanks for the help."]
        messages = []
        for line in lines:
            messages, _ = chat_turn(client, messages, line)
        recent, summary = compact(client, messages, budget=200)
        print(f"{len(messages)} messages became {len(recent)} recent messages plus one summary")
        print("summary:", summary)
        sys.exit()

    print("--- session 1 ---")
    messages = []
    for line in ["Hi, I'm Asha. My headphones, order A123, arrived broken.",
                 "Please contact me by email. I can't take calls at work."]:
        messages, answer = chat_turn(client, messages, line)
        print("user:", line)
        print("agent:", answer)
    print("saved facts:", [fact["fact"] for fact in store.remember(client, user, messages)])

    print("--- session 2, a new conversation ---")
    messages, answer = chat_turn(client, [], "Any update?", facts=store.recall(user))
    print("user: Any update?")
    print("agent:", answer)
