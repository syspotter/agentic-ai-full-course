"""A reusable agent: a model, instructions, tools and its own context."""
from common import MODEL_ID, run_parallel


# region agent
class Agent:
    def __init__(self, client, name, instructions, tools=(), handoffs=(), model_id=MODEL_ID, max_steps=6, log=lambda *a: None):
        self.client, self.name, self.instructions = client, name, instructions
        self.tools = {tool["name"]: tool for tool in tools}
        self.handoffs, self.model_id, self.max_steps, self.log = list(handoffs), model_id, max_steps, log

    def tool_config(self):
        specs = [{"toolSpec": {"name": t["name"], "description": t["description"],
                               "inputSchema": {"json": {"type": "object", "properties": t["properties"],
                                                        "required": list(t["properties"])}}}} for t in self.tools.values()]
        if self.handoffs:                       # lets the model pass control to another agent
            specs.append({"toolSpec": {"name": "hand_off", "description": "Pass this conversation to another agent.",
                                       "inputSchema": {"json": {"type": "object", "required": ["to"], "properties": {
                                           "to": {"type": "string", "enum": self.handoffs}}}}}})
        return {"tools": specs} if specs else None

    def call_tool(self, call):
        name, args = call["name"], call["input"]
        if name == "hand_off":
            return f"Handed off to {args.get('to')}."
        try:
            result = str(self.tools[name]["run"](**args))
        except Exception as error:              # a bad tool call becomes a message the model can read
            result = f"Error: {error}"
        self.log(f"[{self.name}] {name}({args}) -> {result}")
        return result

    def step(self, messages):
        """The agent loop from lesson 5. Returns (answer, handoff target or None)."""
        for _ in range(self.max_steps):
            request = dict(modelId=self.model_id, system=[{"text": self.instructions}], messages=messages,
                           inferenceConfig={"maxTokens": 800, "temperature": 0})
            if self.tool_config():
                request["toolConfig"] = self.tool_config()
            message = self.client.converse(**request)["output"]["message"]
            messages.append(message)
            calls = [block["toolUse"] for block in message["content"] if "toolUse" in block]
            if not calls:
                return "".join(b["text"] for b in message["content"] if "text" in b).strip(), None
            results = run_parallel({c["toolUseId"]: (lambda c=c: self.call_tool(c)) for c in calls})
            messages.append({"role": "user", "content": [
                {"toolResult": {"toolUseId": c["toolUseId"], "content": [{"text": results[c["toolUseId"]]}]}} for c in calls]})
            target = next((c["input"].get("to") for c in calls if c["name"] == "hand_off"), None)
            if target:
                return "", target
        return "I could not finish within the step limit.", None

    def run(self, task):
        """A fresh context for every task: only the task goes in, only the answer comes out."""
        return self.step([{"role": "user", "content": [{"text": task}]}])[0]
# endregion agent
