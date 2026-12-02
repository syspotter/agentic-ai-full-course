"""Pattern: orchestrator and workers.  Run: python3 orchestrator.py [question]"""
import sys

from common import ask_tool, demo_client, run_parallel, say

QUESTION = "We run a small online shop. What should we think about before we offer free returns?"


# region orchestrator
SPLIT_TOOL = {"tools": [{"toolSpec": {
    "name": "split", "description": "Split the question into independent subtasks.",
    "inputSchema": {"json": {"type": "object", "properties": {
        "subtasks": {"type": "array", "items": {"type": "string"}, "maxItems": 4}}, "required": ["subtasks"]}}}}],
    "toolChoice": {"tool": {"name": "split"}}}


def orchestrate(client, question, log=lambda *a: None):
    """The model decides the subtasks at run time. Workers run in parallel. One call combines the results."""
    subtasks = [t.strip() for t in ask_tool(client, SPLIT_TOOL, "Split the question into 2 to 4 independent subtasks. "
                                            "Each must be answerable on its own.", question).get("subtasks", []) if t.strip()][:4]
    if not subtasks:
        return [], [], say(client, "Answer the question briefly.", question)          # nothing to split: just answer
    log("subtasks:", subtasks)
    answers = run_parallel({task: (lambda task=task: say(client, "You are a worker. Answer only this subtask, in 3 short bullet "
                                                         "points.", task)) for task in subtasks})
    notes = "\n\n".join(f"{task}\n{answers[task]}" for task in subtasks)
    final = say(client, "Combine the workers' notes into one short, clear answer. Remove repeats.",
                f"Question: {question}\n\nNotes:\n{notes}", max_tokens=700)
    return subtasks, answers, final
# endregion orchestrator


if __name__ == "__main__":
    client = demo_client()
    question = " ".join(sys.argv[1:]) or QUESTION
    print("question:", question)
    subtasks, answers, final = orchestrate(client, question, log=print)
    print("\nanswer:\n" + final)
    print("\nmodel calls:", client.calls, f"(1 split + {len(subtasks)} workers + 1 combine)")
