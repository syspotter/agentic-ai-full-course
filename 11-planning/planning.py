"""Plan and execute, with one replan.  Run: python3 planning.py"""
from common import ask_tool, demo_client

GOAL = ("Write a short guide for new support agents on handling damaged item complaints. "
        "Use the warranty terms from the HR wiki.")


# region plan
PLAN_TOOL = {"tools": [{"toolSpec": {
    "name": "save_plan", "description": "Save the plan as an ordered list of steps.",
    "inputSchema": {"json": {"type": "object", "properties": {
        "steps": {"type": "array", "items": {"type": "string"}, "maxItems": 6}}, "required": ["steps"]}}}}],
    "toolChoice": {"tool": {"name": "save_plan"}}}


def clean_steps(steps):
    """The schema asks for at most six, but check in code too: drop blanks, keep six."""
    return [step.strip() for step in steps if step.strip()][:6]


def make_plan(client, goal, done=(), problem=""):
    """Goal in, a clean Python list of steps out. With done and problem set, it plans the rest."""
    text = f"Goal: {goal}"
    if done:
        text += "\nAlready done:\n" + "\n".join(f"- {step}: {result}" for step, result in done)
    if problem:
        text += f"\nProblem: {problem}\nPlan only the remaining steps. Do not plan any step that needs the blocked source again."
    plan = ask_tool(client, PLAN_TOOL, "Break the goal into 3 to 6 short, concrete steps, in order.", text)
    return clean_steps(plan.get("steps", []))
# endregion plan


# region execute
STEP_TOOL = {"tools": [{"toolSpec": {
    "name": "report", "description": "Report the outcome of the step.",
    "inputSchema": {"json": {"type": "object", "properties": {
        "status": {"type": "string", "enum": ["done", "blocked"]},
        "result": {"type": "string", "description": "The actual output of the step, written out in full, not a description of it. Or why it is blocked."}},
        "required": ["status", "result"]}}}}],
    "toolChoice": {"tool": {"name": "report"}}}

EXECUTOR = ("You carry out one step of a plan. Do only this step. You have no tools and no access to any "
            "system, wiki or website. Report status blocked only if this very step is to fetch something from "
            "one of those. For every other step, report status done, even if you had to assume things: write "
            "the full output of the step in result, from general knowledge, and list your assumptions at the end. "
            "Later steps can only see what you write in result.")


def execute_step(client, goal, done, step, notes=()):
    """Returns {"status": "done" or "blocked", "result": text}. A tool field, not a word at the start of prose."""
    finished = "\n".join(f"- {s}: {r}" for s, r in done) or "nothing yet"
    text = f"Goal: {goal}\nDone so far:\n{finished}\nCurrent step: {step}"
    if notes:
        text += "\nNotes:\n" + "\n".join(f"- {note}" for note in notes)
    return ask_tool(client, STEP_TOOL, EXECUTOR, text, max_tokens=1000)


def run_plan(client, goal, max_replans=1, log=lambda *args: None):
    """Plan, then execute step by step. If a step is blocked, replan, but only max_replans times."""
    steps, done, notes, replans = make_plan(client, goal), [], [], 0
    log("plan:", steps)
    while steps:
        step = steps.pop(0)
        outcome = execute_step(client, goal, done, step, notes)
        if outcome.get("status") == "done":
            done.append((step, outcome["result"]))
            log(f"done: {step}")
            continue
        log(f"blocked: {step} -> {outcome.get('result', '')}")
        if replans >= max_replans:
            return {"done": done, "replans": replans, "stopped": step}      # give up, do not loop forever
        replans += 1
        notes.append(f"Step '{step}' was blocked, so that source is not available. Work around it and say what you assumed.")
        steps = make_plan(client, goal, done, f"Step '{step}' is blocked: {outcome.get('result', '')}")
        log("new plan:", steps)
    return {"done": done, "replans": replans, "stopped": None}
# endregion execute


if __name__ == "__main__":
    client = demo_client()
    outcome = run_plan(client, GOAL, log=print)
    print("\nreplans:", outcome["replans"], "| stopped at:", outcome["stopped"])
    if outcome["done"]:
        print("\nresult of the last step:\n" + outcome["done"][-1][1])
    print("\nmodel calls:", client.calls)
