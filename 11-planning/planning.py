"""Plan and execute, with one replan.  Run: python3 planning.py"""
from common import ask_tool, demo_client, say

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
        text += f"\nProblem: {problem}\nPlan only the remaining steps, and work around the problem."
    plan = ask_tool(client, PLAN_TOOL, "Break the goal into 3 to 6 short, concrete steps, in order.", text)
    return clean_steps(plan.get("steps", []))
# endregion plan


# region execute
EXECUTOR = ("You carry out one step of a plan. Do only this step. You have no tools and no access to any "
            "system, wiki or website, and you never invent facts you were not given. "
            "If you cannot do the step, start your answer with BLOCKED and say why.")


def is_blocked(result):
    return result.strip().upper().startswith("BLOCKED")


def execute_step(client, goal, done, step):
    finished = "\n".join(f"- {s}: {r}" for s, r in done) or "nothing yet"
    return say(client, EXECUTOR, f"Goal: {goal}\nDone so far:\n{finished}\nCurrent step: {step}", max_tokens=800)


def run_plan(client, goal, max_replans=1, log=lambda *args: None):
    """Plan, then execute step by step. If a step is blocked, replan, but only max_replans times."""
    steps, done, replans = make_plan(client, goal), [], 0
    log("plan:", steps)
    while steps:
        step = steps.pop(0)
        result = execute_step(client, goal, done, step)
        if not is_blocked(result):
            done.append((step, result))
            log(f"done: {step}")
            continue
        log(f"blocked: {step} -> {result}")
        if replans >= max_replans:
            return {"done": done, "replans": replans, "stopped": step}      # give up, do not loop forever
        replans += 1
        steps = make_plan(client, goal, done, f"Step '{step}' is blocked: {result}")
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
