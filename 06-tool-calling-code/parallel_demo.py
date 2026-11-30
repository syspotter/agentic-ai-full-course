"""Real timing: three 0.5-second tool calls, one after another and then at the same time."""
import time
from agent_tools import run_tool, run_tools


def slow_get_order(order_id):          # sleeps to stand in for a 0.5 second network call
    time.sleep(0.5)
    return {"order_id": order_id}


tools = {"get_order": slow_get_order}
calls = [{"toolUse": {"toolUseId": f"t{i}", "name": "get_order", "input": {"order_id": oid}}}
         for i, oid in enumerate(["A123", "B456", "999"])]

start = time.perf_counter()
for call in calls:
    run_tool(tools, "get_order", call["toolUse"]["input"])
print(f"one after another: {time.perf_counter() - start:.1f} s")

start = time.perf_counter()
run_tools(tools, calls)
print(f"at the same time:  {time.perf_counter() - start:.1f} s")
