"""Drive the tool loop against a sandbox and print the trace.

Run: python examples/05_agent_loop.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os
import tempfile

from pocketmoe.agent.guard import Sandbox
from pocketmoe.agent.loop import AgentLoop
from pocketmoe.agent.mock_model import MockAgentModel
from pocketmoe.agent.tools import ToolRegistry

root = tempfile.mkdtemp(prefix="pocketmoe-example-")
os.makedirs(os.path.join(root, "src"), exist_ok=True)
with open(os.path.join(root, "src", "app.py"), "w", encoding="utf-8") as fh:
    fh.write("def main():\n    print('hello')\n\n\n" * 12)

sandbox = Sandbox(root, allow_shell=False)
registry = ToolRegistry(sandbox=sandbox)
loop = AgentLoop(MockAgentModel(skill=0.85, seed=0), registry, max_turns=10)

trace = loop.run({"id": "demo", "prompt": "count the lines in src/app.py"})
print("success   %s" % trace.success)
print("turns     %d" % len(trace.turns))
print("tokens    %d" % trace.tokens)
print("stopped   %s" % trace.stop_reason)
for turn in trace.turns:
    print("  %d. %-10s %-12s ok=%s %s"
          % (turn.index, turn.action, turn.tool or "-", turn.result_ok,
             turn.result_excerpt[:48].replace("\n", " ")))

# A denied call is a feature: the loop must recover, not crash.
try:
    sandbox.check_read("../../etc/passwd")
except Exception as exc:
    print("\nthe sandbox refused an escape attempt: %s" % exc)
