"""Run the task fixtures, then the external ones, and compare solvers.

Run: python examples/09_eval_pipeline.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pocketmoe.eval.harness import compare_solvers, run   # noqa: E402
from pocketmoe.eval.loader import load_dir, names         # noqa: E402
from pocketmoe.eval.tasks import solve_with_mock, select  # noqa: E402
from pocketmoe.utils.table import render                  # noqa: E402

print("fixture files:", ", ".join(names()))

built_in = select()
print("\nbuilt-in task set: %d tasks" % len(built_in))
for task in built_in[:4]:
    print("  %-10s %-9s %s" % (task.tid, task.family, task.prompt[:52]))

rows = compare_solvers({"weak (skill 0.3)": lambda t: solve_with_mock(t, 0.3, 0),
                        "base (skill 0.8)": lambda t: solve_with_mock(t, 0.8, 0),
                        "strong (skill 0.98)": lambda t: solve_with_mock(t, 0.98, 0)})
print("\n" + render(["solver", "accuracy", "cost (USD)"],
                    [[r["solver"], "%.4f" % r["accuracy"], "$%.6f" % r["cost_usd"]]
                     for r in rows]))

external = load_dir()
print("\nexternal fixtures: %d tasks, families %s"
      % (len(external), sorted({t.family for t in external})))

report = run("mock", lambda t: solve_with_mock(t, 0.8, 0), samples=4)
print("built-in accuracy %.4f, pass@4 %.4f"
      % (report.accuracy, report.pass_at.get("pass@4", 0.0)))
