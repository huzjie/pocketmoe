"""GRPO vs token-level JustRL-II, with the length-scaling ablation.

Run: python examples/07_training_compare.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pocketmoe.train.loop import compare

# A 10-step binary chain with 4 contexts: long enough that credit assignment is the
# binding problem, short enough to train in a couple of seconds.
result = compare(length=10, n_actions=2, iterations=250, group=32, eval_tasks=24)

for label, run in (("GRPO", result.grpo), ("JustRL-II", result.justrl),
                   ("ablation (no sqrt(L))", result.justrl_no_length_scale)):
    print("%-24s start %.3f -> end %.3f  entropy %.3f  grad %.4f"
          % (label, run["baseline_success"], run["final_success"],
             run["entropy"], run["mean_grad_norm"]))

print("\nthe sqrt(L) term is worth %+.3f success"
      % (result.justrl["final_success"] - result.justrl_no_length_scale["final_success"]))
print("token-level credit assignment moves the endpoint by %+.3f" % result.delta_success)
print("per-token advantage spread %.4f"
      % result.justrl["extra"]["advantage_spread"])
