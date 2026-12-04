"""Why 512K context is a paging problem, not a cache-sizing problem.

Run: python examples/08_kv_paging.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pocketmoe.core.memory import kv_table                # noqa: E402
from pocketmoe.core.spec import MINICPM5_15B_A25B as SPEC  # noqa: E402
from pocketmoe.kv.prefix_cache import simulate_turns     # noqa: E402
from pocketmoe.kv.quant_kv import table as kvq_table     # noqa: E402
from pocketmoe.utils.human import fmt_bytes              # noqa: E402

print("ctx        fp16        int8        int4")
for row in kv_table(SPEC):
    print("%-8d %-11s %-11s %s"
          % (row["ctx"], fmt_bytes(row["kv16"]), fmt_bytes(row["kv8"]),
             fmt_bytes(row["kv4"])))

print("\nthe whole 3 GiB budget is 3.00 GiB; the 512K row is 4.7x that")
print("\nquantisation cost (head_dim %d):" % SPEC.head_dim)
for row in kvq_table(head_dim=SPEC.head_dim, temps=(1.0,)):
    print("  %2d bits: rel err %.4f, softmax TV bound %.4f"
          % (row["bits"], row["relative_error"], row["softmax_tv_bound"]))

turns = simulate_turns(4, 256)
print("\nprefix reuse over 4 turns: %.1f%% of %d blocks"
      % (100 * turns["reuse_ratio"], turns["total_blocks"]))
