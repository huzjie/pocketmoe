"""Answer "what fits in 3 GiB" in twelve lines.

Run: python examples/01_plan_a_budget.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pocketmoe.core.devices import get
from pocketmoe.core.memory import plan
from pocketmoe.core.quant import get as get_quant
from pocketmoe.core.spec import MINICPM5_15B_A25B as SPEC
from pocketmoe.utils.human import fmt_bytes

device = get("iphone18promax")
budget = plan(SPEC, "q4_k_m", device, ctx=8192, kv_bits=8)

print("model      %s" % SPEC.name)
print("weights    %s at %.2f bits/weight"
      % (fmt_bytes(budget.fixed_bytes), get_quant("q4_k_m").effective_bits))
print("kv cache   %s for %d tokens" % (fmt_bytes(budget.kv_bytes), budget.ctx))
print("hot pool   %s -> %d of %d experts pinned (%.1f%%)"
      % (fmt_bytes(budget.hot_bytes), budget.pinned_experts, budget.total_experts,
         100 * budget.residency))
print("fits       %s" % ("yes" if budget.fits else "no"))

# The whole point: the hot pool is the only line that is actually a choice. Weights,
# KV and scratch are determined by the config; the expert pool is what you trade.
for name in ("q3_gud", "q4_k_m", "q6_k", "q8_0"):
    b = plan(SPEC, name, device, ctx=8192, kv_bits=8)
    print("  %-8s pinned %4d experts, fits=%s" % (name, b.pinned_experts, b.fits))
