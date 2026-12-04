"""Reproduce the published decode speed, then break it down.

Run: python examples/02_roofline.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pocketmoe.core.devices import get, unlimited
from pocketmoe.core.roofline import decode_step, hit_rate_for_target
from pocketmoe.core.spec import MINICPM5_15B_A25B as SPEC

device = get("iphone18promax")

# 1. the ceiling: every expert resident, compute bound
free = decode_step(SPEC, "q4_k_m", unlimited(device), hit_rate=1.0, ctx=512, kv_bits=8)
print("ceiling %.2f tok/s (%s bound, %.2f ms/step)"
      % (free.tok_per_s, free.bound, free.total_s * 1e3))

# 2. the same device with its real 3 GiB limit, sweeping how often the expert is hot
print("\nhit rate   tok/s   exposed ms   bound")
for rate in (0.0, 0.4, 0.7, 0.85, 0.9, 0.95, 1.0):
    st = decode_step(SPEC, "q4_k_m", device, hit_rate=rate, ctx=8192, kv_bits=8)
    print("%8.2f %7.2f %12.2f   %s"
          % (rate, st.tok_per_s, st.exposed_io_s * 1e3, st.bound))

# 3. invert it: what hit rate does a target speed require?
for target in (20.0, 30.0, 40.0):
    need = hit_rate_for_target(SPEC, "q4_k_m", device, target, ctx=8192, kv_bits=8)
    print("\n%.0f tok/s needs %.1f%% expert hits (4-bit experts)"
          % (target, 100 * need))
    need2 = hit_rate_for_target(SPEC, "q4_k_m", device, target, ctx=8192, kv_bits=8,
                                cold_quant="int2")
    print("%.0f tok/s needs %.1f%% if the cold experts are 2-bit"
          % (target, 100 * need2))
