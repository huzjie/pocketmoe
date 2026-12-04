"""Why frequency counting is not enough for expert prefetch.

Run: python examples/04_prefetch.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pocketmoe.core.spec import MINICPM5_15B_A25B as SPEC
from pocketmoe.moe.prefetch import compare

res = compare(SPEC, seed=1, tokens=48)

print("mean recall over 27 MoE layers, 48 tokens\n")
for key in ("frequency", "les", "native"):
    if key in res:
        print("  %-18s %.4f" % (res[key]["name"], res[key]["mean_recall"]))

print("\nnative over frequency : %+.1f pp" % res["native_vs_frequency_pp"])
print("native over LES 1.0   : %+.1f pp" % res["native_gain_pp"])

# The mechanism, in one sentence: a token's experts are strongly correlated with the
# previous token's experts *within the same topic*, and frequency counting has no way
# to represent "this expert was hot one step ago".
layer = 7
for key in ("frequency", "les", "native"):
    if key in res:
        per = res[key].get("per_layer", {})
        if per:
            vals = [per[k] for k in sorted(per, key=int)][:6]
            print("layer %d first six layers of %s: %s"
                  % (layer, res[key]["name"], " ".join("%.2f" % v for v in vals)))
