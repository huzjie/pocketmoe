#!/usr/bin/env python
"""Print the bench matrix as a single markdown table, for pasting into docs.

Usage: python scripts/bench_table.py [--tokens N]
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import sys

from pocketmoe.core.devices import get
from pocketmoe.core.memory import plan
from pocketmoe.core.roofline import decode_step
from pocketmoe.core.spec import MINICPM5_15B_A25B as SPEC
from pocketmoe.moe.prefetch import CentroidPrefetcher
from pocketmoe.moe.les import NATIVE
from pocketmoe.moe.scheduler import simulate

DEVICES = ("iphone18promax", "pixel10pro", "raspberry_pi_5",
           "m4_air_16gb", "server_h100")
QUANTS = ("q3_gud", "q4_k_m", "q6_k", "q8_0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=8192)
    args = ap.parse_args()

    print("| device | quant | fits | pinned | hit rate | tok/s (pinned) | tok/s (+prefetch) |")
    print("|---|---|---|---|---|---|---|")
    for dev_name in DEVICES:
        try:
            device = get(dev_name)
        except Exception:                                     # noqa: BLE001
            sys.stderr.write("skip unknown device %s\n" % dev_name)
            continue
        for quant in QUANTS:
            p = plan(SPEC, quant, device, ctx=args.ctx, kv_bits=8)
            if not p.fits:
                print("| %s | %s | no | - | - | - | - |" % (dev_name, quant))
                continue
            plain = simulate(SPEC, quant, device, p.pinned_experts, policy="pinned",
                             tokens=args.tokens, ctx=args.ctx, kv_bits=8)
            fast = simulate(SPEC, quant, device, p.pinned_experts, policy="admission",
                            prefetcher=CentroidPrefetcher(SPEC, mode="native"),
                            profile=NATIVE, tokens=args.tokens, ctx=args.ctx, kv_bits=8)
            print("| %s | %s | yes | %d | %.3f | %.2f | %.2f |"
                  % (dev_name, quant, p.pinned_experts, plain.hit_rate,
                     plain.tok_per_s, fast.tok_per_s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
