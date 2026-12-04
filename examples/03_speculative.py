"""Draft/verify decoding: exactness first, speed second.

Run: python examples/03_speculative.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pocketmoe.spec.decode import SpeculativeDecoder, plain_greedy, sweep
from pocketmoe.spec.mock import MarkovTarget, NGramDraft

target = MarkovTarget(vocab=64, order=2, seed=1)
draft = NGramDraft(target, skill=0.85)
prompt = [5, 9, 17]

# Claim 1: with greedy verification the output is identical, token for token.
ref, ref_calls = plain_greedy(target, prompt, 48)
spec = SpeculativeDecoder(target, draft, k=3).generate(prompt, 48, seed=0)
print("plain greedy : %d tokens, %d target calls" % (len(ref), ref_calls))
print("speculative  : %d tokens, %d target calls" % (len(spec.tokens), spec.target_calls))
print("same tokens  : %s" % (ref == spec.tokens))

# Claim 2: the acceptance rate, not k, decides whether you win.
print("\n   k   accept   speedup   theory   calls")
for row in sweep(target, draft, ks=(1, 3, 5, 7, 11), max_new_tokens=48, seed=1):
    print("%4d   %6.3f   %6.2fx   %6.2fx   %5d"
          % (row["k"], row["acceptance"], row["measured_speedup"],
             row["theory_speedup"], row["target_calls"]))
print("\nabove k=5 the draft guesses get worse and you pay for tokens you reject")
