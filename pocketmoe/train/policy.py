"""Tabular softmax policy: one logit vector per chain position.

Position-dependent logits are the smallest thing that still exhibits the
phenomenon being studied. In a real model the "position" is the token index and
the logits come from 28 layers; here they are a list of lists, and yet the credit
assignment problem - which step deserves the reward - is identical.
"""
import math

from ..core.rng import unit_float


class TabularPolicy(object):
    """logits[context][position][action]. Context-conditioned on purpose."""

    def __init__(self, n_positions, n_actions, seed=0, init_scale=0.01, n_contexts=4):
        self.n_positions = n_positions
        self.n_actions = n_actions
        self.n_contexts = n_contexts
        self.logits = [[[((unit_float("init", seed, c, p, a) - 0.5) * 2 * init_scale)
                         for a in range(n_actions)] for p in range(n_positions)]
                       for c in range(n_contexts)]
        self.updates = 0

    def probs(self, ctx, pos, temperature=1.0):
        return _softmax(self.logits[ctx % self.n_contexts][pos], temperature)

    def argmax(self, ctx, pos):
        row = self.logits[ctx % self.n_contexts][pos]
        return max(range(len(row)), key=lambda a: row[a])

    def grad(self, ctx, pos, action, advantage, lr=0.5):
        """Softmax policy gradient: z_b += lr * A * (1[b=a] - pi_b)."""
        row = self.logits[ctx % self.n_contexts][pos]
        probs = _softmax(row)
        for b in range(self.n_actions):
            indicator = 1.0 if b == action else 0.0
            row[b] += lr * advantage * (indicator - probs[b])
        self.updates += 1

    def clone(self):
        p = TabularPolicy(self.n_positions, self.n_actions, n_contexts=self.n_contexts)
        p.logits = [[list(row) for row in ctx] for ctx in self.logits]
        return p

    def entropy(self):
        total = 0.0
        n = 0
        for ctx in range(self.n_contexts):
            for pos in range(self.n_positions):
                for p in self.probs(ctx, pos):
                    if p > 0:
                        total -= p * math.log(p)
                n += 1
        return total / max(1, n)

    def grad_norm(self):
        acc = 0.0
        for ctx in self.logits:
            for row in ctx:
                for v in row:
                    acc += v * v
        return math.sqrt(acc)


def _softmax(logits, temperature=1.0):
    t = max(1e-6, temperature)
    m = max(logits)
    exps = [math.exp((x - m) / t) for x in logits]
    z = sum(exps) or 1.0
    return [e / z for e in exps]
