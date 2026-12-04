"""A tiny target language model and a draft model over it.

The target is a second-order Markov model over a 64-token vocabulary whose
transition table is generated from hashes - deterministic, no training, no
weights, but with real structure (some continuations are far more likely than
others), which is all the speculative decoder needs to be exercised honestly.

The draft model is an n-gram table estimated from a corpus sampled from the
target. ``skill`` controls how much of that corpus it saw: at skill 1.0 the
draft's distribution nearly matches the target and acceptance rate goes to 1; at
skill 0.0 it is uniform and acceptance is ~1/vocab. That single knob is what
makes "what does a better draft model buy" a measurable question instead of an
opinion.
"""
import math

from ..core.rng import fnv1a_32, unit_float


class MarkovTarget(object):
    def __init__(self, vocab=64, order=2, seed=0, sharpness=2.2):
        self.vocab = vocab
        self.order = order
        self.seed = seed
        self.sharpness = sharpness
        self.calls = 0

    def logits(self, context):
        ctx = tuple(context[-self.order:]) if self.order else ()
        out = []
        for v in range(self.vocab):
            h = fnv1a_32("tgt", self.seed, ctx, v) / 4294967296.0
            out.append((h * 2.0 - 1.0) * self.sharpness)
        return out

    def dist(self, context):
        return softmax(self.logits(context))

    def sample(self, context, rng_seed=0, n=1):
        d = self.dist(context)
        return [sample_from(d, rng_seed, i) for i in range(n)]

    def argmax(self, context):
        logits = self.logits(context)
        return max(range(len(logits)), key=lambda v: logits[v])

    def generate_corpus(self, n_tokens, seed=0, prefix=(0, 1)):
        ctx = list(prefix)
        out = []
        for i in range(n_tokens):
            tok = sample_from(self.dist(ctx), seed, i)
            out.append(tok)
            ctx.append(tok)
        return out


class NGramDraft(object):
    """Draft model: counts over (context -> next) observed in a corpus."""

    def __init__(self, target, corpus=None, skill=0.8, order=1, vocab=None):
        self.target = target
        self.order = order
        self.vocab = vocab or target.vocab
        self.skill = skill
        self.counts = {}
        # 40k tokens at order 1 covers 64 contexts ~625 times each; at order 2
        # the context space is 4096 and this would be hopelessly sparse, which is
        # exactly why production drafts are trained, not counted
        n = int(max(0.0, min(1.0, skill)) * 40000)
        if corpus is None and n:
            corpus = target.generate_corpus(n, seed=target.seed + 17)
        if corpus:
            self.fit(corpus)
        self.calls = 0

    def fit(self, tokens):
        ctx = []
        for tok in tokens:
            key = tuple(ctx[-self.order:]) if self.order else ()
            self.counts.setdefault(key, {}).setdefault(tok, 0)
            self.counts[key][tok] += 1
            ctx.append(tok)
        return len(self.counts)

    def dist(self, context):
        self.calls += 1
        key = tuple(context[-self.order:]) if self.order else ()
        row = self.counts.get(key)
        if not row:
            return [1.0 / self.vocab] * self.vocab
        total = float(sum(row.values())) + 1.0
        out = [1.0 / total] * self.vocab
        for tok, c in row.items():
            out[tok] = (c + 1.0) / total
        return out

    def propose(self, context, k):
        """Top-k proposals, like a real draft model's beam of K tokens."""
        d = self.dist(context)
        order = sorted(range(len(d)), key=lambda v: -d[v])
        return order[:k]


def softmax(logits, temp=1.0):
    m = max(logits)
    exps = [math.exp((x - m) / max(1e-6, temp)) for x in logits]
    z = sum(exps) or 1.0
    return [e / z for e in exps]


def sample_from(dist, seed, tick):
    r = unit_float("smp", seed, tick)
    acc = 0.0
    for i, p in enumerate(dist):
        acc += p
        if r <= acc:
            return i
    return len(dist) - 1
