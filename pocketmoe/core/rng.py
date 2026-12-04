"""Deterministic randomness.

Two layers:
  * fnv1a_32 / hash_u32  -- stable across processes, platforms and versions.
    Use these whenever a decision must be reproducible from (seed, kind, tick).
  * Rng                  -- thin wrapper over random.Random for sampling.

The rule that keeps experiments honest: anything that represents a *property*
of the world (does this task succeed? which expert was routed?) must be a pure
function of the seed via fnv1a. random.Random is only for shuffling order.
"""
import random

FNV_OFFSET = 2166136261
FNV_PRIME = 16777619
MASK32 = 0xFFFFFFFF


def fnv1a_32(*parts):
    """FNV-1a over the parts, joined by unit separator, then finalised.

    The finaliser is not optional. Raw FNV-1a avalanches badly on the *last*
    byte: hashing ("act", 0, "t1", 0) and ("act", 0, "t1", 1) produced 0.988 and
    0.984, so consecutive ticks were nearly the same draw and a retry loop looked
    like a deterministic loop. A murmur-style final mix costs two multiplies.
    """
    h = FNV_OFFSET
    text = "\x1f".join(str(p) for p in parts)
    for ch in text:
        h ^= ord(ch) & 0xFF
        h = (h * FNV_PRIME) & MASK32
    return _finalize(h)


def _finalize(h):
    h ^= h >> 16
    h = (h * 0x7FEB352D) & MASK32
    h ^= h >> 15
    h = (h * 0x846CA68B) & MASK32
    h ^= h >> 16
    return h & MASK32


def hash_u32(*parts):
    return fnv1a_32(*parts)


def unit_float(*parts):
    """Deterministic float in [0, 1) from arbitrary parts."""
    return fnv1a_32(*parts) / float(MASK32 + 1)


def coin(p, *parts):
    """Deterministic Bernoulli(p)."""
    return unit_float(*parts) < p


def weighted_pick(items, weights, *parts):
    """Deterministic weighted choice. items/weights are parallel sequences."""
    total = float(sum(weights))
    if total <= 0:
        return items[0] if items else None
    r = unit_float(*parts) * total
    acc = 0.0
    for item, w in zip(items, weights):
        acc += w
        if r <= acc:
            return item
    return items[-1]


class Rng(object):
    """Seeded RNG. Seeding goes through fnv1a so string seeds are portable."""

    def __init__(self, seed=0):
        if isinstance(seed, str):
            seed = fnv1a_32(seed)
        self.seed = int(seed)
        self._r = random.Random(self.seed)

    def random(self):
        return self._r.random()

    def uniform(self, lo, hi):
        return lo + (hi - lo) * self._r.random()

    def randint(self, lo, hi):
        return self._r.randint(lo, hi)

    def choice(self, seq):
        return seq[self._r.randrange(len(seq))]

    def shuffle(self, seq):
        out = list(seq)
        self._r.shuffle(out)
        return out

    def coin(self, p):
        return self._r.random() < p

    def gauss(self, mu=0.0, sigma=1.0):
        return self._r.gauss(mu, sigma)

    def fork(self, label):
        return Rng(fnv1a_32(self.seed, label))
