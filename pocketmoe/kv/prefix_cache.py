"""Prefix reuse for multi-turn agents.

An agent turn appends the tool result to the same conversation. Re-computing the
KV of the unchanged prefix is pure waste, and on device it is the difference
between a 2 s and a 400 ms turn. The cache key is a rolling hash over token
blocks, so two sequences that share a system prompt share blocks.

Reported number is ``reuse_ratio``: fraction of blocks across all turns that
were already resident because of a previous turn.
"""
from ..core.rng import fnv1a_32


class PrefixCache(object):
    def __init__(self, block_size=16):
        self.block_size = block_size
        self.blocks = {}          # hash -> refcount
        self.lookups = 0
        self.hits = 0
        self.inserted = 0

    def _keys(self, tokens):
        keys = []
        for i in range(0, len(tokens), self.block_size):
            chunk = tokens[i:i + self.block_size]
            keys.append(fnv1a_32("blk", *chunk))
        return keys

    def add_turn(self, tokens):
        """Register a new turn's token sequence, return reuse statistics."""
        return self.add(tokens)

    def add(self, tokens):
        keys = self._keys(tokens)
        reused = 0
        for k in keys:
            self.lookups += 1
            if k in self.blocks:
                self.hits += 1
                self.blocks[k] += 1
                reused += 1
            else:
                self.blocks[k] = 1
                self.inserted += 1
        return {"blocks": len(keys), "reused": reused,
                "reuse_ratio": round(reused / len(keys), 4) if keys else 0.0}

    def describe(self):
        return {
            "tracked_blocks": len(self.blocks),
            "lookups": self.lookups,
            "hits": self.hits,
            "hit_rate": round(self.hits / self.lookups, 4) if self.lookups else 0.0,
            "inserted": self.inserted,
            "block_size": self.block_size,
        }


def simulate_turns(turns, tokens_per_turn, shared_prefix=64, block_size=16, seed=0):
    """Shared system prompt + growing conversation, like a real agent session.

    Turn i has ``shared_prefix`` common tokens, ``i * tokens_per_turn`` tokens of
    accumulated history, and ``tokens_per_turn`` new tokens.
    """
    cache = PrefixCache(block_size)
    prefix = [fnv1a_32("sys", seed, i) % 100000 for i in range(shared_prefix)]
    rows = []
    history = list(prefix)
    for turn in range(turns):
        new = [fnv1a_32("t", seed, turn, i) % 100000 for i in range(tokens_per_turn)]
        seq = history + new
        stats = cache.add(seq)
        stats["turn"] = turn
        stats["tokens"] = len(seq)
        rows.append(stats)
        history = seq
    overall = sum(r["reused"] for r in rows), sum(r["blocks"] for r in rows)
    return {
        "turns": rows,
        "total_blocks": overall[1],
        "total_reused": overall[0],
        "reuse_ratio": round(overall[0] / overall[1], 4) if overall[1] else 0.0,
        "cache": cache.describe(),
    }
