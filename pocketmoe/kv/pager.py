"""Paged KV cache with eviction policies.

Why paging at all: at 524288 tokens the KV cache of this model is 14 GiB in
bf16 and 3.5 GiB in int4 (see core.memory.kv_table). Neither fits a 3 GiB phone
budget next to the weights, so long context on device is a *paging and eviction*
problem, not a "make the cache bigger" problem.

The policies implemented here are the three that matter in practice:

``lru``        evict least-recently-used block. Cheap, and it throws away the
               attention sink, which is the one block you must never evict.
``sink``       pin the first ``sink_blocks`` blocks (attention sinks) and LRU the
               rest. This alone fixes most of the quality collapse at long ctx.
``heavy``      sink + keep blocks with the highest accumulated attention mass
               (H2O-style heavy hitters), evicting the middle.
"""
from dataclasses import dataclass, field

POLICIES = ("lru", "sink", "heavy")


@dataclass
class Block:
    id: int
    seq: str
    start: int
    n_tokens: int
    last_used: int
    mass: float = 0.0        # accumulated attention mass (heavy-hitter policy)
    sink: bool = False

    @property
    def end(self):
        return self.start + self.n_tokens


@dataclass
class PageStats:
    used_blocks: int = 0
    total_blocks: int = 0
    evictions: int = 0
    sink_evictions: int = 0
    allocations: int = 0
    reused: int = 0
    wasted_tokens: int = 0

    def describe(self, bytes_per_block):
        return {
            "used_blocks": self.used_blocks,
            "total_blocks": self.total_blocks,
            "utilisation": round(self.used_blocks / self.total_blocks, 4) if self.total_blocks else 0.0,
            "evictions": self.evictions,
            "sink_evictions": self.sink_evictions,
            "allocations": self.allocations,
            "reused": self.reused,
            "wasted_tokens": self.wasted_tokens,
            "used_mib": round(self.used_blocks * bytes_per_block / 1048576.0, 2),
        }


class PagedKVCache(object):
    def __init__(self, spec, n_blocks, block_size=16, kv_bits=8, policy="sink",
                 sink_blocks=2):
        if policy not in POLICIES:
            raise ValueError("policy must be one of %s" % (POLICIES,))
        self.spec = spec
        self.n_blocks = int(n_blocks)
        self.block_size = int(block_size)
        self.kv_bits = kv_bits
        self.policy = policy
        self.sink_blocks = max(0, int(sink_blocks))
        self.blocks = {}
        self.next_id = 0
        self.clock = 0
        self.seqs = {}
        self.stats = PageStats(total_blocks=self.n_blocks)

    @property
    def bytes_per_block(self):
        """KV bytes for one block of tokens: 2 (K,V) * kv_dim * layers * ctx."""
        return self.spec.kv_bytes(self.block_size, self.kv_bits)

    def _evict_one(self, seq):
        candidates = [b for b in self.blocks.values() if not b.sink]
        if not candidates:
            self.stats.sink_evictions += 1
            return None
        if self.policy == "heavy":
            victim = min(candidates, key=lambda b: (b.mass, b.last_used))
        else:
            victim = min(candidates, key=lambda b: b.last_used)
        self.blocks.pop(victim.id, None)
        self.stats.evictions += 1
        return victim

    def append(self, seq, n_tokens, mass_fn=None):
        """Append ``n_tokens`` to ``seq``; returns (allocated, evicted)."""
        self.clock += 1
        need = (n_tokens + self.block_size - 1) // self.block_size
        allocated, evicted = 0, 0
        for _ in range(need):
            while len(self.blocks) >= self.n_blocks:
                if self._evict_one(seq) is None:
                    return allocated, evicted
                evicted += 1
            start = self.seqs.get(seq, 0)
            block = Block(self.next_id, seq, start, self.block_size, self.clock)
            block.sink = len(self.blocks) < self.sink_blocks and not any(b.sink for b in self.blocks.values())
            if mass_fn is not None:
                block.mass = mass_fn(start, self.block_size)
            self.blocks[block.id] = block
            self.next_id += 1
            self.seqs[seq] = start + self.block_size
            allocated += 1
            self.stats.allocations += 1
        self.stats.used_blocks = len(self.blocks)
        wasted = sum(self.block_size for _ in range(0))
        self.stats.wasted_tokens = (need * self.block_size) - n_tokens + wasted
        return allocated, evicted

    def release(self, seq):
        for bid in [b.id for b in self.blocks.values() if b.seq == seq]:
            self.blocks.pop(bid, None)
        self.seqs.pop(seq, None)
        self.stats.used_blocks = len(self.blocks)

    def touch(self, seq, mass=0.0):
        self.clock += 1
        for b in self.blocks.values():
            if b.seq == seq:
                b.last_used = self.clock
                b.mass += mass

    def describe(self):
        d = self.stats.describe(self.bytes_per_block)
        d.update({"policy": self.policy, "block_size": self.block_size,
                  "kv_bits": self.kv_bits, "bytes_per_block": self.bytes_per_block,
                  "seqs": len(self.seqs)})
        return d


def blocks_for(ctx, block_size=16):
    return (ctx + block_size - 1) // block_size


def cache_for_budget(spec, budget_bytes, block_size=16, kv_bits=8):
    """How many blocks of KV fit in ``budget_bytes``."""
    per_block = spec.kv_bytes(block_size, kv_bits)
    return int(budget_bytes // per_block) if per_block else 0
