"""Per-layer expert cache.

Three policies, because the difference between them is the whole point:

* ``lru``      - react to what was just used. Simple, and it thrashes when the
                 working set is one token wide.
* ``pinned``   - keep the globally hottest experts resident, never evict.
* ``admission``- LRU plus prefetch-aware admission: a predicted expert is only
                 inserted when the predictor is confident, so one-off
                 predictions do not evict the genuinely hot set. This is the fix
                 for "prefetching made it slower".
"""
from collections import OrderedDict

POLICIES = ("lru", "pinned", "admission")


class LayerCache(object):
    def __init__(self, layer, capacity, policy="lru", hot=None):
        self.layer = layer
        self.capacity = max(0, int(capacity))
        self.policy = policy
        self._slots = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.prefetched = 0
        self.evictions = 0
        if policy == "pinned" and hot:
            for e in list(hot)[: self.capacity]:
                self._slots[e] = True

    def has(self, expert):
        return expert in self._slots

    def touch(self, expert):
        if expert in self._slots:
            self._slots.move_to_end(expert)
            return True
        return False

    def insert(self, expert, confident=True):
        if self.capacity <= 0:
            return False
        if expert in self._slots:
            self._slots.move_to_end(expert)
            return False
        if self.policy == "admission" and not confident:
            return False
        if len(self._slots) >= self.capacity:
            if self.policy == "pinned":
                return False
            self._slots.popitem(last=False)
            self.evictions += 1
        self._slots[expert] = True
        return True

    def access(self, expert):
        """Synchronous access: hit or miss, then insert (LRU semantics)."""
        if self.touch(expert):
            self.hits += 1
            return True
        self.misses += 1
        self.insert(expert)
        return False

    def prefetch(self, expert, confident=True):
        if self.has(expert):
            return False
        if self.insert(expert, confident):
            self.prefetched += 1
            return True
        return False

    @property
    def resident(self):
        return len(self._slots)

    def stats(self):
        total = self.hits + self.misses
        return {
            "layer": self.layer,
            "capacity": self.capacity,
            "resident": self.resident,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
            "prefetched": self.prefetched,
            "evictions": self.evictions,
        }


class ExpertCache(object):
    def __init__(self, spec, capacity_slots, policy="lru", per_layer_hot=None):
        self.spec = spec
        per_layer = max(0, int(capacity_slots) // max(1, spec.n_moe_layers))
        per_layer = min(per_layer, spec.n_experts)
        hot = per_layer_hot or {}
        self.layers = {}
        for layer in range(spec.n_dense_layers, spec.n_layers):
            self.layers[layer] = LayerCache(layer, per_layer, policy, hot.get(layer))

    def access(self, layer, expert):
        return self.layers[layer].access(expert)

    def prefetch(self, layer, expert, confident=True):
        return self.layers[layer].prefetch(expert, confident)

    @property
    def capacity_slots(self):
        return sum(c.capacity for c in self.layers.values())

    def stats(self):
        rows = [c.stats() for c in self.layers.values()]
        hits = sum(r["hits"] for r in rows)
        misses = sum(r["misses"] for r in rows)
        total = hits + misses
        return {
            "policy": next(iter(self.layers.values())).policy if self.layers else "lru",
            "capacity_slots": self.capacity_slots,
            "per_layer": (self.capacity_slots // len(self.layers)) if self.layers else 0,
            "hits": hits,
            "misses": misses,
            "hit_rate": round(hits / total, 4) if total else 0.0,
            "prefetched": sum(r["prefetched"] for r in rows),
            "evictions": sum(r["evictions"] for r in rows),
            "layers": rows,
        }


def rank_hot(spec, traffic, capacity_slots):
    """Global top-N expert ids per layer by measured traffic (for 'pinned')."""
    per_layer = max(0, int(capacity_slots) // max(1, spec.n_moe_layers))
    hot = {}
    for layer, counts in traffic.items():
        order = sorted(range(len(counts)), key=lambda e: -counts[e])
        hot[layer] = tuple(order[: min(per_layer, len(order))])
    return hot
