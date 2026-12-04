"""Layer-by-layer decode simulator.

This is the part that turns cache policy + prefetch accuracy into tok/s. The
analytic roofline (core.roofline) assumes one overlap window for the whole
token; this simulator does it layer by layer, which is what actually happens on
device and which exposes the difference between "predicted" and "predicted in
time".

Per layer L of one token:

    compute_L  = max(2 * active_params_per_layer / flops, kv_dram_L)
    misses_L   = routed experts not in cache
    io_L       = misses_L * cold_expert_bytes / flash_bw
    exposed_L  = accuracy * max(0, io_L - compute_L * depth) + (1 - accuracy) * io_L

    tok/s      = 1 / (sum(compute_L) + sum(exposed_L))      [per token]

A predicted miss only costs what does not fit in the compute window; an
unpredicted miss costs the whole read. That is the entire economic argument for
prefetching, in one line.

Note on the division by token count: an early version returned ``1 / total``
where ``total`` was summed over all simulated tokens, so the reported tok/s fell
by 8x when the run length went from 1 to 8. If a simulator's throughput depends
on how long you ran it, you are measuring the simulator, not the device.
"""
from dataclasses import dataclass

from ..core.quant import get as get_quant
from .cache import ExpertCache, rank_hot
from .router import Router
from .stream import TokenStream


@dataclass
class SimResult:
    tok_per_s: float
    compute_ms: float
    exposed_ms: float
    io_ms: float
    hidden_ms: float
    hit_rate: float
    prefetch_accuracy: float
    miss_experts_per_token: float
    io_mib_per_token: float
    bound: str
    cache: dict
    tokens: int

    def describe(self):
        return {
            "tok_per_s": round(self.tok_per_s, 3),
            "compute_ms": round(self.compute_ms, 3),
            "exposed_ms": round(self.exposed_ms, 3),
            "io_ms": round(self.io_ms, 3),
            "hidden_ms": round(self.hidden_ms, 3),
            "hit_rate": round(self.hit_rate, 4),
            "prefetch_accuracy": round(self.prefetch_accuracy, 4),
            "miss_experts_per_token": round(self.miss_experts_per_token, 2),
            "io_mib_per_token": round(self.io_mib_per_token, 2),
            "bound": self.bound,
            "tokens": self.tokens,
            "cache": {k: v for k, v in self.cache.items() if k != "layers"},
        }


def simulate(spec, quant="q4_k_m", device=None, capacity_slots=0, policy="lru",
             prefetcher=None, profile=None, tokens=16, ctx=4096, kv_bits=8,
             batch=1, seed=0, bias_decay=1.5, cold_quant=None, warmup=None,
             stream=None):
    """Run ``tokens`` synthetic decode steps through router + cache + scheduler."""
    from ..core.devices import get as get_device
    dev = get_device(device) if device is not None else None
    if dev is None:
        raise ValueError("device is required")
    q = get_quant(quant)
    cold = get_quant(cold_quant) if cold_quant else q
    cold_bytes = cold.bytes_for(spec.expert_params)

    stream = stream or TokenStream(seed=seed)
    router = Router(spec, seed=seed, bias_decay=bias_decay)
    total_tokens = tokens + (warmup if warmup is not None else max(8, tokens))
    trace = stream.items(total_tokens)
    warm = len(trace) - tokens

    acc = profile.accuracy if profile is not None else 0.0
    depth = profile.overlap_depth if profile is not None else 1.0

    # warm-up: fill the traffic table and train the predictor, no measurement
    prev = prev_topic = None
    for tok in trace[:warm]:
        for layer in range(spec.n_dense_layers, spec.n_layers):
            d = router.route_layer(layer, tok.token_id, tok.pos, tok.topic)
            if prefetcher is not None:
                prefetcher.observe(layer, tok.token_id, d.experts, prev, tok.pos,
                                   tok.topic, prev_topic)
        prev, prev_topic = tok.token_id, tok.topic

    if policy == "pinned":
        hot = rank_hot(spec, router.traffic, capacity_slots)
    else:
        hot = {}
    cache = ExpertCache(spec, capacity_slots, policy, per_layer_hot=hot)
    for layer, experts in hot.items():
        for e in experts:
            cache.prefetch(layer, e, confident=True)

    compute_layer = max(
        (2.0 * spec.active_params_per_token() / float(dev.compute_flops)) / spec.n_layers,
        (spec.kv_bytes(ctx, kv_bits) / float(dev.dram_bw)) / spec.n_layers,
    ) * batch

    total_compute = total_io = total_hidden = total_exposed = 0.0
    total_misses = 0
    total_miss_bytes = 0
    prev = prev_topic = None

    for tok in trace[warm:]:
        for layer in range(spec.n_dense_layers, spec.n_layers):
            if prefetcher is not None:
                for e in prefetcher.predict(layer, tok.token_id, prev, tok.pos,
                                            tok.topic, prev_topic):
                    cache.prefetch(layer, e, confident=True)
            d = router.route_layer(layer, tok.token_id, tok.pos, tok.topic)
            misses = 0
            for e in d.experts:
                if not cache.access(layer, e):
                    misses += 1
            if prefetcher is not None:
                prefetcher.observe(layer, tok.token_id, d.experts, prev, tok.pos,
                                   tok.topic, prev_topic)
            io = misses * cold_bytes * batch / float(dev.flash_bw)
            hidden = acc * min(io, compute_layer * depth)
            total_compute += compute_layer
            total_io += io
            total_hidden += hidden
            total_exposed += io - hidden
            total_misses += misses
            total_miss_bytes += misses * cold_bytes * batch
        prev, prev_topic = tok.token_id, tok.topic

    measured = max(1, tokens)
    per_token_total = (total_compute + total_exposed) / measured
    stats = cache.stats()
    if total_compute >= total_io:
        bound = "compute"
    elif total_exposed > total_compute * 0.25:
        bound = "flash-io"
    else:
        bound = "mixed"

    return SimResult(
        tok_per_s=(1.0 / per_token_total) if per_token_total > 0 else 0.0,
        compute_ms=total_compute / measured * 1e3,
        exposed_ms=total_exposed / measured * 1e3,
        io_ms=total_io / measured * 1e3,
        hidden_ms=total_hidden / measured * 1e3,
        hit_rate=stats["hit_rate"],
        prefetch_accuracy=acc,
        miss_experts_per_token=total_misses / float(measured),
        io_mib_per_token=total_miss_bytes / 1048576.0 / measured,
        bound=bound,
        cache=stats,
        tokens=measured,
    )


def compare_policies(spec, quant, device, capacity_slots, tokens=8, **kwargs):
    """No-prefetch vs frequency vs LES vs native, same cache budget."""
    from .les import LES_10, NATIVE, NO_PREFETCH
    from .prefetch import CentroidPrefetcher

    rows = []
    for label, factory, profile, policy in (
        ("no-prefetch", None, NO_PREFETCH, "pinned"),
        ("les-1.0", lambda: CentroidPrefetcher(spec, mode="les"), LES_10, "admission"),
        ("native", lambda: CentroidPrefetcher(spec, mode="native"), NATIVE, "admission"),
    ):
        res = simulate(spec, quant, device, capacity_slots, policy=policy,
                       prefetcher=(factory() if factory else None), profile=profile,
                       tokens=tokens, **kwargs)
        rows.append({"name": label, "policy": policy,
                     "tok_per_s": round(res.tok_per_s, 3),
                     "hit_rate": round(res.hit_rate, 4),
                     "io_mib_per_token": round(res.io_mib_per_token, 2),
                     "exposed_ms": round(res.exposed_ms, 3),
                     "prefetched": res.cache.get("prefetched", 0),
                     "bound": res.bound,
                     "prefetch_accuracy": round(res.prefetch_accuracy, 4)})
    base = rows[0]["tok_per_s"] or 1e-9
    for r in rows:
        r["speedup_vs_none"] = round(r["tok_per_s"] / base, 3)
    native = rows[2]["tok_per_s"]
    les = rows[1]["tok_per_s"] or 1e-9
    return {"rows": rows, "native_vs_les_pct": round(100 * (native / les - 1.0), 2)}
