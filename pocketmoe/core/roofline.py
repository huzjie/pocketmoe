"""Decode-step cost model: compute, flash IO, KV traffic, and their overlap.

Per generated token, for one sequence:

    compute_s   = 2 * active_params / effective_flops
    kv_dram_s   = kv_bytes(ctx) / dram_bw          (read the whole cache once)
    pipe_s      = max(compute_s, kv_dram_s)        (they share the memory pipe)
    miss        = routed_slots * (1 - hit^batch)
    io_s        = miss * expert_bytes / flash_bw
    hidden      = min(io_s, pipe_s * prefetch_accuracy)
    tok/s       = 1 / (pipe_s + io_s - hidden)

Why ``hit^batch``: with a batch of B sequences an expert slot only misses if it
misses for *every* sequence in the batch, so batching dedupes expert loads. That
is the mechanism behind "batch 4 is not 4x the IO".

``prefetch_accuracy`` is the fraction of the IO that the scheduler actually
manages to issue early enough to overlap. A perfect predictor (1.0) hides IO up
to the length of the compute window; LES 1.0 without lookahead lands near 0.75
and the gap is exactly what native prefetch routing buys (see docs/05).
"""
from dataclasses import dataclass

from .quant import get as get_quant


@dataclass
class StepCost:
    compute_s: float
    kv_dram_s: float
    pipe_s: float
    io_s: float
    hidden_io_s: float
    exposed_io_s: float
    total_s: float
    tok_per_s: float
    hit_rate: float
    miss_experts: float
    miss_bytes: float
    expert_bytes: int
    cold_expert_bytes: int
    bound: str

    def describe(self):
        return {
            "compute_ms": round(self.compute_s * 1e3, 3),
            "kv_dram_ms": round(self.kv_dram_s * 1e3, 3),
            "pipe_ms": round(self.pipe_s * 1e3, 3),
            "io_ms": round(self.io_s * 1e3, 3),
            "hidden_io_ms": round(self.hidden_io_s * 1e3, 3),
            "exposed_io_ms": round(self.exposed_io_s * 1e3, 3),
            "total_ms": round(self.total_s * 1e3, 3),
            "tok_per_s": round(self.tok_per_s, 3),
            "hit_rate": round(self.hit_rate, 4),
            "miss_experts": round(self.miss_experts, 2),
            "miss_mib": round(self.miss_bytes / 1048576.0, 2),
            "expert_kib": round(self.expert_bytes / 1024.0, 1),
            "cold_kib": round(self.cold_expert_bytes / 1024.0, 1),
            "bound": self.bound,
        }


def decode_step(spec, quant, device, hit_rate=1.0, prefetch_accuracy=1.0,
                ctx=4096, kv_bits=8, batch=1, cold_quant=None):
    """One decode step.

    ``quant``      format of the *resident* (hot) experts, sets the hot pool size
    ``cold_quant`` format of the *streamed* experts; defaults to ``quant``.
                   Setting int2 here is the mixed-precision trick: a 4-bit hot
                   set plus 2-bit cold copy roughly halves the IO bytes per miss
                   and is what makes 30 tok/s at 3 GiB arithmetically possible.
    """
    q = get_quant(quant)
    cold = get_quant(cold_quant) if cold_quant else q
    expert_bytes = q.bytes_for(spec.expert_params)
    cold_expert_bytes = cold.bytes_for(spec.expert_params)

    compute_s = 2.0 * spec.active_params_per_token() * batch / float(device.compute_flops)
    kv_dram_s = spec.kv_bytes(ctx, kv_bits) / float(device.dram_bw)
    pipe_s = max(compute_s, kv_dram_s)

    slots = spec.routed_expert_slots()
    # probability that a slot misses for at least one sequence in the batch
    miss_ratio = 1.0 - float(hit_rate) ** int(max(1, batch))
    miss_experts = slots * miss_ratio
    miss_bytes = miss_experts * cold_expert_bytes
    io_s = miss_bytes / float(device.flash_bw)

    hidden = min(io_s, pipe_s * max(0.0, min(1.0, prefetch_accuracy)))
    exposed = io_s - hidden
    total = pipe_s + exposed

    if compute_s >= max(kv_dram_s, io_s):
        bound = "compute"
    elif kv_dram_s >= io_s:
        bound = "kv-dram"
    else:
        bound = "flash-io"

    return StepCost(compute_s, kv_dram_s, pipe_s, io_s, hidden, exposed, total,
                    1.0 / total if total > 0 else 0.0, hit_rate, miss_experts,
                    miss_bytes, expert_bytes, cold_expert_bytes, bound)


def tok_per_s(*args, **kwargs):
    return decode_step(*args, **kwargs).tok_per_s


def hit_rate_for_target(spec, quant, device, target_tps, prefetch_accuracy=1.0,
                        ctx=4096, kv_bits=8, batch=1, cold_quant=None, tol=1e-4):
    """Invert the model: what expert hit rate does a target speed require?

    Monotone in hit_rate (more hits -> less IO), so bisection is exact enough.
    """
    def tps(h):
        return tok_per_s(spec, quant, device, h, prefetch_accuracy, ctx, kv_bits,
                         batch, cold_quant)

    if tps(1.0) < target_tps:
        return None
    if tps(0.0) >= target_tps:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if tps(mid) >= target_tps:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return hi


def io_budget_bytes(device, target_tps):
    """How many bytes per token the flash can hand over at a target rate."""
    return device.flash_bw / float(target_tps)


def sweep_hit_rate(spec, quant, device, points=None, **kwargs):
    points = points if points is not None else [i / 20.0 for i in range(21)]
    out = []
    for h in points:
        c = decode_step(spec, quant, device, h, **kwargs)
        out.append((round(h, 3), round(c.tok_per_s, 3), c.bound))
    return out
