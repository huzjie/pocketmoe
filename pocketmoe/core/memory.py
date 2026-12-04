"""The budget equation.

For a fixed RSS cap B, in a given quantisation q:

    fixed   = embedding + lm_head + attention + dense MLP + shared experts + routers
    kv      = 2 * kv_dim * L * ctx * kv_bytes            (see spec.kv_bytes)
    reserve = scratch + runtime + B * headroom
    hot     = B - fixed - kv - reserve                    (what is left for experts)
    pinned  = floor(hot / expert_bytes)                   (experts that can stay)
    rho     = pinned / (n_moe_layers * n_experts)         (residency)

Residency is not hit rate. Routing traffic is skewed, so the pinned top-rho
experts absorb far more than rho of the traffic. ``zipf_coverage`` quantifies
that, and ``implied_skew`` goes the other way: given the published speed, what
skew must the router have (or what hit rate must your policy reach by other
means, e.g. prefetch-aware admission)?
"""
from dataclasses import dataclass, field

from .quant import get as get_quant
from .units import GB, fmt_bytes


@dataclass
class BudgetPlan:
    spec_name: str
    quant: str
    device: str
    rss_budget: int
    fixed_bytes: int
    kv_bytes: int
    scratch_bytes: int
    runtime_bytes: int
    headroom_bytes: int
    hot_bytes: int
    expert_bytes: int
    pinned_experts: int
    total_experts: int
    residency: float
    fits: bool
    ctx: int
    kv_bits: int
    warnings: list = field(default_factory=list)

    @property
    def used_bytes(self):
        return (self.fixed_bytes + self.kv_bytes + self.scratch_bytes
                + self.runtime_bytes + self.headroom_bytes
                + self.pinned_experts * self.expert_bytes)

    @property
    def spare_bytes(self):
        return self.rss_budget - self.used_bytes

    def describe(self):
        return {
            "spec": self.spec_name,
            "quant": self.quant,
            "device": self.device,
            "rss_budget": fmt_bytes(self.rss_budget),
            "fixed": fmt_bytes(self.fixed_bytes),
            "kv": fmt_bytes(self.kv_bytes),
            "scratch": fmt_bytes(self.scratch_bytes),
            "runtime": fmt_bytes(self.runtime_bytes),
            "headroom": fmt_bytes(self.headroom_bytes),
            "hot_pool": fmt_bytes(self.hot_bytes),
            "expert": fmt_bytes(self.expert_bytes),
            "pinned_experts": self.pinned_experts,
            "total_experts": self.total_experts,
            "residency_pct": round(100.0 * self.residency, 2),
            "spare": fmt_bytes(self.spare_bytes),
            "fits": self.fits,
            "warnings": list(self.warnings),
        }


def fixed_weight_bytes(spec, quant, embed_resident=True):
    q = get_quant(quant)
    fixed = 0
    fixed += spec.n_layers * spec.attn_params_per_layer
    fixed += spec.n_dense_layers * spec.dense_ffn_params
    fixed += spec.shared_expert_params()
    fixed += spec.n_moe_layers * spec.router_params_per_moe_layer
    if embed_resident:
        fixed += spec.embed_params + spec.lm_head_params
    return q.bytes_for(fixed)


def plan(spec, quant="q4_k_m", device=None, ctx=8192, kv_bits=8,
         scratch_mb=192, runtime_mb=96, headroom_ratio=0.06,
         embed_resident=True, rss_bytes=None):
    from .devices import get as get_device
    dev = get_device(device) if device is not None else None
    rss = int(rss_bytes if rss_bytes is not None else (dev.rss_budget if dev else 3 * GB))
    q = get_quant(quant)

    fixed = fixed_weight_bytes(spec, quant, embed_resident)
    kv = spec.kv_bytes(ctx, kv_bits)
    scratch = int(scratch_mb * 1024 * 1024)
    runtime = int(runtime_mb * 1024 * 1024)
    headroom = int(rss * headroom_ratio)

    hot = rss - fixed - kv - scratch - runtime - headroom
    expert_bytes = q.bytes_for(spec.expert_params)
    pinned = max(0, hot // expert_bytes) if hot > 0 else 0
    total = spec.total_routed_experts()
    residency = min(1.0, pinned / float(total)) if total else 0.0

    warnings = []
    if hot <= 0:
        warnings.append("fixed cost alone exceeds the budget: no expert can be pinned")
    if kv > rss * 0.5:
        warnings.append("KV cache is over half the budget - shorten ctx or quantise KV")
    if residency < 0.15:
        warnings.append("residency under 15%%: every token is a flash storm, expect <5 tok/s")
    if q.quality_delta > 0.04:
        warnings.append("format %s costs %.1f%% capability; verify on your eval set" % (q.name, 100 * q.quality_delta))

    return BudgetPlan(
        spec_name=spec.name, quant=q.name,
        device=(dev.name if dev else "custom"), rss_budget=rss,
        fixed_bytes=fixed, kv_bytes=kv, scratch_bytes=scratch,
        runtime_bytes=runtime, headroom_bytes=headroom, hot_bytes=max(0, hot),
        expert_bytes=expert_bytes, pinned_experts=pinned, total_experts=total,
        residency=residency, fits=hot > 0, ctx=ctx, kv_bits=kv_bits,
        warnings=warnings,
    )


def zipf_coverage(p, n, s):
    """Traffic share absorbed by the top ``p`` fraction of n experts, Zipf(s).

    The granularity matters: pinning happens **per layer**, against that layer's
    160 experts, not against all 4320 slots at once. Running this over 4320 makes
    every cache look great (top 22% of a 4320-long Zipf already covers ~93%),
    which is exactly the modelling mistake that produces a rosy, wrong plan.
    """
    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    k = max(1, int(round(p * n)))
    num = sum(1.0 / (i ** s) for i in range(1, k + 1))
    den = sum(1.0 / (i ** s) for i in range(1, n + 1))
    return num / den


def hit_rate_from_residency(residency, n_per_layer=160, skew=1.5):
    """Residency -> hit rate. This, not residency alone, drives tok/s."""
    return zipf_coverage(residency, n_per_layer, skew)


def coverage_curve(residency, n=160, skews=(1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5)):
    """One table that answers 'is my cache policy enough?' for every skew."""
    return [(s, round(zipf_coverage(residency, n, s), 4)) for s in skews]


def implied_skew(residency, n=160, target_hit=0.86, grid=None):
    """Smallest Zipf exponent whose top-residency coverage reaches target_hit.

    If this comes out above ~1.8 the honest reading is not "routing must be that
    skewed" but "pinning alone will not get you there - you need prefetch-aware
    admission, mixed-precision cold experts, or both".
    """
    if target_hit <= 0:
        return 1.0
    grid = grid or [1.0 + 0.05 * i for i in range(61)]  # 1.00 .. 4.00
    for s in grid:
        if zipf_coverage(residency, n, s) >= target_hit:
            return round(s, 2)
    return None


def kv_table(spec, ctxs=(4096, 32768, 131072, 524288), bitss=(16, 8, 4)):
    """KV size matrix. The reason 512K context is a paging problem, not a cache."""
    rows = []
    for ctx in ctxs:
        row = {"ctx": ctx}
        for b in bitss:
            row["kv%d" % b] = spec.kv_bytes(ctx, b)
        rows.append(row)
    return rows


def max_ctx_for_budget(spec, budget_bytes, kv_bits=8):
    """Largest context whose KV alone still fits ``budget_bytes``."""
    per_token = 2 * spec.kv_dim * spec.n_layers * (kv_bits / 8.0)
    return int(budget_bytes // per_token) if per_token else 0
