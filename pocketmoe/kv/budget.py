"""Picking a context length and KV precision that actually fit."""
from ..core.memory import plan
from .quant_kv import estimate, recommend


def feasible_contexts(spec, quant, device, lengths=(4096, 8192, 32768, 131072, 524288),
                      bits_opts=(16, 8, 4, 2), rss_bytes=None, scratch_mb=192):
    """For every (ctx, bits) pair: does it fit, and what does it cost in quality?"""
    rows = []
    for ctx in lengths:
        for bits in bits_opts:
            p = plan(spec, quant, device, ctx=ctx, kv_bits=bits,
                     scratch_mb=scratch_mb, rss_bytes=rss_bytes)
            rows.append({
                "ctx": ctx,
                "kv_bits": bits,
                "kv_bytes": p.kv_bytes,
                "fits": p.fits,
                "residency": round(p.residency, 4),
                "pinned_experts": p.pinned_experts,
                "tv_bound": estimate(bits, spec.head_dim).softmax_tv_bound,
            })
    return rows


def best(spec, quant, device, lengths=(4096, 8192, 32768, 131072, 524288),
         min_residency=0.15, max_tv_bound=0.10, rss_bytes=None):
    """Longest context whose KV still leaves room to pin experts *at usable precision*.

    Two filters, in this order, because they answer different questions:
    ``min_residency`` keeps enough expert slots pinned for the hit rate to be worth
    anything, and ``max_tv_bound`` throws out KV formats whose quantisation error
    swamps the logits. Without the second filter the winner is always 2-bit at the
    longest context, which fits but is not a configuration anyone should ship.
    """
    best_row = None
    for row in feasible_contexts(spec, quant, device, lengths, rss_bytes=rss_bytes):
        if not row["fits"] or row["residency"] < min_residency:
            continue
        if row["tv_bound"] > max_tv_bound:
            continue
        if best_row is None or row["ctx"] > best_row["ctx"]:
            best_row = row
    return best_row


def recommend_kv(spec, device, ctx, quant="q4_k_m"):
    """KV precision recommendation given whatever budget is left after weights."""
    p = plan(spec, quant, device, ctx=ctx, kv_bits=16)
    left = max(0, p.rss_budget - p.fixed_bytes - p.scratch_bytes - p.runtime_bytes)
    return recommend(left, spec, ctx)
