"""KV quantisation error model.

Quantising the KV cache is not the same trade as quantising weights: attention
scores are a dot product, so a relative error of eps on K shows up as roughly
eps * sqrt(d) on the logits before temperature. The numbers here are for planning
(does int4 KV change the answer?), not for certification - the eval harness in
``pocketmoe.eval`` is what actually measures the damage on your tasks.
"""
from dataclasses import dataclass

BITS = {
    16: {"name": "bf16", "step": 0.0, "note": "reference"},
    8: {"name": "int8-per-channel", "step": 1.0 / 127.0, "note": "near-lossless"},
    4: {"name": "int4-group32", "step": 1.0 / 15.0, "note": "half the bytes, visible drift past 32K"},
    2: {"name": "int2-group32", "step": 1.0 / 3.0, "note": "only for evicted/compressed blocks"},
}


@dataclass
class KVQuantEstimate:
    bits: int
    relative_error: float
    logit_perturbation: float
    softmax_tv_bound: float
    note: str

    def describe(self):
        return {
            "bits": self.bits,
            "relative_error": round(self.relative_error, 5),
            "logit_perturbation": round(self.logit_perturbation, 4),
            "softmax_tv_bound": round(self.softmax_tv_bound, 4),
            "note": self.note,
        }


def estimate(bits, head_dim=128, temp=1.0):
    """Uniform-quantisation error -> logit noise -> total-variation bound.

    step is half-ulp for symmetric quantisation; error std assumed uniform, so
    std = step / sqrt(12). Dot product over head_dim dimensions multiplies by
    sqrt(head_dim). The softmax TV bound is the usual
    ``TV <= 0.5 * max|delta_logit|`` (Pinsker gives a looser sqrt version).
    """
    if bits not in BITS:
        raise KeyError("unsupported kv bits %r (have %s)" % (bits, sorted(BITS)))
    info = BITS[bits]
    step = info["step"]
    rel = 0.0 if step == 0 else (step / 2.0) / (1.0 if step else 1.0)
    std = 0.0 if step == 0 else step / (12 ** 0.5)
    logit_delta = std * (head_dim ** 0.5) / max(1e-6, temp)
    tv = min(1.0, 0.5 * 1.96 * logit_delta)  # 95% interval half-width
    return KVQuantEstimate(bits, rel, logit_delta, tv, info["note"])


def table(head_dim=128, temps=(0.6, 1.0)):
    """One row per (bits, temperature). The temperature belongs in the row: the
    error is a function of both, and dropping it makes two different rows look
    like a duplicate."""
    rows = []
    for bits in sorted(BITS):
        for temp in temps:
            row = estimate(bits, head_dim, temp).describe()
            row["temp"] = temp
            rows.append(row)
    return rows


def recommend(budget_bytes, spec, ctx, head_dim=None, candidates=(16, 8, 4, 2)):
    """Largest KV precision whose full-context cache fits the budget."""
    head_dim = head_dim or spec.head_dim
    for bits in candidates:
        if spec.kv_bytes(ctx, bits) <= budget_bytes:
            return {"bits": bits, "estimate": estimate(bits, head_dim).describe(),
                    "bytes": spec.kv_bytes(ctx, bits)}
    return {"bits": None, "estimate": None, "bytes": spec.kv_bytes(ctx, 2)}
