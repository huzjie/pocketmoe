"""Quantisation formats: what a weight actually costs on disk and in RSS.

The bits-per-weight column is the *effective* number, i.e. weight bits plus the
amortised per-group scale/min overhead. That is the number that decides whether
a 15B model fits a 3 GiB budget; quoting "4 bit" and then multiplying by 15e9
is how people end up 30% off.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class QuantFormat:
    name: str
    weight_bits: float
    group_size: int
    scale_bits: float
    quality_delta: float      # relative score loss vs bf16, fraction
    runtimes: tuple
    note: str = ""

    @property
    def effective_bits(self):
        return self.weight_bits + self.scale_bits / float(self.group_size)

    @property
    def bytes_per_param(self):
        return self.effective_bits / 8.0

    def bytes_for(self, n_params):
        return int(n_params * self.bytes_per_param)

    def describe(self):
        return {
            "name": self.name,
            "effective_bits": round(self.effective_bits, 3),
            "bytes_per_param": round(self.bytes_per_param, 5),
            "quality_delta": self.quality_delta,
            "runtimes": list(self.runtimes),
            "note": self.note,
        }


REGISTRY = {
    "bf16": QuantFormat("bf16", 16.0, 64, 32.0, 0.0,
                        ("vllm", "sglang", "transformers", "mlx"),
                        "reference; 2 bytes per weight"),
    "fp16": QuantFormat("fp16", 16.0, 64, 32.0, 0.0,
                        ("vllm", "sglang", "transformers", "llama.cpp"),
                        "same footprint as bf16 on device"),
    "q8_0": QuantFormat("q8_0", 8.0, 32, 32.0, 0.004,
                        ("llama.cpp", "ollama", "mlx"),
                        "near-lossless, still too big for 15B on a phone"),
    "q6_k": QuantFormat("q6_k", 6.5, 256, 16.0, 0.010,
                        ("llama.cpp", "ollama"), "6.56 effective bits"),
    "q4_k_m": QuantFormat("q4_k_m", 4.5, 32, 16.0, 0.022,
                          ("llama.cpp", "ollama", "lmstudio"),
                          "the default '4 bit' people quote; 4.85 effective bits"),
    "gptq4": QuantFormat("gptq4", 4.0, 128, 16.0, 0.020,
                         ("vllm", "sglang", "transformers"), "activation-aware 4 bit"),
    "awq4": QuantFormat("awq4", 4.0, 128, 16.0, 0.018,
                        ("vllm", "sglang"), "salient-channel scaling"),
    "mlx4": QuantFormat("mlx4", 4.0, 64, 16.0, 0.021,
                        ("mlx", "mlx-vlm"), "Apple Silicon 4 bit, group 64"),
    "q3_gud": QuantFormat("q3_gud", 3.2, 32, 16.0, 0.045,
                          ("llama.cpp-omni",), "3.7 effective bits; quality starts to move"),
    "int2": QuantFormat("int2", 2.0, 32, 16.0, 0.120,
                        ("custom",), "only viable for experts with high hit rate"),
}


def get(name):
    if isinstance(name, QuantFormat):
        return name
    if name not in REGISTRY:
        raise KeyError("unknown quant %r (have: %s)" % (name, ", ".join(sorted(REGISTRY))))
    return REGISTRY[name]


def listing():
    return [REGISTRY[k].describe() for k in sorted(REGISTRY)]


def best_fit(n_params, budget_bytes, cands=None):
    """Pick the highest-quality format whose weights fit ``budget_bytes``."""
    cands = cands or [REGISTRY[k] for k in ("bf16", "q8_0", "q6_k", "q4_k_m", "q3_gud", "int2")]
    cands = sorted(cands, key=lambda q: -q.quality_delta)  # best quality first
    for q in cands:
        if q.bytes_for(n_params) <= budget_bytes:
            return q
    return min(cands, key=lambda q: q.bytes_for(n_params))


def quality_adjusted(score, quant):
    """Apply the format's relative penalty to a 0-100 capability score."""
    q = get(quant)
    return score * (1.0 - q.quality_delta)
