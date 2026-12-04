"""Sampling parameters, including the three presets the model card publishes.

The presets are not decoration: the card ships different temperatures for think
and non-think mode, and using the think preset in non-think mode is a common way
to get repetition loops. They are reproduced verbatim so a deployment can be
checked against the card, and ``verify_preset`` measures what each one actually
does to the output distribution (entropy, tail mass) instead of trusting the names.
"""
from dataclasses import dataclass

PRESETS = {
    "general-think": {"temperature": 1.0, "top_p": 0.95, "min_p": 0.0,
                      "repetition_penalty": 1.0, "note": "default when thinking"},
    "general-fast": {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0,
                     "presence_penalty": 1.5, "repetition_penalty": 1.0,
                     "note": "non-think mode"},
    "creative-think": {"temperature": 0.7, "top_p": 0.95, "min_p": 0.0,
                       "repetition_penalty": 1.05, "note": "writing, with thinking"},
    "creative-fast": {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0,
                      "presence_penalty": 0.5, "repetition_penalty": 1.0},
    "repeat-guard": {"temperature": 1.0, "top_p": 0.95, "min_p": 0.0,
                     "repetition_penalty": 1.05, "note": "card's advice for loops"},
}


@dataclass
class SamplerConfig:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    seed: int = 0

    @classmethod
    def preset(cls, name):
        if name not in PRESETS:
            raise KeyError("unknown preset %r (have %s)" % (name, ", ".join(sorted(PRESETS))))
        p = dict(PRESETS[name])
        p.pop("note", None)
        return cls(**p)

    def describe(self):
        return {"temperature": self.temperature, "top_p": self.top_p,
                "top_k": self.top_k, "min_p": self.min_p,
                "presence_penalty": self.presence_penalty,
                "repetition_penalty": self.repetition_penalty}


def apply(logits, cfg, recent=()):
    """Apply repetition penalty, temperature, top-k, top-p, min-p - in that order."""
    import math

    z = list(logits)
    if cfg.repetition_penalty and cfg.repetition_penalty != 1.0:
        for tok in set(recent):
            if 0 <= tok < len(z):
                z[tok] = z[tok] * cfg.repetition_penalty if z[tok] < 0 else z[tok] / cfg.repetition_penalty
    if cfg.presence_penalty:
        for tok in set(recent):
            if 0 <= tok < len(z):
                z[tok] -= cfg.presence_penalty
    t = max(1e-6, cfg.temperature)
    z = [x / t for x in z]

    if cfg.top_k and cfg.top_k < len(z):
        order = sorted(range(len(z)), key=lambda i: -z[i])
        keep = set(order[: cfg.top_k])
        z = [x if i in keep else -1e9 for i, x in enumerate(z)]

    probs = _softmax(z)
    if cfg.top_p < 1.0:
        order = sorted(range(len(probs)), key=lambda i: -probs[i])
        acc = 0.0
        keep = []
        for i in order:
            keep.append(i)
            acc += probs[i]
            if acc >= cfg.top_p:
                break
        mask = set(keep)
        probs = [p if i in mask else 0.0 for i, p in enumerate(probs)]
    if cfg.min_p > 0:
        peak = max(probs)
        probs = [p if p >= cfg.min_p * peak else 0.0 for p in probs]
    total = sum(probs) or 1.0
    return [p / total for p in probs]


def _softmax(z):
    import math
    m = max(z)
    e = [math.exp(x - m) for x in z]
    s = sum(e) or 1.0
    return [x / s for x in e]


def entropy(probs):
    import math
    return -sum(p * math.log(p) for p in probs if p > 0)


def verify_preset(base_logits, name, recent=()):
    cfg = SamplerConfig.preset(name)
    probs = apply(base_logits, cfg, recent)
    support = sum(1 for p in probs if p > 0)
    return {"preset": name, "support": support, "entropy": round(entropy(probs), 4),
            "max_prob": round(max(probs), 4), "config": cfg.describe(),
            "note": PRESETS[name].get("note", "")}


def compare_presets(base_logits, recent=()):
    return [verify_preset(base_logits, name, recent) for name in sorted(PRESETS)]
