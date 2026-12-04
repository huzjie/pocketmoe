"""Backend contract and the deterministic mock.

A backend is anything that can produce next-token distributions. Four real ones
are *declared* here (llama.cpp/GGUF, MLX, LiteRT, vLLM) with their capabilities,
so the plan/serve commands can tell you what a given format needs - but none of
them is imported unless you actually have it. The shipped backend is the mock,
which is what makes every number in this repo reproducible on a laptop.

``select_backend`` encodes the compatibility table from the model card: GGUF for
llama.cpp/Ollama/LM Studio, MLX 4-bit for Apple Silicon, LiteRT for Android,
GPTQ for vLLM/SGLang. Asking for a combination that does not exist is an error,
not a silent fallback.
"""
from dataclasses import dataclass

from ..core.errors import BackendError
from ..spec.mock import MarkovTarget


@dataclass
class BackendInfo:
    name: str
    formats: tuple
    devices: tuple
    available: bool
    note: str = ""

    def describe(self):
        return {"name": self.name, "formats": list(self.formats),
                "devices": list(self.devices), "available": self.available,
                "note": self.note}


BACKENDS = {
    "mock": BackendInfo("mock", ("any",), ("any",), True,
                        "deterministic Markov target; no weights, no GPU"),
    "llama.cpp": BackendInfo("llama.cpp", ("q4_k_m", "q3_gud", "q6_k", "q8_0"),
                             ("phone", "laptop", "sbc", "edge"), False,
                             "GGUF; the practical path for 2-4 bit on ARM"),
    "ollama": BackendInfo("ollama", ("q4_k_m", "q3_gud"), ("laptop", "edge"), False,
                          "wraps llama.cpp"),
    "mlx": BackendInfo("mlx", ("mlx4", "bf16"), ("laptop",), False,
                       "Apple Silicon only, 4-bit group 64"),
    "litert": BackendInfo("litert", ("int8", "int4"), ("phone",), False,
                          "Android/TFLite delegate"),
    "vllm": BackendInfo("vllm", ("bf16", "gptq4", "awq4"), ("server",), False,
                        "needs PR #69127 for this architecture"),
    "sglang": BackendInfo("sglang", ("bf16", "gptq4"), ("server",), False, ""),
}


def select_backend(quant, device_kind, strict=True):
    matches = []
    for name, info in BACKENDS.items():
        if name == "mock":
            continue
        if quant in info.formats and device_kind in info.devices:
            matches.append(info)
    if matches:
        return max(matches, key=lambda i: i.available)
    if strict:
        raise BackendError("no backend serves quant=%s on device kind=%s" % (quant, device_kind),
                           quant=quant, device_kind=device_kind,
                           available=[b.name for b in BACKENDS.values() if b.available])
    return BACKENDS["mock"]


def listing():
    return [b.describe() for b in BACKENDS.values()]


class MockBackend(object):
    """Wraps the toy target model so the engine has a real distribution source."""

    name = "mock"

    def __init__(self, vocab=64, seed=0, sharpness=2.2):
        self.target = MarkovTarget(vocab=vocab, seed=seed, sharpness=sharpness)
        self.vocab = vocab
        self.forward_calls = 0
        self.tokens_served = 0

    def logits(self, context):
        self.forward_calls += 1
        return self.target.logits(context)

    def dist(self, context):
        from ..spec.mock import softmax
        return softmax(self.logits(context))

    def generate(self, prompt, n_tokens=16, sampler=None):
        from .sampler import SamplerConfig, apply
        from ..core.rng import unit_float
        sampler = sampler or SamplerConfig()
        ctx = list(prompt)
        out = []
        for i in range(n_tokens):
            probs = apply(self.logits(ctx), sampler, recent=out[-16:])
            tok = _sample(probs, unit_float("gen", sampler.seed, i))
            out.append(tok)
            ctx.append(tok)
            self.tokens_served += 1
        return out

    def stats(self):
        return {"name": self.name, "vocab": self.vocab,
                "forward_calls": self.forward_calls, "tokens_served": self.tokens_served}


def _sample(probs, u):
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if u <= acc:
            return i
    return len(probs) - 1


def open_backend(name="mock", **kwargs):
    if name == "mock":
        return MockBackend(**kwargs)
    info = BACKENDS.get(name)
    if info is None:
        raise BackendError("unknown backend %r" % name, name=name)
    if not info.available:
        raise BackendError("backend %s is declared but not installed" % name, name=name,
                           formats=list(info.formats))
    raise BackendError("backend %s has no implementation in this build" % name, name=name)
