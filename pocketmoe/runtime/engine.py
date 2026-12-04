"""Engine: budget plan -> capacity slots -> decode path -> tokens.

The engine is where the accounting becomes an executable decision. Given a
config it will:

1. compute the RSS budget plan (how many expert slots can stay resident);
2. pick the decode path: plain autoregressive, or speculative with the draft
   model;
3. estimate throughput with the analytic roofline *and* (optionally) the
   layer-by-layer simulator;
4. actually generate tokens from the mock backend, so the plumbing (sampling,
   penalties, streaming, metrics) is exercised end to end.

``tok_per_s_estimate`` is a model, not a measurement - the bench command prints
both so the difference stays visible.
"""
from dataclasses import dataclass, field

from ..core.memory import plan
from ..core.quant import get as get_quant
from ..core.roofline import decode_step
from ..moe.scheduler import simulate
from ..moe.stream import TokenStream
from ..spec.decode import SpeculativeDecoder, plain_greedy
from ..spec.mock import MarkovTarget, NGramDraft
from .backend import MockBackend
from .metrics import Metrics
from .sampler import SamplerConfig, apply


@dataclass
class EngineConfig:
    spec: object
    quant: str = "q4_k_m"
    cold_quant: str = None
    device: object = None
    ctx: int = 8192
    kv_bits: int = 8
    hit_rate: float = 0.85
    prefetch_accuracy: float = 1.0
    speculative: bool = True
    draft_tokens: int = 7
    draft_cost_ratio: float = 0.1
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    seed: int = 0

    @classmethod
    def from_config(cls, cfg):
        from ..core.devices import get as get_device
        dev = get_device(cfg.get("device"))
        return cls(
            spec=cfg.spec,
            quant=cfg.get("quant", "q4_k_m"),
            cold_quant=cfg.get("cold_quant"),
            device=dev,
            ctx=int(cfg.get("budget.ctx", 8192)),
            kv_bits=int(cfg.get("budget.kv_bits", 8)),
            hit_rate=float(cfg.get("routing.hit_rate", 0.85)),
            prefetch_accuracy=float(cfg.get("routing.prefetch_accuracy", 1.0)),
            draft_tokens=int(cfg.get("decode.draft_tokens", 7)),
            seed=int(cfg.get("seed", 0)),
        )


@dataclass
class Generation:
    tokens: list
    text: str
    tok_per_s: float
    mode: str
    accepted: int = 0
    loops: int = 0
    plan: dict = field(default_factory=dict)

    def describe(self):
        return {"tokens": len(self.tokens), "text": self.text[:120],
                "tok_per_s": round(self.tok_per_s, 3), "mode": self.mode,
                "accepted": self.accepted, "loops": self.loops, "plan": self.plan}


class Engine(object):
    def __init__(self, cfg=None, backend=None, metrics=None):
        from ..core.devices import get as get_device
        from ..core.spec import TOY
        if cfg is None:
            cfg = EngineConfig(spec=TOY, device=get_device("iphone18promax"))
        if cfg.device is None:
            cfg.device = get_device("iphone18promax")
        self.cfg = cfg
        self.backend = backend or MockBackend(seed=self.cfg.seed)
        self.metrics = metrics or Metrics()
        self.budget = plan(self.cfg.spec, self.cfg.quant, self.cfg.device,
                           ctx=self.cfg.ctx, kv_bits=self.cfg.kv_bits)
        self.step = decode_step(self.cfg.spec, self.cfg.quant, self.cfg.device,
                                self.cfg.hit_rate, self.cfg.prefetch_accuracy,
                                ctx=self.cfg.ctx, kv_bits=self.cfg.kv_bits,
                                cold_quant=self.cfg.cold_quant)
        self.draft = NGramDraft(self.backend.target, skill=0.8) if self.cfg.speculative else None

    # ---- estimates ------------------------------------------------------
    def tok_per_s_estimate(self):
        return self.step.tok_per_s

    def simulate(self, tokens=8, capacity_slots=None, policy="pinned"):
        cap = capacity_slots if capacity_slots is not None else self.budget.pinned_experts
        return simulate(self.cfg.spec, self.cfg.quant, self.cfg.device, cap, policy=policy,
                        tokens=tokens, ctx=self.cfg.ctx, kv_bits=self.cfg.kv_bits,
                        cold_quant=self.cfg.cold_quant,
                        stream=TokenStream(seed=self.cfg.seed))

    # ---- generation -----------------------------------------------------
    def generate(self, prompt, max_tokens=24, stream_cb=None):
        self.metrics.incr("requests")
        prompt = list(prompt) if prompt else [0, 1]
        if self.cfg.speculative and self.draft is not None:
            dec = SpeculativeDecoder(self.backend.target, self.draft,
                                     k=self.cfg.draft_tokens,
                                     draft_cost_ratio=self.cfg.draft_cost_ratio)
            res = dec.generate(prompt, max_new_tokens=max_tokens, seed=self.cfg.seed)
            self.metrics.incr("tokens_out", len(res.tokens))
            self.metrics.incr("spec_loops", res.loops)
            self.metrics.incr("spec_accepted", res.accepted)
            self.metrics.incr("spec_rejected", res.rejected)
            if stream_cb:
                for t in res.tokens:
                    stream_cb(t)
            return Generation(res.tokens, _render(res.tokens), res.measured_speedup,
                              "speculative", res.accepted, res.loops, self.budget.describe())

        toks, calls = plain_greedy(self.backend.target, prompt, max_tokens)
        if stream_cb:
            for t in toks:
                stream_cb(t)
        self.metrics.incr("tokens_out", len(toks))
        return Generation(toks, _render(toks), self.tok_per_s_estimate(), "autoregressive",
                          0, calls, self.budget.describe())

    def describe(self):
        return {"backend": self.backend.stats(), "quant": self.cfg.quant,
                "cold_quant": self.cfg.cold_quant, "ctx": self.cfg.ctx,
                "kv_bits": self.cfg.kv_bits, "hit_rate": self.cfg.hit_rate,
                "tok_per_s_estimate": round(self.tok_per_s_estimate(), 3),
                "budget": self.budget.describe(), "step": self.step.describe(),
                "metrics": self.metrics.snapshot()}


def _render(tokens):
    """The mock vocabulary is numeric; render as words so the text is readable."""
    return " ".join("w%d" % t for t in tokens)
