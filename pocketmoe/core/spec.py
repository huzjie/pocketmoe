"""Architecture spec, reconstructed from the MiniCPM5-15B-A2.5B model card.

Published facts used here
-------------------------
    hidden dimension        2048
    layers                  28
    vocab                   130560
    attention               GQA, 32 Q heads / 2 KV heads, head_dim 128, gated
    layer 0                 dense MLP, intermediate 8192
    layers 1..27            MoE, 160 routed experts + 1 shared, intermediate 512
    context                 524288

What the card does not publish (norms, alignment padding, whether lm_head is
tied) is NOT invented: ``reconstructed_total()`` lands a little under the
official 15B and the module reports the gap instead of hiding it. That gap is
the honest error bar on every later memory number.
"""
from dataclasses import dataclass

from .units import fmt_count


@dataclass(frozen=True)
class LayerPlan:
    """One decoder layer, as far as weight accounting is concerned."""
    index: int
    kind: str          # "dense" | "moe"
    n_routed: int
    n_shared: int
    attn_params: int
    ffn_params: int
    router_params: int

    @property
    def total_params(self):
        return self.attn_params + self.ffn_params + self.router_params

    @property
    def routed_params(self):
        """Params that live in the streamed expert pool (not the hot fixed set)."""
        return self.ffn_params - self.n_shared * (self.ffn_params // max(1, self.n_routed + self.n_shared)) if self.kind == "moe" else 0


@dataclass(frozen=True)
class ArchSpec:
    name: str = "minicpm5-15b-a2.5b"
    hidden: int = 2048
    n_layers: int = 28
    vocab: int = 130560
    n_q_heads: int = 32
    n_kv_heads: int = 2
    head_dim: int = 128
    dense_ffn: int = 8192
    n_experts: int = 160
    n_active_experts: int = 16
    n_shared_experts: int = 1
    expert_ffn: int = 512
    max_ctx: int = 524288
    n_dense_layers: int = 1
    tie_lm_head: bool = False

    # ---- derived shapes -------------------------------------------------
    @property
    def q_dim(self):
        return self.n_q_heads * self.head_dim

    @property
    def kv_dim(self):
        return self.n_kv_heads * self.head_dim

    @property
    def attn_params_per_layer(self):
        # q, k, v, o
        return (self.hidden * self.q_dim
                + self.hidden * self.kv_dim
                + self.hidden * self.kv_dim
                + self.q_dim * self.hidden)

    @property
    def expert_params(self):
        """gate + up + down for one expert."""
        return 3 * self.hidden * self.expert_ffn

    @property
    def dense_ffn_params(self):
        return 3 * self.hidden * self.dense_ffn

    @property
    def router_params_per_moe_layer(self):
        return self.hidden * self.n_experts

    @property
    def embed_params(self):
        return self.vocab * self.hidden * (1 if not self.tie_lm_head else 1)

    @property
    def lm_head_params(self):
        if self.tie_lm_head:
            return 0
        return self.vocab * self.hidden

    @property
    def n_moe_layers(self):
        return self.n_layers - self.n_dense_layers

    # ---- layer plan -----------------------------------------------------
    def layer_plans(self):
        plans = []
        for i in range(self.n_layers):
            if i < self.n_dense_layers:
                plans.append(LayerPlan(
                    index=i, kind="dense", n_routed=0, n_shared=0,
                    attn_params=self.attn_params_per_layer,
                    ffn_params=self.dense_ffn_params,
                    router_params=0,
                ))
            else:
                ffn = self.n_experts * self.expert_params + self.n_shared_experts * self.expert_params
                plans.append(LayerPlan(
                    index=i, kind="moe", n_routed=self.n_experts,
                    n_shared=self.n_shared_experts,
                    attn_params=self.attn_params_per_layer,
                    ffn_params=ffn,
                    router_params=self.router_params_per_moe_layer,
                ))
        return tuple(plans)

    # ---- totals ---------------------------------------------------------
    def reconstructed_total(self):
        plans = self.layer_plans()
        body = sum(p.total_params for p in plans)
        return body + self.embed_params + self.lm_head_params

    def routed_expert_params(self):
        return self.n_moe_layers * self.n_experts * self.expert_params

    def shared_expert_params(self):
        return self.n_moe_layers * self.n_shared_experts * self.expert_params

    def active_params_per_token(self):
        """What actually gets multiplied per generated token.

        Attention is dense and always active. Every MoE layer runs its router,
        its shared expert and ``n_active_experts`` routed experts. The lm_head
        matmul is counted; the embedding *lookup* is not (it is a gather, not a
        matmul) but its table is still resident memory.
        """
        attn = self.n_layers * self.attn_params_per_layer
        dense_ffn = self.n_dense_layers * self.dense_ffn_params
        experts = self.n_moe_layers * (self.n_active_experts + self.n_shared_experts) * self.expert_params
        routers = self.n_moe_layers * self.router_params_per_moe_layer
        head = self.lm_head_params
        return attn + dense_ffn + experts + routers + head

    def params_breakdown(self):
        """Ordered (label, params) rows for docs and doctor output."""
        attn = self.n_layers * self.attn_params_per_layer
        rows = [
            ("attention (q/k/v/o, 28 layers)", attn),
            ("dense MLP (layer 0)", self.n_dense_layers * self.dense_ffn_params),
            ("routed experts (%d x %d x %d layers)" % (self.n_experts, self.expert_params, self.n_moe_layers),
             self.routed_expert_params()),
            ("shared experts", self.shared_expert_params()),
            ("routers", self.n_moe_layers * self.router_params_per_moe_layer),
            ("embedding table", self.embed_params),
            ("lm_head", self.lm_head_params),
        ]
        return rows

    def routed_expert_slots(self):
        """Per-token routed expert loads (*not* deduplicated across batch)."""
        return self.n_moe_layers * self.n_active_experts

    def total_routed_experts(self):
        return self.n_moe_layers * self.n_experts

    def kv_bytes(self, ctx, bits=16, n_kv_cache_copies=1):
        """KV cache size for ``ctx`` tokens.

        Every layer stores K and V for each KV head: 2 * kv_dim * n_layers * ctx
        values. At 524288 tokens and bf16 this is the number that makes naive
        512K context impossible on a phone - see docs/03-kv-budget.md.
        """
        per_value = bits / 8.0
        return int(2 * self.kv_dim * self.n_layers * ctx * per_value * n_kv_cache_copies)

    def describe(self):
        return {
            "name": self.name,
            "hidden": self.hidden,
            "layers": self.n_layers,
            "dense_layers": self.n_dense_layers,
            "experts_per_layer": self.n_experts,
            "active_experts": self.n_active_experts,
            "shared_experts": self.n_shared_experts,
            "expert_ffn": self.expert_ffn,
            "vocab": self.vocab,
            "max_ctx": self.max_ctx,
            "total_params": self.reconstructed_total(),
            "active_params": self.active_params_per_token(),
            "routed_expert_params": self.routed_expert_params(),
        }


#: The spec this package ships with - the model card shape, nothing invented.
MINICPM5_15B_A25B = ArchSpec()

#: A small sibling from the same family, used by examples and tests.
MINICPM5_2B = ArchSpec(
    name="minicpm5-2b", hidden=1536, n_layers=24, vocab=130560,
    n_q_heads=24, n_kv_heads=2, head_dim=128, dense_ffn=6144,
    n_experts=96, n_active_experts=8, n_shared_experts=1, expert_ffn=384,
    max_ctx=131072, n_dense_layers=2,
)

#: Tiny spec for unit tests: fast enough to run a thousand steps.
TOY = ArchSpec(
    name="toy-4x8", hidden=32, n_layers=4, vocab=256,
    n_q_heads=4, n_kv_heads=1, head_dim=8, dense_ffn=64,
    n_experts=8, n_active_experts=2, n_shared_experts=1, expert_ffn=16,
    max_ctx=2048, n_dense_layers=1,
)

SPECS = {
    MINICPM5_15B_A25B.name: MINICPM5_15B_A25B,
    MINICPM5_2B.name: MINICPM5_2B,
    TOY.name: TOY,
}


def get_spec(name):
    if isinstance(name, ArchSpec):
        return name
    if name not in SPECS:
        raise KeyError("unknown spec %r (have: %s)" % (name, ", ".join(sorted(SPECS))))
    return SPECS[name]


def gap_vs_official(spec=None, official_total=15e9, official_active=2.5e9):
    """The honesty check: how far is the reconstruction from the model card?"""
    spec = spec or MINICPM5_15B_A25B
    t = spec.reconstructed_total()
    a = spec.active_params_per_token()
    return {
        "reconstructed_total": t,
        "official_total": official_total,
        "total_gap": (t - official_total) / official_total,
        "reconstructed_active": a,
        "official_active": official_active,
        "active_gap": (a - official_active) / official_active,
        "human_total": fmt_count(t),
        "human_active": fmt_count(a),
    }
