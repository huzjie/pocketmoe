"""Expert bank: prototypes, popularity bias, and the memory layout.

An expert is ``gate/up/down`` of shape (hidden x expert_ffn), i.e. 3*hidden*ffn
weights. At hidden 2048 / ffn 512 that is 3.15M weights -> 1.88 MiB at 4.85
effective bits, 1.00 MiB at 2-bit. The bank never materialises those tensors; it
only needs their *identity* to route and their *size* to account.
"""
from ..core.rng import fnv1a_32, unit_float
from .features import FEAT_DIM, normalize

ROUTER_NOISE = 0.12   # logit noise; prediction tops out well below 1.0


class ExpertBank(object):
    def __init__(self, spec, seed=0, bias_decay=1.5, dim=FEAT_DIM, noise=ROUTER_NOISE):
        self.spec = spec
        self.seed = seed
        self.bias_decay = bias_decay
        self.dim = dim
        self.noise = noise
        self.prototypes = {}
        self.bias = {}
        for layer in range(spec.n_dense_layers, spec.n_layers):
            self.prototypes[layer] = [self._prototype(layer, e) for e in range(spec.n_experts)]
            self.bias[layer] = [self._bias(layer, e) for e in range(spec.n_experts)]

    def _prototype(self, layer, expert):
        raw = [(fnv1a_32("proto", self.seed, layer, expert, i) / 4294967296.0) * 2 - 1
               for i in range(self.dim)]
        return normalize(raw)

    def _bias(self, layer, expert):
        """Popularity bias, permuted per layer so the ranking is not identical.

        ``bias_decay`` is a *decay* exponent, not a Zipf exponent: a large value
        concentrates the bonus on the first few experts and therefore flattens the
        routed traffic, a small value spreads it and concentrates the traffic. This
        is the opposite direction from ``core.memory``'s Zipf exponent, which is why
        the two knobs have different names - one of them used to be called ``skew``
        in both places and the numbers appeared to disagree when they did not.
        """
        order = (expert * 37 + layer * 11 + self.seed) % self.spec.n_experts
        return 2.4 / ((order + 1) ** self.bias_decay)

    def score(self, layer, feats, token_id, pos=0):
        proto = self.prototypes.get(layer)
        if proto is None:  # dense layer: no experts
            return []
        bias = self.bias[layer]
        out = []
        for e in range(self.spec.n_experts):
            s = 0.0
            p = proto[e]
            for i in range(self.dim):
                s += feats[i] * p[i]
            s += bias[e]
            n = (unit_float("route", self.seed, layer, e, token_id, pos) - 0.5) * 2.0 * self.noise
            out.append(s + n)
        return out
