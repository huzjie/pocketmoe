"""Top-k gated router with a shared expert, plus routing statistics."""
from dataclasses import dataclass

from .experts import ExpertBank
from .features import token_features


@dataclass
class RouteDecision:
    layer: int
    experts: tuple          # routed expert ids, length k
    weights: tuple          # gate weights (softmax over the top-k logits)
    shared: int             # shared expert id, always active

    @property
    def all_active(self):
        return self.experts + (self.shared,)


class Router(object):
    def __init__(self, spec, bank=None, seed=0, bias_decay=1.5):
        self.spec = spec
        self.seed = seed
        self.bank = bank or ExpertBank(spec, seed=seed, bias_decay=bias_decay)
        self.k = spec.n_active_experts
        self.traffic = {}   # layer -> [counts]
        for layer in range(spec.n_dense_layers, spec.n_layers):
            self.traffic[layer] = [0] * spec.n_experts

    def route_token(self, token_id, pos=0, topic=None):
        out = {}
        for layer in range(self.spec.n_dense_layers, self.spec.n_layers):
            out[layer] = self.route_layer(layer, token_id, pos, topic)
        return out

    def route_layer(self, layer, token_id, pos=0, topic=None):
        feats = token_features(token_id, layer, pos, topic=topic)
        scores = self.bank.score(layer, feats, token_id, pos)
        order = sorted(range(len(scores)), key=lambda e: -scores[e])[: self.k]
        top = [scores[e] for e in order]
        mx = max(top)
        exps = [pow(2.718281828459045, s - mx) for s in top]
        z = sum(exps) or 1.0
        weights = tuple(e / z for e in exps)
        counts = self.traffic[layer]
        for e in order:
            counts[e] += 1
        return RouteDecision(layer, tuple(order), weights, self.spec.n_experts)

    # ---- statistics -----------------------------------------------------
    def topk_share(self, layer, k):
        counts = self.traffic[layer]
        total = float(sum(counts)) or 1.0
        return sum(sorted(counts, reverse=True)[:k]) / total

    def observed_skew(self, layer):
        """Fit a Zipf exponent to the measured traffic (least squares on log-log)."""
        import math

        counts = sorted(self.traffic[layer], reverse=True)
        total = float(sum(counts)) or 1.0
        xs, ys = [], []
        for rank, c in enumerate(counts[: min(40, len(counts))], start=1):
            if c <= 0:
                continue
            xs.append(math.log(rank))
            ys.append(math.log(c / total))
        if len(xs) < 3:
            return 0.0
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        den = sum((x - mean_x) ** 2 for x in xs)
        if den == 0:
            return 0.0
        return -num / den

    def report(self):
        rows = []
        for layer in sorted(self.traffic):
            rows.append({
                "layer": layer,
                "tokens": sum(self.traffic[layer]),
                "top16_share": round(self.topk_share(layer, 16), 4),
                "top35_share": round(self.topk_share(layer, 35), 4),
                "observed_skew": round(self.observed_skew(layer), 3),
            })
        n = len(rows) or 1
        return {
            "layers": rows,
            "mean_top16_share": round(sum(r["top16_share"] for r in rows) / n, 4),
            "mean_top35_share": round(sum(r["top35_share"] for r in rows) / n, 4),
            "mean_skew": round(sum(r["observed_skew"] for r in rows) / n, 4),
        }
