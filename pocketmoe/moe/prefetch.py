"""Next-layer expert prefetch predictors.

Three predictors, one interface, and the comparison between them is the point:

``FrequencyPrefetcher``  rank by observed traffic. No signal beyond popularity.
``CentroidPrefetcher``   online nearest-centroid: per (layer, expert) keep the
                         running mean of the features that made that expert fire,
                         score by cosine. One pass, O(dim) per expert, converges
                         on the first observation. In ``mode='native'`` it also
                         adds a persistence bonus: the Laplace-smoothed log-odds
                         that an expert which fired for the previous token fires
                         again for this one.
``GradientPrefetcher``   linear logits learned by SGD. Kept because it is the
                         obvious thing to reach for, and because measuring it is
                         the argument against it: at 400 tokens of training it is
                         still behind the centroid model that never trained.

Quality is ``recall@k``: of the k experts the router actually chose, how many
did the predictor put in its own top-k. That is the number the scheduler
consumes - not accuracy, not top-1.
"""
import math

from .features import token_features


class BasePrefetcher(object):
    name = "base"

    def predict(self, layer, token_id, prev_token_id=None, pos=0, topic=None, prev_topic=None):
        raise NotImplementedError

    def observe(self, layer, token_id, chosen, prev_token_id=None, pos=0, topic=None, prev_topic=None):
        return None

    def recall(self, layer, chosen, token_id, prev_token_id=None, pos=0, topic=None, prev_topic=None):
        pred = set(self.predict(layer, token_id, prev_token_id, pos, topic, prev_topic))
        if not chosen:
            return 0.0
        return len(pred & set(chosen)) / float(len(chosen))


class FrequencyPrefetcher(BasePrefetcher):
    name = "frequency"

    def __init__(self, spec, k=None):
        self.spec = spec
        self.k = k or spec.n_active_experts
        self.counts = {l: [0] * spec.n_experts for l in range(spec.n_dense_layers, spec.n_layers)}

    def predict(self, layer, token_id, prev_token_id=None, pos=0, topic=None, prev_topic=None):
        counts = self.counts.get(layer)
        if not counts:
            return ()
        order = sorted(range(len(counts)), key=lambda e: -counts[e])
        return tuple(order[: self.k])

    def observe(self, layer, token_id, chosen, prev_token_id=None, pos=0, topic=None, prev_topic=None):
        counts = self.counts.get(layer)
        if counts is None:
            return
        for e in chosen:
            counts[e] += 1


class CentroidPrefetcher(BasePrefetcher):
    """Nearest-centroid expert predictor with an optional persistence residual.

    ``score(e) = cos(f, centroid_e) * n_e/(n_e + shrink) + [native] w * logit(p_e)``

    The shrinkage factor is not decoration: without it a single cold observation
    gives a perfect cosine and hijacks a slot in the top-k. With ``shrink=3`` an
    expert needs a handful of observations before it can outrank a warm one.
    """

    name = "centroid"

    def __init__(self, spec, mode="native", shrink=3.0, persistence_weight=1.0, dim=12):
        if mode not in ("les", "native"):
            raise ValueError("mode must be 'les' or 'native'")
        self.spec = spec
        self.mode = mode
        self.shrink = shrink
        self.persistence_weight = persistence_weight
        self.dim = dim
        self.k = spec.n_active_experts
        self.centroids = {}
        self.norms = {}
        self.counts = {}
        self.prev_seen = {}
        self.prev_hit = {}
        self.last_chosen = {}
        for l in range(spec.n_dense_layers, spec.n_layers):
            self.centroids[l] = [[0.0] * dim for _ in range(spec.n_experts)]
            self.norms[l] = [0.0] * spec.n_experts
            self.counts[l] = [0] * spec.n_experts
            self.prev_seen[l] = [0] * spec.n_experts
            self.prev_hit[l] = [0] * spec.n_experts
            self.last_chosen[l] = ()

    def _score(self, layer, feats):
        cent = self.centroids[layer]
        norms = self.norms[layer]
        counts = self.counts[layer]
        last = self.last_chosen.get(layer, ())
        out = []
        for e in range(self.spec.n_experts):
            c = cent[e]
            n = counts[e]
            if n == 0:
                s = 0.0
            else:
                dot = 0.0
                for i in range(self.dim):
                    dot += feats[i] * c[i]
                cos = dot / (norms[e] or 1.0)
                s = cos * (n / (n + self.shrink))
            if self.mode == "native" and e in last:
                s += self.persistence_weight * _persistence_log_odds(self.prev_hit[layer][e],
                                                                    self.prev_seen[layer][e])
            out.append(s)
        return out

    def predict(self, layer, token_id, prev_token_id=None, pos=0, topic=None, prev_topic=None):
        if layer not in self.centroids:
            return ()
        feats = token_features(token_id, layer, pos, self.dim, topic)
        scores = self._score(layer, feats)
        order = sorted(range(len(scores)), key=lambda e: -scores[e])
        return tuple(order[: self.k])

    def observe(self, layer, token_id, chosen, prev_token_id=None, pos=0, topic=None, prev_topic=None):
        if layer not in self.centroids:
            return
        feats = token_features(token_id, layer, pos, self.dim, topic)
        for e in self.last_chosen.get(layer, ()):
            self.prev_seen[layer][e] += 1
            if e in chosen:
                self.prev_hit[layer][e] += 1
        for e in chosen:
            n = self.counts[layer][e]
            c = self.centroids[layer][e]
            # incremental mean: c <- c + (f - c)/(n+1)
            inv = 1.0 / (n + 1.0)
            acc = 0.0
            for i in range(self.dim):
                c[i] += (feats[i] - c[i]) * inv
                acc += c[i] * c[i]
            self.counts[layer][e] = n + 1
            self.norms[layer][e] = math.sqrt(acc)
        self.last_chosen[layer] = tuple(chosen)


class GradientPrefetcher(BasePrefetcher):
    """Linear logits learned with margin updates. The slow baseline.

    Kept intentionally: it is what a competent engineer writes first, and it is
    measurably worse per token of data than the centroid model. The numbers in
    docs/05-prefetch.md come from running both.
    """

    name = "gradient"

    def __init__(self, spec, mode="native", lr=0.08, dim=12, negative_samples=8):
        if mode not in ("les", "native"):
            raise ValueError("mode must be 'les' or 'native'")
        self.spec = spec
        self.mode = mode
        self.lr = lr
        self.dim = dim
        self.neg = negative_samples
        self.k = spec.n_active_experts
        self.w = {}
        self.b = {}
        self.prev_seen = {}
        self.prev_hit = {}
        self.last_chosen = {}
        for l in range(spec.n_dense_layers, spec.n_layers):
            self.w[l] = [[0.0] * dim for _ in range(spec.n_experts)]
            self.b[l] = [0.0] * spec.n_experts
            self.prev_seen[l] = [0] * spec.n_experts
            self.prev_hit[l] = [0] * spec.n_experts
            self.last_chosen[l] = ()
        self.updates = 0

    def _logits(self, layer, feats):
        mat = self.w[layer]
        bias = self.b[layer]
        last = self.last_chosen.get(layer, ())
        out = []
        for e in range(self.spec.n_experts):
            row = mat[e]
            s = bias[e]
            for i in range(self.dim):
                s += row[i] * feats[i]
            if self.mode == "native" and e in last:
                s += _persistence_log_odds(self.prev_hit[layer][e], self.prev_seen[layer][e])
            out.append(s)
        return out

    def predict(self, layer, token_id, prev_token_id=None, pos=0, topic=None, prev_topic=None):
        if layer not in self.w:
            return ()
        feats = token_features(token_id, layer, pos, self.dim, topic)
        logits = self._logits(layer, feats)
        order = sorted(range(len(logits)), key=lambda e: -logits[e])
        return tuple(order[: self.k])

    def observe(self, layer, token_id, chosen, prev_token_id=None, pos=0, topic=None, prev_topic=None):
        if layer not in self.w:
            return
        feats = token_features(token_id, layer, pos, self.dim, topic)
        logits = self._logits(layer, feats)
        positives = set(chosen)
        order = sorted(range(len(logits)), key=lambda e: -logits[e])
        negatives = [e for e in order if e not in positives][: self.neg]
        lr = self.lr
        for e in positives:
            self._apply(layer, e, feats, lr)
        for e in negatives:
            self._apply(layer, e, feats, -lr)
        for e in self.last_chosen.get(layer, ()):
            self.prev_seen[layer][e] += 1
            if e in positives:
                self.prev_hit[layer][e] += 1
        self.last_chosen[layer] = tuple(chosen)
        self.updates += 1

    def _apply(self, layer, expert, feats, step):
        row = self.w[layer][expert]
        for i in range(self.dim):
            row[i] += step * feats[i]
        self.b[layer][expert] += step * 0.05


def _persistence_log_odds(hit, seen):
    """P(expert reappears next token | it fired this token), in log-odds.

    Laplace-smoothed so one observation cannot dominate. This number, not the
    feature model, is what ``mode='native'`` adds: routing is sticky across
    adjacent tokens, and a scheduler that knows it can prefetch the previous
    token's expert set almost for free.
    """
    p = (hit + 1.0) / (seen + 2.0)
    p = min(0.995, max(0.005, p))
    return math.log(p / (1.0 - p))


def evaluate(spec, router, prefetcher, tokens=64, seed=0, stream=None):
    """Run tokens through router+prefetcher, return mean recall@k."""
    from .stream import TokenStream

    stream = stream or TokenStream(seed=seed)
    per_layer = {l: [] for l in range(spec.n_dense_layers, spec.n_layers)}
    prev = prev_topic = None
    for tok in stream.items(tokens):
        for layer in range(spec.n_dense_layers, spec.n_layers):
            decision = router.route_layer(layer, tok.token_id, tok.pos, tok.topic)
            per_layer[layer].append(prefetcher.recall(
                layer, decision.experts, tok.token_id, prev, tok.pos, tok.topic, prev_topic))
            prefetcher.observe(layer, tok.token_id, decision.experts, prev, tok.pos,
                               tok.topic, prev_topic)
        prev, prev_topic = tok.token_id, tok.topic
    means = {l: (sum(v) / len(v) if v else 0.0) for l, v in per_layer.items()}
    overall = sum(means.values()) / len(means) if means else 0.0
    return {"per_layer": {k: round(v, 4) for k, v in means.items()},
            "mean_recall": round(overall, 4), "tokens": tokens}


def compare(spec, seed=0, tokens=48, bias_decay=1.5, stream=None,
            with_gradient=False):
    """Frequency vs centroid-les vs centroid-native (optionally + gradient)."""
    from .experts import ExpertBank
    from .router import Router

    def run(factory, label):
        router = Router(spec, bank=ExpertBank(spec, seed=seed,
                                             bias_decay=bias_decay),
                        seed=seed, bias_decay=bias_decay)
        pf = factory()
        res = evaluate(spec, router, pf, tokens=tokens, seed=seed, stream=stream)
        res["name"] = label
        return res

    freq = run(lambda: FrequencyPrefetcher(spec), "frequency")
    les = run(lambda: CentroidPrefetcher(spec, mode="les"), "centroid-les")
    native = run(lambda: CentroidPrefetcher(spec, mode="native"), "centroid-native")
    out = {
        "frequency": freq,
        "les": les,
        "native": native,
        "native_gain_pp": round(100 * (native["mean_recall"] - les["mean_recall"]), 2),
        "native_vs_frequency_pp": round(100 * (native["mean_recall"] - freq["mean_recall"]), 2),
    }
    if with_gradient:
        out["gradient"] = run(lambda: GradientPrefetcher(spec, mode="native"), "gradient-native")
    return out
