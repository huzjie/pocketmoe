"""Token features used by the router and by the prefetch predictors.

A token's vector at layer L+1 is an 88/12 mix of its vector at layer L and a
layer-specific perturbation, and its base vector is a mix of its own hash and its
topic vector. Two consequences, both intentional:

* cross-layer expert prediction is possible at all (that is the published
  prefetch mechanism);
* it can never be perfect, because layer perturbation and router noise remain.

Without the topic term, adjacent tokens are statistically unrelated and the
"previous token at the next layer" signal is pure noise - see moe/stream.py.
"""
import math

from ..core.rng import fnv1a_32

FEAT_DIM = 12
LAYER_MIX = 0.88      # how much of layer L survives into layer L+1
TOPIC_MIX = 0.40      # how much of the sentence topic survives into a token
POS_WEIGHT = 0.08     # small positional drift, like RoPE doing its thing


def _hash_unit(*parts):
    return (fnv1a_32(*parts) / 4294967296.0) * 2.0 - 1.0


def base_vector(token_id, dim=FEAT_DIM):
    return [_hash_unit("tok", token_id, i) for i in range(dim)]


def layer_perturbation(layer, dim=FEAT_DIM):
    return [_hash_unit("lyr", layer, i) for i in range(dim)]


def normalize(vec):
    n = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / n for v in vec]


def token_features(token_id, layer, pos=0, dim=FEAT_DIM, topic=None):
    """Feature vector for ``token_id`` when it is processed at ``layer``."""
    base = base_vector(token_id, dim)
    if topic is not None:
        base = [(1.0 - TOPIC_MIX) * base[i] + TOPIC_MIX * topic[i] for i in range(dim)]
    pert = layer_perturbation(layer, dim)
    pos_term = math.sin(pos * 0.017) * POS_WEIGHT
    out = []
    for i in range(dim):
        v = LAYER_MIX * base[i] + (1.0 - LAYER_MIX) * pert[i]
        if i % 3 == 0:
            v += pos_term
        out.append(v)
    return normalize(out)


def next_layer_features(token_id, layer, pos=0, dim=FEAT_DIM, topic=None):
    """What the same token will look like one layer down."""
    return token_features(token_id, layer + 1, pos, dim, topic)


def concat(a, b):
    return list(a) + list(b)
