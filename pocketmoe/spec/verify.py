"""Exact speculative sampling (Leviathan et al., 2022).

The guarantee: if you accept a draft token with probability ``min(1, p/q)`` and,
on rejection, sample from ``normalise(max(0, p - q))``, the token you emit is
distributed **exactly** as ``p``. Not approximately - exactly, for any q with
support covering p. Everything else in this file is bookkeeping around that
one-line proof.

This is the part people get wrong: they accept with ``min(1, p/q)`` but then, on
rejection, sample from ``p`` itself. That biases towards q's confident tokens and
silently degrades output. ``tests/test_spec_decode.py`` checks the empirical
distribution against ``p`` so the mistake cannot survive a test run.
"""
import math


def accept_probability(p_dist, q_dist, token):
    p = p_dist[token]
    q = q_dist[token]
    if q <= 0:
        return 1.0 if p > 0 else 0.0
    return min(1.0, p / q)


def residual_dist(p_dist, q_dist):
    """normalise(max(0, p - q)) - the distribution to sample from on rejection."""
    raw = [max(0.0, p - q) for p, q in zip(p_dist, q_dist)]
    z = sum(raw)
    if z <= 0:
        return list(p_dist)
    return [r / z for r in raw]


def verify(p_dist, q_dist, draft_token, accept_draw, resample_draw):
    """One verification step.

    ``accept_draw`` and ``resample_draw`` are pre-drawn uniforms so the whole
    pipeline stays deterministic given a seed.
    """
    a = accept_probability(p_dist, q_dist, draft_token)
    if accept_draw <= a:
        return draft_token, True
    residual = residual_dist(p_dist, q_dist)
    return _sample(residual, resample_draw), False


def _sample(dist, u):
    acc = 0.0
    for i, p in enumerate(dist):
        acc += p
        if u <= acc:
            return i
    return len(dist) - 1


def kl(p, q):
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0 and qi > 0:
            total += pi * math.log(pi / qi)
    return total


def expected_accepted(alpha, k, exact=True):
    """Expected tokens emitted per verification round.

    With per-token acceptance rate alpha and k draft tokens, the number of draft
    tokens accepted is geometric-truncated: E = (1 - alpha^(k+1)) / (1 - alpha),
    plus the bonus token the target always contributes.
    """
    alpha = min(0.999999, max(0.0, alpha))
    if alpha >= 0.999999:
        return float(k + 1)
    if exact:
        return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)
    # expected drafts accepted (excluding the bonus token)
    return alpha * (1.0 - alpha ** k) / (1.0 - alpha) if alpha < 1 else float(k)


def speedup(alpha, k, draft_cost_ratio=0.1):
    """Speedup vs plain autoregressive, ignoring batching effects.

    cost = 1 target step + k draft steps, each draft step costing
    ``draft_cost_ratio`` of a target step.
    """
    if k <= 0:
        return 1.0
    return expected_accepted(alpha, k) / (1.0 + k * draft_cost_ratio)


def optimum_k(alpha, draft_cost_ratio=0.1, kmax=16):
    best_k, best_s = 0, 1.0
    for k in range(1, kmax + 1):
        s = speedup(alpha, k, draft_cost_ratio)
        if s > best_s:
            best_k, best_s = k, s
    return best_k, best_s
