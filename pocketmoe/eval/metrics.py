"""Metrics: unbiased pass@k, exact match, throughput, and cost.

``pass@k`` uses the unbiased estimator from the Codex paper:
``1 - C(n-c, k) / C(n, k)``. The naive ``c/n`` biased version overstates a model
with one lucky sample, which is why it is worth implementing the product form
directly.
"""
import math


def pass_at_k(n, c, k):
    """Unbiased pass@k. n samples, c of them correct, looking at k."""
    if c <= 0:
        return 0.0
    if k > n:
        return 1.0
    if n - c < k:
        return 1.0
    num = 1.0
    den = 1.0
    for i in range(k):
        num *= (n - c - i)
        den *= (n - i)
    return 1.0 - num / den


def exact_match(pred, expected):
    return str(pred).strip() == str(expected).strip()


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def stdev(xs):
    xs = list(xs)
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def cost_usd(tokens_in, tokens_out, price_in_per_m=0.1, price_out_per_m=0.3):
    return (tokens_in / 1e6) * price_in_per_m + (tokens_out / 1e6) * price_out_per_m


def energy_note(tok_per_s, watts=3.5):
    """Seconds per 1000 tokens and the energy that implies at a given TDP."""
    if tok_per_s <= 0:
        return {"seconds_per_1k": None, "joules_per_1k": None}
    seconds = 1000.0 / tok_per_s
    return {"seconds_per_1k": round(seconds, 2), "joules_per_1k": round(seconds * watts, 1)}
