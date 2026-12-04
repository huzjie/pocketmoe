# 0004 — Synthetic traffic, with the assumption printed

**Status:** accepted, with a known limitation

## Context

Expert hit rate is the number that decides whether the model runs, and it depends entirely on
how concentrated routing is. Real routing traces for this model are not public, and inventing a
trace and then quoting precise-looking hit rates would be the worst kind of false precision.

## Decision

Generate traffic from an explicit, inspectable model (`moe.stream.TokenStream` +
`moe.experts.ExpertBank`):

* `n_topics = 12`, `topic_len = 16`, `hot_set = 24` experts per topic, `jump = 0.12`
* routing score = prototype dot product + popularity bonus + Gaussian noise (`ROUTER_NOISE = 0.12`)
* `ROUTER_NOISE` was calibrated from 0.55 down to 0.12 by requiring that the predictor top out
  "well below 1.0" — at 0.55 no predictor could beat 0.2 recall, which is a property of the
  noise, not of the predictor

Outputs always print the measured hit rate **next to** the required hit rate, never the
required one alone.

## Consequences

* The simulator reaches **0.394** hit rate with 952 pinned slots while the Zipf model predicts
  0.973 for the same residency at skew 1.8. The synthetic stream is much flatter than a Zipf.
  Therefore the headline conclusion is conservative: a real deployment with more concentrated
  traffic will do better, and `calibrate` shows exactly how much better
  (`bias_decay 0.4` + native prefetch + 2-bit cold experts → 0.759 hits, 29.2 tok/s).
* Every hit-rate claim in the docs is paired with the config that produced it.
* The `implied_skew` helper clamps to its grid floor, which is itself the signal that the
  synthetic traffic sits outside the Zipf family. Recorded rather than hidden.

## Alternatives

Fit a Zipf to the router's own output and pretend the numbers transfer (rejected: the fit only
holds for the model that generated it), or omit the hit-rate number entirely and report only
the ceiling (rejected: the hit rate is the whole question).
