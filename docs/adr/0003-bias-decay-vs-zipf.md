# 0003 — The traffic knob is called `bias_decay`, not `skew`

**Status:** accepted

## Context

Two places model traffic concentration:

* `core.memory.zipf_coverage(p, n, s)` — `s` is a **Zipf exponent**. Larger `s` = more
  concentrated. Top 22% of experts covers 86% of traffic at `s ≈ 1.3`.
* `moe.experts.ExpertBank` — adds a popularity bonus `2.4 / (order+1)^k` to each expert's
  routing score. Larger `k` = the bonus decays faster = fewer experts are boosted = **flatter**
  traffic.

Both were called `skew`. Measured hit rate fell as `skew` rose, while the coverage curve said
it should rise, and two tables in the docs contradicted each other while both being correct.

## Decision

Rename the router-side knob to `bias_decay` and document the direction in the docstring and in
`docs/scheduling.md`:

```
bias_decay 0.6  ->  hit 0.663 at 952 slots
bias_decay 1.0  ->  hit 0.490
bias_decay 1.5  ->  hit 0.400
bias_decay 2.5  ->  hit 0.337
```

`core.memory` keeps `skew` as a Zipf exponent, and `Router.observed_skew()` fits a Zipf
exponent to measured traffic — that function is the bridge between the two conventions and the
reason the naming collision was worth fixing rather than documenting around.

## Consequences

* `calibrate` no longer prints an `implied_skew` derived from the router knob, because the
  quantity it was computing was not the Zipf exponent it claimed to be.
* `implied_skew(residency, n, target_hit)` in `core.memory` still exists and is used by
  `doctor`, but it clamps at the grid floor of 1.0 for the synthetic traffic, which means the
  synthetic traffic is flatter than any Zipf in the grid. That is a fact about the traffic
  model (ADR 0004), not about the router.
