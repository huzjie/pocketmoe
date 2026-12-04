# Recipe: fit a 15B-A2.5B MoE onto a 3 GiB phone

**Goal:** reach the published 30 tok/s at a 3 GiB RSS budget, or know precisely why you cannot.

## Step 1 — compute the ceiling first

```bash
python -m pocketmoe plan --target 30
```

```
RSS budget           3.00 GiB
weights (resident)   702.15 MiB
KV cache             112.00 MiB
scratch              192.00 MiB
runtime              96.00 MiB
headroom (6%)        184.32 MiB
expert hot pool      1.74 GiB  <- this is the dial
pinned experts       952 / 4320 (22.0%)

to reach 30.0 tok/s you need a 86.7% expert hit rate
```

The number to internalise is 86.7%. Everything after this step is an attempt to produce it.

## Step 2 — measure what pinning gives you

```bash
python -m pocketmoe calibrate
```

```
pinned slots                 952 of 4320 experts (22.0%)
hit rate, pinning only       0.394  -> 5.89 tok/s
hit rate, + native prefetch  0.507  -> 7.94 tok/s
```

Two facts, both uncomfortable: pinning is 47 points short, and the best prefetch only halves
the gap. Neither is a bug — 22% residency cannot produce 87% hits unless traffic is far more
concentrated than this model assumes.

## Step 3 — buy the three things that actually move it

**More concentrated traffic.** If routing is more topic-local than the synthetic model,
`bias_decay` captures it:

| bias_decay | hit rate | tok/s |
|---|---|---|
| 0.4 | 0.759 | 15.76 |
| 0.6 | 0.702 | 12.90 |
| 1.0 | 0.614 | 10.06 |
| 1.5 | 0.580 | 9.28 |

**Cheaper misses.** Stream the cold experts at 2-bit while the hot set stays 4-bit:

| bias_decay | cold | hit | tok/s |
|---|---|---|---|
| 0.4 | off | 0.759 | 15.76 |
| 0.4 | int2 | 0.759 | **29.23** |

**In-time prediction.** `CentroidPrefetcher(mode="native")` with the native profile (0.85
accuracy) instead of LES 1.0 (0.74) is worth +3.7% throughput at the same capacity.

All three together, in `configs/phone-3gb-mixed.yaml` style:

```bash
python -m pocketmoe calibrate --target 30 --formats
```

## Step 4 — accept the trade you are making

2-bit cold experts have `quality_delta = 0.120` versus `q4_k_m`'s 0.005. That penalty applies
only to experts that were going to be paged in anyway, which is why the mixed configuration is
defensible — but it is a quality trade, not a free win. `pocketmoe quants` prints the table.

## Step 5 — write down which assumption your answer depends on

The 22% → 39.4% hit rate figure comes from a synthetic traffic model. If your real traffic is
more concentrated, you will land higher; if it is flatter, lower. The command prints the
measured hit rate next to the required one for exactly this reason: **never quote the required
number alone.**
