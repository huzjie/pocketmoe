# Scheduling: cache policy, prefetch, and the exposed-IO model

The roofline says what throughput a hit rate buys. This layer produces the hit rate.

## Per-layer simulation

The analytic model treats a token as one compute window and one IO window. Real decode
interleaves 27 MoE layers, so a miss in layer 3 can overlap compute in layer 4. The simulator
does it per layer:

```
compute_L = max(2 * active_params_per_layer / flops, kv_bytes / dram_bw)
misses_L  = routed experts not in cache
io_L      = misses_L * cold_expert_bytes / flash_bw
exposed_L = accuracy * max(0, io_L - compute_L * depth) + (1 - accuracy) * io_L
tok/s     = 1 / (sum(compute_L) + sum(exposed_L))        # per token
```

**Calibration note.** An early version returned `1 / total` with `total` summed over all
simulated tokens, so reported throughput fell 8× when the run length went from 1 to 8. If a
simulator's answer depends on how long you ran it, you are measuring the simulator.

## Cache policies

Three, all talking to the same `ExpertCache`:

| policy | admission | eviction | when it wins |
|---|---|---|---|
| `lru` | any miss | least recently used | never, in these workloads |
| `pinned` | nothing | nothing | when the hot set is known in advance |
| `sink` | any miss | LRU except the first N blocks | when some experts are structurally always used |
| `heavy` | any miss | lowest accumulated gate mass (H2O-style) | when traffic is bursty |

`pinned` is what a static deployment does: rank experts by traffic, pin the top 952, never
change them. It is also the baseline everything else has to beat, and at 3 GiB it reaches
**0.394** hit rate.

## Prefetch

Three predictors, all sharing the same interface (`observe` / `predict`):

**`FrequencyPrefetcher`** — rank by historical frequency. This is the obvious baseline and it
gets **0.261** mean recall. It cannot do better, and the reason is structural: the routing
decision for token *t* correlates with the decision for token *t−1* within a topic, and a
global histogram has no way to represent "hot one step ago".

**`GradientPrefetcher`** — a linear scorer trained online with margin updates, kept in the
tree as a measured-negative control: **0.399** recall at more cost than the centroid model.
It was the obvious first choice, and it lost. The root cause is that the residual block was
being fed in as a symmetric feature, so the model could not distinguish "this expert was hot"
from "this expert is cold".

**`CentroidPrefetcher`** — the one that ships. Three additive terms:

```
score(e) = centroid_similarity(e) + popularity(e)/n + persistence_log_odds(e)
```

* `centroid_similarity` — online nearest centroid over the routing feature vector, with
  shrinkage `n/(n+shrink)` so an expert seen twice does not get a confident centroid.
* `popularity` — global frequency, damped by `1/n`. Present, but deliberately the weakest term.
* `persistence_log_odds` — `log((hit+1)/(seen-hit+1))` over "was this expert used by the
  previous token in this topic". This is where the +12.5 pp comes from.

Measured mean recall over 27 layers, 48 tokens: frequency 0.261, centroid+LES 0.371,
centroid+native **0.386**.

## Prefetch accuracy vs prefetch recall

Two different quantities, easy to conflate:

* **recall@k** — did the predictor name the expert that gets routed? Measured by
  `moe.prefetch.compare`.
* **prefetch accuracy** — of the experts you prefetched, how many arrived in time to hide
  their latency? Modelled as a profile (`NO_PREFETCH`, `LES_10` = 0.74, `NATIVE` = 0.85).

The scheduler consumes the profile; the predictor is what produces recall. Keeping them apart
means you can ask "what if prediction were perfect?" without changing the predictor, which is
how the 30 tok/s ceiling is calculated.

## What the numbers say

At 3 GiB, 952 pinned slots, ctx 8192:

| scheme | policy | hit rate | tok/s |
|---|---|---|---|
| no prefetch | pinned | 0.374 | 5.73 |
| LES 1.0 profile | admission | 0.586 | 9.01 |
| native profile | admission | 0.586 | 9.40 |

Prefetch nearly doubles throughput and still lands at 9.4 tok/s, because 0.586 is far from
the 0.867 the roofline needs for 30 tok/s. The remaining distance is bought with concentrated
traffic and 2-bit cold experts — see `recipes/01-fit-a-model-on-a-phone.md`.

## The knob that used to be called `skew`

Traffic concentration is controlled by `bias_decay`. **Larger = flatter.** That is the
opposite of a Zipf exponent, where larger = more concentrated, and `core.memory` uses the Zipf
convention. Both knobs were once called `skew`, which produced two tables that appeared to
contradict each other while both being correct. They are now named differently and the ADR
records why.
