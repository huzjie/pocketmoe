# Recipe: an expert prefetcher that beats frequency counting

**Goal:** predict which experts a token will route to, well enough to hide their fetch latency.

## Start with the baseline that looks right

Rank experts by historical frequency and prefetch the top-k per layer. Measured mean recall
over 27 layers, 48 tokens: **0.261**.

This is not a tuning problem. A global histogram has no representation for the one thing that
matters — *when* an expert was last used.

## Add the feature the histogram cannot express

Routing is locally correlated: the experts used by token *t* predict the experts used by token
*t+1*, and the correlation breaks when the topic changes. Encode it as a log-odds:

```python
def persistence_log_odds(hit, seen):
    return math.log((hit + 1.0) / (seen - hit + 1.0))
```

Three additive terms, then rank:

```python
score[e] = sim(features, centroid[e]) * shrinkage[e]   # online nearest centroid
         + popularity[e] / n[e]                        # global frequency, damped
         + persistence_log_odds(hit[e], seen[e])       # what just happened
```

with

```python
shrinkage[e] = n[e] / (n[e] + 3.0)     # an expert seen twice does not get a confident centroid
```

## Measure it against the alternatives

```bash
python -m pocketmoe bench --only prefetch
```

```
prefetcher       mean recall
frequency             0.2611
centroid-les          0.3712
centroid-native       0.3860
native beats frequency by +12.5 pp of recall
```

## Do not skip the negative control

A linear scorer trained online with margin updates was the obvious first choice. It reaches
0.399 recall but costs more compute than the centroid model and is slower end to end. It is
kept in the tree as `GradientPrefetcher` precisely so the "obvious" option has a measured
number attached instead of an opinion.

**What went wrong with it, and why it is instructive:** the persistence residual was fed in as
a symmetric feature, so the model could not distinguish "this expert was hot" from "this expert
was cold". Fixing the feature helped (native gain went from −3.96 pp to −1.34 pp) but never
beat the centroid model. A feature that is direction-dependent has to enter the model with its
sign intact.

## Apply it

```python
from pocketmoe.moe.prefetch import CentroidPrefetcher
from pocketmoe.moe.les import NATIVE
from pocketmoe.moe.scheduler import simulate

simulate(spec, "q4_k_m", device, capacity_slots=952, policy="admission",
         prefetcher=CentroidPrefetcher(spec, mode="native"), profile=NATIVE,
         tokens=32, ctx=8192)
```

Note `policy="admission"`: a `pinned` cache has no room to admit a prefetch, so the predictor's
work is discarded and the measurement looks like the predictor did nothing.
