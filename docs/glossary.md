# Glossary

Terms used precisely in this repository, with the number they correspond to here.

| term | meaning here | typical value |
|---|---|---|
| **active parameters** | parameters multiplied by an input, per token | 2.27B for this model |
| **total parameters** | every parameter in the checkpoint | 14.77B reconstructed |
| **residency** | fraction of expert slots that are pinned | 22.0% at 3 GiB / q4 / 8K |
| **hit rate** | fraction of routed experts already resident when needed | 39.4% measured with pinning |
| **prefetch recall** | fraction of routed experts the predictor named in advance | 0.386 for the native centroid model |
| **prefetch accuracy** | fraction of prefetched experts that arrived in time | 0.85 native, 0.74 LES 1.0 |
| **exposed IO** | flash time that compute could not hide | 18.56 ms/step at hit rate 0.85 |
| **bound** | which resource limits the step: `compute`, `flash-io`, `mixed` | `flash-io` below ~0.95 hits |
| **effective bits** | weight bits plus amortised scale bits | 5.00 for q4_k_m |
| **bias decay** | router popularity-bonus decay; larger = flatter traffic | 1.5 default |
| **skew (Zipf)** | traffic concentration exponent; larger = more concentrated | 1.3 implied by 22% → 86% |
| **admission** | cache policy that lets a miss (or prefetch) take a slot | vs `pinned`, which does not |
| **TV bound** | total-variation bound on softmax change from KV quantisation | 0.025 at 8-bit |
| **acceptance rate** | Γ of drafted tokens the target accepts | 0.500 at k=3 |
| **pass@k** | unbiased estimator over `n` samples | `1 - Π(n-c-i)/(n-i)` |
| **skill** | the mock model's single competence knob | 0.8 default |
| **chain length** | number of dependent decisions in a training task | 10 |
| **advantage spread** | variance of per-token advantages in a rollout | 0.0007 (vs 0 per response) |

## Two pairs that are easy to confuse

**Residency vs hit rate.** Residency is what you allocate; hit rate is what you get. 22%
residency produced a 39.4% hit rate because the pinned set covers a disproportionate share of
traffic — and 97% in the Zipf model, because that model assumes more concentration.

**Prefetch recall vs prefetch accuracy.** Recall is a property of the predictor (did it name the
right experts?). Accuracy is a property of the pipeline (did they arrive in time?). The
scheduler consumes accuracy; `moe.prefetch.compare` measures recall. Conflating them is how
"our prefetcher has 40% recall" turns into "our prefetcher is useless" when the pipeline
actually hides most of the miss cost.
