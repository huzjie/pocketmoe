# FAQ

**Is this a benchmark of MiniCPM5?**
No. It is arithmetic over published dimensions. `pocketmoe doctor` prints the ceiling (52.87
tok/s) next to the published 52 tok/s so you can see the accounting is calibrated, but the
numbers are a model of a device, not a measurement of one.

**Why 52.87 and not 52?**
The published 52 tok/s is itself rounded. Ours comes from `2 × 2.27B / 240 GFLOP/s = 18.91 ms`
per step. The 1.7% difference is the difference between two roundings, not a disagreement.

**Why does "4-bit" show 5.00 bits per weight?**
`effective_bits = weight_bits + scale_bits / group_size`. `q4_k_m` stores 32-bit scales per
32-weight group, so 4 + 1 = 5. Every format in `pocketmoe quants` reports this, because a model
that "does not fit" at 4 bits usually does not fit at 5.

**Why is the hit rate so low (39.4%) when the Zipf model says 97%?**
Because the synthetic traffic is flatter than a Zipf over 160 experts. `implied_skew` clamps at
its grid floor for exactly this reason. The consequence is that the headline conclusion is
conservative: real traffic that is more concentrated does better, and `calibrate` shows how much
(`bias_decay 0.4` + native prefetch + 2-bit cold → 0.759 hits, 29.2 tok/s).

**Why is `bias_decay` bigger when traffic is flatter?**
Because it is a *decay* exponent on a popularity bonus, not a Zipf exponent on traffic. A large
decay concentrates the bonus on the first few experts, leaving the rest to the (roughly uniform)
prototype scores. ADR 0003 exists because these two conventions were once both named `skew`.

**Can I use a real model?**
Not out of the box. `runtime.backends` declares four adapters (llama.cpp, MLX, LiteRT, vLLM)
with their formats, devices and whether they support batched verification; each raises
`NotImplementedError` unless the corresponding package is installed. The mock is the only
implemented backend, on purpose: a planner should not need a 9 GB download to answer a question
about memory.

**Why does `pitfall` in the training comparison show a tie?**
Because at chain length 10 both GRPO and per-token advantage reach 0.75. The measurable effect
is the √L term (+0.25) and the shape of the update (gradient norm 0.161 vs 0.090). Reporting
the tie is the point — see `docs/training.md`.

**How do I add a model?**
Construct an `ArchSpec` and add it to `core.spec.SPECS`:

```python
from pocketmoe.core.spec import ArchSpec
ArchSpec(name="my-model", hidden=3072, n_layers=32, vocab=131072, ...)
```

Everything downstream — budget, roofline, scheduler, KV, report — reads only the spec.

**How do I add a task family?**
Drop a JSON file in `pocketmoe/eval/fixtures/` (see that directory's README) and run
`pocketmoe eval --fixtures`. No code change.

**Does it work offline?**
Yes, and that is testable: no module imports anything outside the standard library, and nothing
opens a socket except `runtime.server` when you explicitly start it.
