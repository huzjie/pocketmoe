# Recipe: a report where every number can be defended

**Goal:** a performance document that survives a reviewer asking "under what conditions".

## Structure that works

For each claim, four lines and no more:

```
quantity         value
conditions       device, quant, context, kv bits, seed, samples
how measured     analytic roofline / per-layer simulation / mock eval
what would move it   the one input this number is most sensitive to
```

`pocketmoe report` emits exactly this shape. The "what would move it" line is the one that
stops an argument: it tells the reviewer which knob to turn instead of which paragraph to
dispute.

## Do not quote a required number alone

```
wrong:  "30 tok/s needs an 86.7% hit rate"
right:  "30 tok/s needs 86.7% hits; pinning at 3 GiB yields 39.4% measured"
```

The first sentence is a demand. The second is a finding, and it is the one that leads somewhere
— in this case to prefetch, 2-bit cold experts, and traffic concentration.

## Report the tie

When two methods land on the same score, say so and report the secondary metric that
distinguishes them:

```
GRPO        0.000 -> 0.750   entropy 0.175   grad norm 0.161
JustRL-II   0.000 -> 0.750   entropy 0.198   grad norm 0.090
ablation    0.000 -> 0.500
```

The endpoint ties; the √L term is worth +0.25; the gradient norm differs by 1.8×. A report that
reported only the endpoint would have hidden the only real effect in the experiment.

## Always show the measurement next to the theory

```
 k  accept  speedup  theory
 3   0.500  1.48x    1.44x
```

Two columns that agree to within 3% is a much stronger claim than one column. Where they
disagree, you have found a bug — the serial-verification bug showed up as measured 1.00× against
theory 1.44×.

## Generate it

```bash
python -m pocketmoe report --out reports/pocketmoe.md
python -m pocketmoe eval --samples 4 --out reports/eval.md
```

Both write markdown with the provenance table at the top: spec, quant, cold quant, device, ctx,
kv bits, samples. If that table is missing, the numbers below it are anecdotes.

## What to leave out

Do not report a hit rate without the capacity that produced it, a tok/s without the context
length, or a speedup without the acceptance rate. Every one of those omissions makes the number
unreproducible while looking precise — which is worse than not reporting it.
