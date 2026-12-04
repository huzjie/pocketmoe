# Recipe: speculative decoding that actually speeds up

**Goal:** 1.4× decode speedup without changing the output distribution by one token.

## The two requirements, in priority order

1. **Exactness.** In greedy mode the output must be token-identical to plain greedy.
2. **Speedup.** Fewer target calls than tokens produced.

Get (1) before (2), because a fast wrong answer is worse than a slow right one and because a
bug in verification is invisible in the speedup number.

## The exactness check

```python
ref, _ = plain_greedy(target, prompt, 48)
got = SpeculativeDecoder(target, draft, k=3, mode="greedy").generate(prompt, 48)
assert ref == got.tokens        # this must never fail
```

It is check #9 in `pocketmoe doctor` and it is in the test suite. When this failed during
development it was always verification, never the draft.

## The performance trap

Verify all drafted positions in **one** batched target call:

```python
# right: one call per loop
logits, target_calls = target.batch(prompt + draft_tokens), 1

# wrong: one call per drafted position - 48 tokens cost 48 calls, speedup exactly 1.0x
for i, tok in enumerate(draft_tokens):
    logits = target.step(prompt + draft_tokens[:i])
```

The wrong version had a healthy acceptance rate and 1.00× speedup, which reads like "the idea
does not work" rather than "the implementation is serial".

## Tune k, do not maximise it

```bash
python -m pocketmoe bench --only speculative
```

```
 k  accept  speedup  theory  target calls
 1   0.485  1.32x    1.35x             33
 3   0.500  1.48x    1.44x             25
 5   0.458  1.21x    1.22x             27
 7   0.458  1.08x    1.08x             27
11   0.458  0.89x    0.88x             30
```

The theory column is `(1 - α^(k+1)) / ((1 - α)(1 + k·c))`. At k=11 the draft's marginal quality
has collapsed, so you pay for 11 drafted tokens and accept none of them. **The optimum is set
by the acceptance rate, not by the draft budget.**

## Draft model quality

`NGramDraft(order=2)` with a 4096-state context space and 20k training tokens was too sparse:
acceptance sat near 0.2. Dropping to `order=1` and training on `skill * 40000` tokens of the
target's own stream lifted acceptance to 0.5 — the draft needs to be *predictable*, not
expressive.

## Deploy

```bash
python -m pocketmoe serve --preset phone_3gb   # k=7 by default in EngineConfig
```

Watch `pocketmoe_spec_accepted`, `pocketmoe_spec_rejected` and `pocketmoe_spec_loops` on
`/metrics`: acceptance rate is the only number that tells you whether the draft is earning its
keep on your traffic.
