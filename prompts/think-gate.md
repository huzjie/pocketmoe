# Think gate

Decision rule, evaluated per request, before any generation happens.

## Inputs

* `difficulty` ∈ [0, 1], computed from the request text (see below)
* `budget_remaining`, in tokens
* `mode` ∈ {`fast`, `think`, `hybrid`, `auto`}

## Rule

```
if mode == fast:   answer directly
if mode == think:  think with the full thinking budget
if difficulty < threshold: answer directly
otherwise:         think_tokens = min_think + (think_budget - min_think)
                                * (difficulty - threshold) / (1 - threshold)
                   if mode == auto and budget_remaining < think_tokens + 128:
                       answer directly (downgrade, do not truncate)
```

`threshold = 0.10`, `min_think = 128`.

## Difficulty scoring

```
+0.15 per intent marker (prove, derive, debug, refactor, optimise, design, compare, ...), cap 0.50
+0.05 per code marker (```, def , class , SELECT , import , function , =>), cap 0.20
+0.05 per math marker (∑, ∫, \frac, ^2, modulo), cap    0.15
+len(text) / 4000, cap 0.15
+context_tokens / 32000, cap 0.15
```

## Calibration note

The weights started at 0.06 per intent marker with `threshold = 0.45`. Under those numbers
"debug why the paging eviction counter overflows" scored 0.074 and **never** opened the gate, so
`hybrid` mode was indistinguishable from `fast` and the feature was dead code that looked
alive. The current numbers make a single intent word sufficient, which matches the intent of
the mechanism: a short prompt can be hard.

Verified outcomes at `threshold = 0.10`:

| prompt | difficulty | plan |
|---|---|---|
| "what is 2+2" | 0.00 | fast |
| "summarise this paragraph in one line" | 0.01 | fast |
| "rename tmp to scratch in every file under src/" | 0.01 | fast |
| "debug why the counter overflows after 2^31" | 0.17 | think 269 |
| "explain rope vs spring encoding, then prove the saving" | 0.18 | think 296 |

## The stopping rule for refinement

Verify-and-refine is not free: accuracy 0.600 → 0.825 → 0.850 → 0.875 over four rounds, at
1088 → 1442 → 1523 → 1578 tokens per problem. Marginal accuracy per 1k tokens is
0.636 / 0.306 / 0.460 — **not monotone**, which is why the loop stops on a gain threshold rather
than on a round count. A candidate that never verifies counts as wrong; an earlier version
counted it as correct and produced a flat 0.867 at every round with zero marginal gain, which
is how the bug was found.
