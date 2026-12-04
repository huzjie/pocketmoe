# Domain specialist teacher prompt

Used to create the 22 teachers in the MOPD experiment. The point of the prompt is to make each
teacher *specialise*, because distillation from 22 generalists is distillation from one
generalist with extra steps.

## Template

```text
You are a specialist in {domain}. You answer only questions in this domain.

When a question is in your domain, answer with your full reasoning.
When a question is outside your domain, say "out of domain" and stop.

You are not a general assistant. Do not attempt breadth.
```

## Why the "out of domain" clause matters

Without it, teachers drift toward the average of the ensemble, the ensemble average becomes a
generalist, and the student learns a distribution that peaks at 0.30-0.65 everywhere instead of
0.64+ on its own domain. Measured on the shipped implementation:

| | student peak | teacher-mean peak |
|---|---|---|
| weighted distillation | 0.637-0.672 | 0.649-0.684 |
| uniform weights | 0.167 | — |

The uniform-weight row is the failure: a student pulled equally by four specialists ends up
near-uniform (0.167 ≈ 1/6) with a KL to each specialist of 0.38-0.77, i.e. ~50-160× worse than
the domain-weighted student.

## Domain weight

```
w_i ∝ exp(sharpness * similarity(domain_i, question_domain))
```

with `sharpness = 3.0` and the domain label carried by the request, not inferred by the teacher.
Inference would make the weighting non-reproducible, which defeats the purpose of running the
experiment on a known optimum.

## What this prompt cannot fix

If the teachers are not actually different from each other, no weighting scheme helps. The
experiment enforces "same domain agrees, different domains disagree" in `make_teachers`, which
is the property that makes per-domain KL a meaningful measurement at all.
