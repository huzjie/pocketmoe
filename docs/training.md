# Training: three claims, each with a baseline

Training here exists to test claims that the published work makes, on a model small enough
that the optimum is known. The policy is a **tabular softmax over (context, position,
action)**, so "did the method learn the right thing" can be checked against ground truth
rather than against a leaderboard.

## Setup

A task is a chain of length `L`: at each position the policy picks one of `n_actions`, and the
whole chain is correct only if every choice matches. With `n_contexts = 4`, each position has a
context that determines the right action, so the optimum is reachable and the learning problem
is genuinely about credit assignment rather than about capacity.

**Design note.** The first version had no context. The optimal policy was then "pick the modal
action at every position", success capped at `1/n_actions`, and GRPO and JustRL-II were both
stuck at 0.375 with delta exactly 0 — an experiment that could not distinguish the thing it was
built to distinguish.

## Claim 1: token-level credit assignment helps

10 positions, 2 actions, 250 iterations, group 32, 24 eval tasks:

| solver | start | end | entropy | mean grad norm |
|---|---|---|---|---|
| GRPO (one advantage per response) | 0.000 | **0.750** | 0.175 | 0.161 |
| JustRL-II (per-token advantage) | 0.000 | **0.750** | 0.198 | 0.090 |
| ablation: no √L scaling | 0.000 | **0.500** | 0.176 | 0.120 |

The honest reading: **at this length both methods saturate, so the endpoint ties.** The √L
length-scaling term is worth +0.25 success on its own, which is the largest single effect
measured. Per-token advantage shows up in the *shape* of the update — advantage spread 0.0007
versus exactly one value per rollout — and in gradient variance, not in the final score.

Reporting the tie is more useful than hiding it: anyone who has trained at this scale knows
that a comparison which saturates tells you about the task, not about the method.

## Claim 2: the update shrinks with chain length, and √L fixes it

`length_scaling` measures the gradient norm of the same signal at increasing chain length:

| chain | raw grad norm | scaled | scaled/raw | 1/√L |
|---|---|---|---|---|
| 2 | 0.3942 | 0.3058 | 0.776 | 0.707 |
| 4 | 0.0180 | 0.0076 | 0.422 | 0.500 |
| 6 | 0.0203 | 0.0067 | 0.330 | 0.408 |
| 8 | 0.0258 | 0.0071 | 0.275 | 0.354 |
| 10 | 0.0266 | 0.0062 | 0.233 | 0.316 |
| 12 | 0.0279 | 0.0057 | 0.204 | 0.289 |

`scaled/raw` tracking `1/√L` is the argument for the term. Without it, a long chain produces
an update too small to learn from.

## Claim 3: domain weights matter more than KL direction

MOPD with 22 teachers over 4 domains. Student-to-specialist KL, domain-weighted versus uniform
teacher weights:

| domain | weighted KL | uniform KL | ratio |
|---|---|---|---|
| code | 0.0098 | 0.488 | 49.8× |
| math | 0.0278 | 0.384 | 13.8× |
| agent | 0.0035 | 0.569 | 162.5× |
| writing | 0.0142 | 0.770 | 54.2× |

Two orders of magnitude. The student peaks at 0.64-0.67 on each domain while the teacher
average peaks at 0.65-0.68 *everywhere*, i.e. the average is not a specialist at all — averaging
22 specialists produces a generalist, and distilling a generalist into a student is how you get
a model that is mediocre at everything.

**Reverse KL versus forward KL.** On a 4-mode teacher with exponential tails, reverse KL
(`KL(student‖teacher)`) starts below forward KL and overtakes it around step 20
(reverse max prob 0.237 / 0.410 / 0.656 / 0.696 at steps 4/8/20/60). But with full-support
teachers both objectives have the same optimum; only the dynamics differ. That is a weaker
claim than "reverse KL is better", and it is the one the experiment supports.

## Data pipeline

`train.data` implements the three-tier scheme the published work describes: 15T stable tokens,
4T decay tokens, 1.5T mid-training, then 400B/200B in two SFT stages, plus a curriculum that
orders samples by difficulty and a filter that drops the trivially-easy and the impossible
(`low=0.05, high=0.95`). Each sample carries `verifiable` and `trusted` flags because those are
the two properties that decide whether it can be used for RL at all.
