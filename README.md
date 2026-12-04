# pocketmoe

**On-device MoE, done as arithmetic instead of vibes.** Given the published shape of a
sparse mixture-of-experts model, this package answers three questions with numbers you can
re-derive by hand: what fits in a memory budget, what happens to throughput when the
experts do not fit, and which of the usual tricks (pinning, prefetch, speculative decode,
KV quantisation) actually buys you anything.

No GPU. No weights. No network. Every backend is a deterministic mock whose competence is a
single `skill` knob, so a result is reproducible from a config file and a seed.

```bash
git clone https://github.com/huzjie/pocketmoe && cd pocketmoe
python -m pocketmoe doctor          # 17 checks across every layer
python -m pocketmoe plan            # what fits in 3 GiB
python -m pocketmoe bench           # four measurements, each against a claim
python -m pocketmoe report --out reports/pocketmoe.md
```

Nothing to install: Python 3.8+, standard library only.

---

## The model it is built around

MiniCPM5-15B-A2.5B, as published: 28 layers, hidden 2048, 160 routed + 1 shared expert per
MoE layer, 16 experts active per token, 524288 token context, sparse MoE with 15B total and
2.5B active parameters.

Reconstructing the parameter count from those dimensions gives **14.77B total / 2.27B
active**, i.e. −1.55% and −9.22% against the headline numbers. That gap is the model card
being round about layer norms, embeddings and the dense first layer; it is printed by
`pocketmoe doctor` on every run so you can decide whether it matters for your purpose.

The point of the reconstruction is not to audit someone else's model. It is that **once you
can compute the parameter count, you can compute the byte count, and once you have the byte
count the rest of the questions become arithmetic.**

## The three numbers that decide everything

| quantity | value | where it comes from |
|---|---|---|
| decode step at 100% cache hits | **52.87 tok/s** (18.91 ms) | compute-bound: 2 × 2.27B params / 240 GFLOP/s |
| expert bytes per token, no cache | 16 × 27 layers × 1.9 MiB ≈ 820 MiB | 4.85 effective bits/weight |
| flash time per token, no cache | ≈ 241 ms at 3.4 GB/s | 820 MiB / 3.4 GB/s |

52 tok/s is what the device does when nothing has to be fetched. Everything else in this
repo is about the gap between that and reality, and about the fact that **the gap is not
about compute — it is about whether the expert you need is in RAM.**

The published figure for this model is 30 tok/s at a 3 GiB RSS limit. Solving the roofline
for the hit rate that produces 30 tok/s gives **86.7%** with 4-bit experts, or **73.3%** if
the experts that get paged in are 2-bit instead. That is the entire engineering problem
stated as one number:

```
30 tok/s  <=>  86.7% of routed experts already resident   (4-bit cold)
30 tok/s  <=>  73.3% of routed experts already resident   (2-bit cold)
```

With a 3 GiB budget and 4-bit weights you can pin 952 of 4320 expert slots — **22.0% of the
table**, which the simulator measures at a **39.4% hit rate** on a realistic traffic model.
Pinning alone does not get you there. Prefetching with the routing-aware predictor lifts it
to **50.7%**. Still short. Add 2-bit cold experts *and* concentrated traffic and you land at
**75.9% hits / 29.2 tok/s** — which is how the published number is reached, and why it needs
all three tricks at once.

## What is in here

| module | what it does | the interesting part |
|---|---|---|
| `core` | accounting: params, bytes, quant formats, roofline, budget plan | a decode-step model that reproduces 52.87 tok/s and tells you which resource binds |
| `moe` | router, expert cache, prefetch, per-layer scheduler | an online-centroid prefetcher that beats frequency counting by **+12.5 pp** of recall |
| `kv` | paged KV, KV quantisation error, prefix cache | 512K context is 14 GiB at fp16 and 3.5 GiB at 4-bit — a paging problem, not a cache problem |
| `spec` | draft/verify speculative decoding | token-identical to greedy, 1.48× at k=3, and a proof that serial verification gives 1.0× |
| `agent` | tool loop, sandbox, 5 tool-call dialects | round-trips codex / claude-code / opencode / deepseek / generic without loss |
| `think` | think-vs-fast gate, verify-and-refine | a difficulty gate you can inspect, and where its marginal return collapses |
| `train` | GRPO baseline, token-level JustRL-II, MOPD distillation | the √L term is worth **+0.25 success**; domain weights matter **162×** more than KL direction |
| `runtime` | engine + OpenAI-compatible HTTP server | `/v1/chat/completions` with SSE, on the standard library |
| `eval` | task fixtures, unbiased pass@k, report | every number carries its conditions |
| `runtime.backends` | 4 declared adapters (llama.cpp, MLX, LiteRT, vLLM) | each states whether it supports batched verification, which decides if speculative decoding can work at all |
| `cli` | 11 commands + 5 listings | `doctor` is the one to run first |

## Command line

```
pocketmoe doctor      verify the install: accounting, scheduling, decode, agent, server
pocketmoe plan        memory plan for a device/quant/context, and what the hit rate must be
pocketmoe bench       roofline, scheduler, speculative and prefetch measurements
pocketmoe calibrate   solve for the conditions that reach a target tok/s
pocketmoe eval        task fixtures with accuracy, pass@k, cost and energy
pocketmoe train       GRPO vs token-level JustRL-II, or MOPD distillation
pocketmoe agent       run the tool loop, test the sandbox, translate dialects
pocketmoe think       plan a think budget, or measure verify-and-refine
pocketmoe kv          KV cost by context/format, feasibility, prefix reuse
pocketmoe serve       OpenAI-compatible HTTP API with streaming
pocketmoe report      one markdown file with every measured number
pocketmoe backends    declared adapters, formats, and batched-verify support
```

Every command takes `--config FILE` or `--preset NAME`, plus `--device`, `--quant`,
`--ctx`, `--kv-bits`, `--json`. Six configs ship in `configs/`, eight presets in
`pocketmoe.core.presets`.

## Two things it will tell you that you may not want to hear

**Pinning is not enough, and the model card's own numbers say so.** At 3 GiB you can hold
22% of the expert table. You need 87% hits. The gap is not a bug in the allocation — it is
the reason native prefetch training exists.

**Frequency counting does not predict expert routing.** A prefetcher that ranks experts by
historical frequency gets 0.261 recall. One that tracks per-topic centroids and the
persistence of the previous token's experts gets 0.386. The mechanism is not "smarter
statistics", it is that routing is locally correlated in a way a global histogram has no
vocabulary for.

## Scope and honesty

* The backends are **mock models**, not MiniCPM5. Throughput numbers come from a roofline
  and a layer-by-layer simulator, not from a phone. They are internally consistent and
  reproduce the published ceiling to 1.7%; they are not a benchmark of anyone's kernel.
* The traffic model is synthetic (topic-local, Zipf-ish bias). Real routing may be more or
  less concentrated; `pocketmoe calibrate` prints the measured hit rate so you can see which
  assumption your conclusion depends on.
* Training is on a **tabular policy** with a known optimum, chosen so that credit-assignment
  claims can be verified against ground truth instead of against a leaderboard.
* Nothing here downloads a model, and no module imports a third-party package.

MIT licensed. See `docs/` for the derivations and `INTRO.md` for the narrative version.
