# Architecture

Ten packages, one direction of dependency: `core` knows nothing about the rest, `cli` knows
about everything. No module imports a third-party package, and the only files any of them
write are outputs the user asked for.

```
core/      accounting      spec, quant, devices, roofline, memory, miniyaml, config, presets
moe/       scheduling      stream, features, experts, router, cache, prefetch, les, scheduler
kv/        memory          pager, quant_kv, prefix_cache, budget
spec/      decoding        mock, verify, decode, tree
agent/     tool use        protocol, guard, tools, mock_model, loop, harness
think/     control         budget, controller, verify_refine
train/     learning        tasks, policy, critic, grpo, justrl, opd, mopd, data, loop
runtime/   serving         sampler, backend, metrics, engine, stream, server
eval/      measurement     tasks, metrics, harness, report
cli/       interface       11 commands + 4 listings
utils/     formatting      human, table, jsonio
```

## Why this split

The split follows the questions a deployment actually asks, in the order they are asked:

1. **What fits?** (`core`) — parameter reconstruction, quantisation, roofline, budget plan.
   This layer must be pure arithmetic, because it is the layer people will check by hand.
2. **What happens when it does not fit?** (`moe`) — routing, cache, prefetch, per-layer
   scheduling. This is where the interesting failure modes live.
3. **What else costs memory?** (`kv`) — the 512K context is 14 GiB at fp16, so context is a
   first-class constraint, not an afterthought.
4. **How do you hide latency?** (`spec`) — draft/verify, with an exactness requirement.
5. **What actually uses the model?** (`agent`, `think`) — tool loops and think budgets.
6. **How was it trained?** (`train`) — because the published prefetch accuracy comes from
   training, and the claim is testable.
7. **How do you serve it?** (`runtime`) — the OpenAI-compatible surface.
8. **How do you know any of this is true?** (`eval`, `cli doctor`) — measurement with the
   conditions attached.

## Data flow of one decode step

```
config ──► core.memory.plan ──► pinned_experts ─┐
                                                ├─► moe.scheduler.simulate ──► tok/s
config ──► core.roofline.decode_step ───────────┘                              │
                                                                               ▼
runtime.engine ──► spec.decode ──► tokens ──► runtime.server ──► HTTP/SSE
```

Two independent estimates of the same quantity: the analytic roofline assumes one overlap
window for the whole step, the simulator does it layer by layer. When they disagree, the
simulator is right and the roofline is a bound — which is exactly how they are used.

## Conventions

* **Deterministic everything.** No `random`, no `time`, no `os.urandom` in any model path.
  Hashes come from `core.rng.fnv1a_32`, which carries a murmur-style finaliser because the
  plain FNV construction produced 0.988 / 0.984 / 0.980 on consecutive inputs — not random
  enough to drive a simulation, and the resulting agent looped forever.
* **Dataclasses with `describe()`.** Every result type can serialise itself to JSON, so
  `--json` is uniform and the report generator reads the same objects the CLI prints.
* **Errors are typed.** `core.errors` has `ConfigError`, `BackendError`, `SandboxError`,
  `QuantError`. Nothing raises bare `Exception` on a modelling path.
* **No hidden global state.** The one module-level mutable is the metrics object, and it is
  injectable.
