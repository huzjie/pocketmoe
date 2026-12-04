# 0002 — Deterministic mock backends instead of real weights

**Status:** accepted

## Context

A benchmark that needs a 9 GB download, a GPU and a supported runtime is a benchmark nobody
reruns. But a benchmark with fake numbers is worse than none.

## Decision

Ship a deterministic mock as the only implemented backend, and be explicit about what it can
and cannot say. `MarkovTarget` is an order-2 Markov chain over a 64-token vocabulary whose
competence is a single `skill` knob. `MockAgentModel` is a pattern matcher with the same knob.
`NGramDraft` is a draft model trained on `skill * 40000` tokens of the target's own stream.

Four real backends (`llama.cpp`, `ollama`, `mlx`, `vllm`) are **declared** in
`runtime.backend.BACKENDS` with their formats and devices, so `select_backend` can tell you
that GPTQ + Android is not a thing. None of them is imported.

## Consequences

* Every number in this repo is reproducible from `(config, seed)` in seconds on a laptop.
* Throughput numbers are **model output, not device measurements**. This is stated in the
  README, in every command's docstring, and in the report header.
* The mock's determinism depends on a good hash. The first version used plain FNV-1a, which
  returned 0.988 / 0.984 / 0.980 on consecutive inputs, so the mock agent picked the same
  branch six turns in a row and scored 0% success. The fix is a murmur-style finaliser in
  `core.rng._finalize`.
* Because the model is a Markov chain, "skill" is a probability of emitting the right token,
  which makes the eval accuracy curve monotone and therefore checkable: 0.2 → 0.188,
  0.4 → 0.438, 0.6 → 0.875, 0.8 → 0.938, 0.95 → 1.000.

## Alternatives

A tiny real model (still a download, still device-specific), or recording golden outputs from a
real run (not reproducible without the model). Rejected for the same reason: the planner's
inputs are dimensions and bandwidth, and those are already numbers.
