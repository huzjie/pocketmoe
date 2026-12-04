# Changelog

All notable changes to this project. Dates are the release date.

## 1.0.0

First complete release: accounting, scheduling, runtime, agent, training and a CLI that
ties them together. Stdlib only, Python 3.8+.

### Accounting (`pocketmoe.core`)
- `ArchSpec` reconstruction of MiniCPM5-15B-A2.5B from layer dimensions: 14.77B total /
  2.27B active, −1.55% / −9.22% against the published 15B / 2.5B.
- 10 quantisation formats with `effective_bits = weight_bits + scale_bits / group_size`
  (q4_k_m is 5.00 effective bits, not 4).
- Analytic decode roofline: 52.87 tok/s at 100% hits on a 3 GiB phone, compute bound,
  18.91 ms per step. Reproduces the published 52 tok/s to 1.7%.
- `hit_rate_for_target` inverts the roofline by bisection: 30 tok/s needs 86.7% hits with
  4-bit cold experts, 73.3% with 2-bit.
- RSS budget planner: 3 GiB / q4 / 8K context → 952 of 4320 expert slots pinned (22.0%).

### Scheduling (`pocketmoe.moe`)
- Per-layer decode simulator with a real cache, three eviction policies (`lru`, `sink`,
  `heavy`) and a prefetch profile that separates "predicted" from "predicted in time".
- `CentroidPrefetcher`: online nearest-centroid routing features plus a persistence
  log-odds residual. Mean recall 0.386 vs 0.261 for frequency counting (+12.5 pp).
  `GradientPrefetcher` is kept as a measured-negative control.
- Renamed the traffic knob to `bias_decay` and documented that a *larger* value flattens
  routing - it is the opposite direction from the Zipf exponent in `core.memory`, and the
  two used to share the name `skew`.

### KV (`pocketmoe.kv`)
- Paged KV cache with sink pinning and heavy-hitter policies.
- KV quantisation error model (relative error, logit perturbation, softmax TV bound) per
  bit width and temperature; the table now carries the temperature column.
- `best()` filters on the TV bound as well as residency, so the recommendation is no
  longer always "2-bit at the longest context".
- Prefix cache simulation: 4 turns × 256 tokens reuses 61.4% of blocks.

### Speculative decoding (`pocketmoe.spec`)
- `SpeculativeDecoder` with batched verification (one target call per loop, not per
  position), theory-vs-measured speedup side by side.
- Hard regression: greedy output is token-identical to plain greedy.
- k=3 is the measured optimum at 0.500 acceptance: 1.48× vs 1.44× theory.

### Agent (`pocketmoe.agent`)
- Tool loop with a 7-tool registry, sandbox, budget accounting and compaction.
- Balanced-brace tool-call parser replacing a regex that silently dropped
  `{"id":...,"name":...}` payloads.
- 5 dialects round-trip: codex, claude-code, opencode, deepseek, generic.
- Sandbox refuses path escapes, symlink escapes and deny-listed names (`write=` used to be
  passed to `resolve()`, which meant every "blocked" result was really a TypeError).

### Thinking (`pocketmoe.think`)
- Inspectable difficulty gate. Hard-marker weight raised to 0.15 and threshold lowered to
  0.10: at 0.06/0.45 a prompt like "debug why the counter overflows" scored 0.07 and hybrid
  mode never opened the gate.
- Verify-and-refine with honest accounting: an unverified candidate counts as wrong.
  Accuracy 0.600 → 0.825 → 0.850 → 0.875 over four rounds, with the marginal column shown
  because it is not monotone.

### Training (`pocketmoe.train`)
- GRPO (response-level) baseline, JustRL-II (token-level critic + √L advantage scaling),
  and a no-length-scale ablation, all on a tabular policy with a known optimum.
- Result: 0.0 → 0.75 for both methods, 0.5 with the √L term removed.
- MOPD multi-teacher distillation with per-domain weighting: KL to specialist 0.0098 vs
  0.488 for uniform weights on the same domain (up to 162× better on `agent`).

### Runtime and server (`pocketmoe.runtime`)
- Engine tying budget → capacity → decode path → tokens, with speculative on/off.
- OpenAI-compatible HTTP server: `/health`, `/metrics`, `/v1/models`, `/v1/plan`,
  `/v1/chat/completions` with SSE. Streaming now closes the connection instead of relying
  on `Connection: keep-alive` with no `Content-Length`, which hung clients reading to EOF.

### CLI (`pocketmoe.cli`)
- 11 commands: `doctor`, `plan`, `bench`, `calibrate`, `eval`, `train`, `agent`, `think`,
  `kv`, `serve`, `report`; plus `quants`, `devices`, `specs`, `presets`.
- `doctor` runs 17 checks and re-derives the numbers the docs quote, including the backend
  capability table and the external task fixtures.

### Backends and fixtures
- `runtime.backends`: four declared adapters (llama.cpp, MLX, LiteRT, vLLM) with formats,
  device kinds, max batch and a `batched_verify` flag. None is imported; each raises a clear
  `NotImplementedError` when the package is absent.
- `eval.loader` + `pocketmoe/eval/fixtures/*.json`: external task sets, wired to
  `pocketmoe eval --fixtures` and `--list-fixtures`.

### Packaging
- `pyproject.toml` with a console script, no runtime dependencies.
- Dockerfile, compose file, Kubernetes manifests, Helm chart.
- GitHub Actions: 3 OS × 3 Python versions, plus a tagged release workflow that verifies
  the wheel installs into a clean venv before publishing.
