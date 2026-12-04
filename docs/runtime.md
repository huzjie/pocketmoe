# Runtime: paging, speculative decode, and the HTTP surface

## Why paging is not optional

KV cache bytes for this model: `2 * kv_dim * n_layers * bytes_per_element * ctx`, with
`kv_dim = 2 heads × 128 = 256`:

| ctx | fp16 | int8 | int4 |
|---|---|---|---|
| 4096 | 112.00 MiB | 56.00 MiB | 28.00 MiB |
| 32768 | 896.00 MiB | 448.00 MiB | 224.00 MiB |
| 131072 | 3.50 GiB | 1.75 GiB | 896.00 MiB |
| 524288 | **14.00 GiB** | 7.00 GiB | 3.50 GiB |

At the published 512K context, the KV cache alone is 4.7× the entire 3 GiB budget. Context is
therefore a paging problem, not a cache-sizing problem, and `kv.pager` implements it as such:
fixed-size blocks, three eviction policies, and an explicit `sink` policy that pins the first
blocks because attention sinks are read by every later token.

Sink pinning matters at long context: evicting block 0 costs a re-read on *every* subsequent
token, so the eviction policy that looks best per-eviction is the worst per-decoding-step.

## Speculative decoding

Draft `k` tokens, verify in **one** batched target forward, accept the longest matching
prefix, then emit one bonus token from the target's own distribution.

```
expected speedup ≈ (1 - α^(k+1)) / ((1 - α)(1 + k·c))
```

with `α` the acceptance rate and `c` the draft cost as a fraction of a target step.

**The implementation trap.** Verification must be a single batched call. An early version
called the target once per drafted position, so 48 tokens cost 48 target calls and the
speedup was exactly 1.0× while the acceptance rate looked healthy. After batching, 48 tokens
cost 25 calls and the measured speedup matches theory:

| k | α | measured | theory | target calls |
|---|---|---|---|---|
| 1 | 0.485 | 1.32× | 1.35× | 33 |
| 3 | 0.500 | **1.48×** | 1.44× | 25 |
| 5 | 0.458 | 1.21× | 1.22× | 27 |
| 7 | 0.458 | 1.08× | 1.08× | 27 |
| 11 | 0.458 | 0.89× | 0.88× | 30 |

Two conclusions: the optimum is k=3, not the largest k; and beyond k≈5 the draft's marginal
quality collapses, so you pay for tokens you then reject.

**The exactness requirement.** In greedy mode the output must be token-identical to plain
greedy decoding. This is the one property that proves verification did not quietly change the
distribution, and it is a hard assertion in `pocketmoe doctor` and in the test suite.

## Prefix cache

Multi-turn agent sessions re-send a growing prefix. With block-level caching, turn *N* only
prefills the blocks it added:

| turn | tokens | blocks | reused | reuse |
|---|---|---|---|---|
| 0 | 320 | 20 | 0 | 0% |
| 1 | 576 | 36 | 20 | 55.6% |
| 2 | 832 | 52 | 36 | 69.2% |
| 3 | 1088 | 68 | 52 | 76.5% |

61.4% over four turns. The reuse ratio converges to `1 - turn_tokens / total_tokens`, which
is why long agent sessions are cheap after the first turn and why the first turn is not.

## Server

`runtime.server` is a `ThreadingHTTPServer` with five routes:

| route | returns |
|---|---|
| `GET /health` | status, version, model, estimated tok/s, device |
| `GET /metrics` | Prometheus text counters |
| `GET /v1/models` | model card as JSON, including reconstructed parameter counts |
| `GET /v1/plan?ctx=&kv_bits=` | memory plan for any context, at runtime |
| `POST /v1/chat/completions` | OpenAI schema, `"stream": true` for SSE |

`/v1/plan` is the unusual one and the most useful: it lets a client ask "what would 128K
context cost on this device" without restarting the server.

**SSE detail.** The streaming response has no `Content-Length`, so the connection must be
closed explicitly. Sending `Connection: keep-alive` and ending the body with `[DONE]` leaves a
client that reads to EOF blocked forever. The handler now sets `close_connection = True`
after the final frame.
