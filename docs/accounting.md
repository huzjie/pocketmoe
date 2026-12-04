# Accounting: from layer dimensions to tok/s

Everything in this document is arithmetic you can check with a calculator. That is the point:
if the accounting is wrong, every downstream conclusion is decoration.

## 1. Parameters

For a decoder layer with hidden size `h`, GQA attention, and a mixture-of-experts FFN:

```
attn   = h*h (q) + h*kv_dim (k) + h*kv_dim (v) + h*h (o)
dense  = gate + up + down = 3 * h * ffn
moe    = (3 * h * expert_ffn) * (n_experts + n_shared) + router
```

For MiniCPM5-15B-A2.5B (`h=2048`, `ffn=8192`, `expert_ffn=512`, `n_experts=160`,
`n_shared=1`, `n_layers=28`, `n_dense_layers=1`, `vocab=130560`, `kv_dim = 2*128`):

| component | parameters |
|---|---|
| attention (28 layers) | 499,122,176 |
| dense MLP (layer 0) | 50,331,648 |
| routed experts (160 × 27 layers) | 13,589,544,960 |
| shared experts (1 × 27 layers) | 84,934,656 |
| routers (27 layers) | 8,847,360 |
| embedding | 267,386,880 |
| lm head | 267,386,880 |
| **total** | **14,767,554,560** |

Against the published 15B that is −1.55%. The gap is real and explicable: rounding, whether
`lm_head` is tied, how normalisation parameters are counted.

Active parameters per token keep attention, the dense layer, the shared expert, the routers
and the embedding, but only `n_active_experts = 16` of the 160 routed experts:

```
active = 2,269,577,216   (−9.22% vs 2.5B)
```

The larger gap on the active count is the interesting one: 16/160 of the routed experts is
10%, and the published 2.5B implies a slightly larger share. Both numbers are printed by
`pocketmoe doctor` so the discrepancy is never hidden.

## 2. Bytes

`effective_bits = weight_bits + scale_bits / group_size`. For `q4_k_m` that is
`4 + 32/32 = 5.00` bits per weight — the reason a "4-bit" model is never 4 bits.

```
fixed_bytes = params * effective_bits / 8
            = 702.15 MiB     (embedding resident, lm_head tied off)
```

## 3. The decode step

```
compute_s = 2 * active_params / device_flops
io_s      = misses_per_token * expert_bytes / flash_bw
hidden    = accuracy * min(io_s, compute_s * overlap_depth)
total     = max(compute_s, io_s)  -  hidden      (floored at compute_s)
```

Two caps matter:

* `total` never goes below `compute_s`. You cannot decode faster than you can compute.
* `hidden` never exceeds `io_s`. A perfect predictor does not create bandwidth.

With `iphone18promax` (240 GFLOP/s, 3.4 GB/s) and 4-bit experts:

| hit rate | tok/s | exposed IO | bound |
|---|---|---|---|
| 0.00 | 4.00 | 231 ms | flash-io |
| 0.50 | 8.01 | 106 ms | flash-io |
| 0.85 | 26.69 | 18.6 ms | flash-io |
| 0.95 | 52.87 | 0 ms | compute |
| 1.00 | 52.87 | 0 ms | compute |

The knee at 0.95 is the whole story: below it you are buying bandwidth with cache hits,
above it you are compute bound and more caching does nothing.

## 4. Inverting it

`hit_rate_for_target` bisects on hit rate. Results for this device:

| target | 4-bit cold | 2-bit cold |
|---|---|---|
| 20 tok/s | 0.800 | 0.600 |
| 30 tok/s | 0.867 | 0.733 |
| 40 tok/s | 0.900 | 0.800 |

The 2-bit column is not free: `kv/quant_kv` and `core.quant` both carry a quality penalty,
and `int2` has `quality_delta = 0.120` — an order of magnitude worse than `q4_k_m`'s 0.005.
Halving the miss cost by halving precision is a trade, not a trick.

## 5. The budget plan

```
rss = fixed + kv + scratch + runtime + headroom + hot_pool
```

At 3 GiB / q4_k_m / ctx 8192 / kv 8-bit: fixed 702.15 MiB, kv 112.00 MiB, scratch 192 MiB,
runtime 96 MiB, headroom 6% = 184.32 MiB, leaving **1.74 GiB** for the expert hot pool, or
**952 of 4320 slots (22.0%)**.

The plan reports `fits` and a list of `warnings`; it never silently clamps. A configuration
that does not fit says so and exits non-zero from `pocketmoe plan`.
