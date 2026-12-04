# Benchmark reference

Every table here is produced by a command in this repository, with the config in the caption.
If a number in the README disagrees with one below, the one below wins — it was generated.

## Roofline, `configs/phone-3gb.yaml`

`python -m pocketmoe bench --only roofline`

| hit rate | tok/s | bound |
|---|---|---|
| 0.00 | 4.00 | flash-io |
| 0.50 | 8.01 | flash-io |
| 0.70 | 13.34 | flash-io |
| 0.85 | 26.69 | flash-io |
| 0.90 | 40.03 | flash-io |
| 0.95 | 52.87 | compute |
| 1.00 | 52.87 | compute |

## Scheduler, 952 pinned slots

`python -m pocketmoe bench --only scheduler --tokens 32`

| scheme | policy | tok/s | hit rate |
|---|---|---|---|
| no prefetch | pinned | 5.73 | 0.374 |
| LES 1.0 | admission | 9.01 | 0.586 |
| native | admission | 9.40 | 0.586 |

## Prefetch recall, 32 tokens, 27 MoE layers

`python -m pocketmoe bench --only prefetch`

| prefetcher | mean recall |
|---|---|
| frequency | 0.2611 |
| centroid + LES 1.0 | 0.3712 |
| centroid + native | 0.3860 |

## Speculative decode, 48 tokens

`python -m pocketmoe bench --only speculative`

| k | acceptance | measured | theory | target calls |
|---|---|---|---|---|
| 1 | 0.485 | 1.32× | 1.35× | 33 |
| 3 | 0.500 | 1.48× | 1.44× | 25 |
| 5 | 0.458 | 1.21× | 1.22× | 27 |
| 7 | 0.458 | 1.08× | 1.08× | 27 |
| 11 | 0.458 | 0.89× | 0.88× | 30 |

## Calibration, 3 GiB

`python -m pocketmoe calibrate`

| target | 4-bit cold | 2-bit cold |
|---|---|---|
| 20 tok/s | 80.0% | 60.0% |
| 30 tok/s | 86.7% | 73.3% |
| 40 tok/s | 90.0% | 80.0% |

## Reaching 30 tok/s

`bias_decay` sweep with native prefetch, 952 slots:

| bias_decay | cold | hit rate | tok/s |
|---|---|---|---|
| 0.4 | off | 0.759 | 15.76 |
| 0.4 | int2 | 0.759 | **29.23** |
| 0.6 | int2 | 0.702 | 24.60 |
| 1.0 | int2 | 0.614 | 19.45 |
| 1.5 | int2 | 0.580 | 18.00 |

## Evaluation, 16 tasks

`python -m pocketmoe eval --samples 4`

| family | accuracy |
|---|---|
| swe | 1.00 |
| terminal | 0.75 |
| tool | 1.00 |
| math | 1.00 |
| **overall** | 0.9375 |

Solver skill sweep (1 sample): 0.2 → 0.188, 0.4 → 0.438, 0.6 → 0.875, 0.8 → 0.938,
0.95 → 1.000. Monotone is the minimum bar for the mock to be useful as a solver.

## Training, chain length 10

`python -m pocketmoe train`

| solver | start | end | entropy | grad norm |
|---|---|---|---|---|
| GRPO | 0.000 | 0.750 | 0.175 | 0.1609 |
| JustRL-II | 0.000 | 0.750 | 0.198 | 0.0896 |
| ablation, no √L | 0.000 | 0.500 | 0.176 | 0.1204 |

## KV cache

| ctx | fp16 | int8 | int4 |
|---|---|---|---|
| 4096 | 112.00 MiB | 56.00 MiB | 28.00 MiB |
| 32768 | 896.00 MiB | 448.00 MiB | 224.00 MiB |
| 131072 | 3.50 GiB | 1.75 GiB | 896.00 MiB |
| 524288 | 14.00 GiB | 7.00 GiB | 3.50 GiB |
