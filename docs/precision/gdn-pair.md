# Paired GDN projections

[简体中文](../zh/precision/gdn-pair.md) · [Ada validation](ada.md)

The GDN verification path projects QKV and Z from the same packed Q8_1
input. A single kernel streams 16-row tiles from both matrices. With
matching formats and complete tiles it specializes these shapes in the
double-buffered path. Mixed formats and partial tiles use the generic
pair. The model counts refer to the UD-IQ4_XS packs.

| Model | Layers | Format | Inputs | QKV + Z outputs | Staged tiles |
|---|---:|---|---:|---:|---:|
| Qwen4 | 30 | Q5_K | 2,048 | 8,192 + 4,096 | 3 |
| Flash-Next | 35 | Q6_K | 2,560 | 10,240 + 6,144 | 2 |
| Flash-Next | 1 | Q8_0 | 2,560 | 10,240 + 6,144 | 2 |

For Q5_K, each warp multiplies packed activation codes by an integer
matrix of ones once per input fragment. These exact 32-code sums are
reused for each tile's minimum correction. Scales, minima and high
bits are unpacked once per half-block. A 32-byte gap between staged
rows spreads reads across shared-memory banks. Global rows stay at
1,408 bytes. The three formats keep the original integer dots, FP32
scale operations and reduction order.

## Parity

Development comparison with `ec169f51` on an RTX 4090 at 450 W.
Run `dense_tc_parity --exclusive-cuda`. Across all 16 pairs, both
output hashes matched the previous kernels using the same test
object. Each output was bitwise consistent at widths 1–8. The three
specialized pairs also matched the generic pair bit for bit when
shortening the other matrix by one row. Repeated inputs in the first
and last positions agreed.

The CPU reference dequantizes both operands and accumulates in FP64.
Relative error divides the maximum absolute error by the largest
absolute reference value. Both builds gave the same errors.

| Format | Matrix | Eight-column hash | Max absolute error | Relative error |
|---|---|---|---:|---:|
| Q5_K | QKV | `c55120edb0e933fe` | 2.119e−4 | 9.005e−8 |
| Q5_K | Z | `2b11f7f076360bc7` | 2.056e−4 | 9.249e−8 |
| Q6_K | QKV | `8ee2c216c1739281` | 4.235e−4 | 8.948e−8 |
| Q6_K | Z | `c5e8370056347be0` | 4.678e−4 | 1.079e−7 |
| Q8_0 | QKV | `fb3c433bf0251aec` | 2.399e−5 | 1.217e−7 |
| Q8_0 | Z | `9f5cb9a0d87a19ba` | 2.253e−5 | 1.168e−7 |

Compute Sanitizer reported no errors in memcheck and synccheck on
`--pair-only`, and no racecheck hazards on the eight-column launch
of each specialization.

## Projection time

Development A/B on an RTX 4090 at 450 W against `ec169f51`. Each
cell averages the two run medians for that build in A/B/B/A order.
Each run warms up once and times seven graph replays per case. The
streaming graphs cycle through 24, 12 and 9 distinct weight copies
for Q5_K, Q6_K and Q8_0 respectively. Warm graphs use the same
weights 16 times. Both columns measure one paired launch in µs.

```sh
dense_tc_parity --exclusive-cuda --bench-only --bench-pair
dense_tc_parity --exclusive-cuda --bench-only --bench-pair --bench-warm
```

| Format | Tokens | Streaming µs | Change | Warm µs | Change |
|---|---:|---:|---:|---:|---:|
| Q5_K | 1 | 20.370 → 19.200 | -5.74% | 14.195 → 8.930 | -37.09% |
| Q5_K | 2 | 20.330 → 19.175 | -5.68% | 14.295 → 8.960 | -37.32% |
| Q5_K | 3 | 20.435 → 19.265 | -5.73% | 14.330 → 9.020 | -37.06% |
| Q5_K | 4 | 20.395 → 19.285 | -5.44% | 14.495 → 9.600 | -33.77% |
| Q5_K | 8 | 20.930 → 19.480 | -6.93% | 15.520 → 10.265 | -33.86% |
| Q6_K | 1 | 36.720 → 36.480 | -0.65% | 15.010 → 14.105 | -6.03% |
| Q6_K | 2 | 36.735 → 36.480 | -0.69% | 15.040 → 14.140 | -5.98% |
| Q6_K | 3 | 36.650 → 36.560 | -0.25% | 15.170 → 14.235 | -6.16% |
| Q6_K | 4 | 36.930 → 36.685 | -0.66% | 15.640 → 14.715 | -5.91% |
| Q6_K | 8 | 37.195 → 37.120 | -0.20% | 16.445 → 15.490 | -5.81% |
| Q8_0 | 1 | 45.215 → 44.865 | -0.77% | 13.440 → 12.885 | -4.13% |
| Q8_0 | 2 | 45.390 → 44.945 | -0.98% | 13.535 → 13.015 | -3.84% |
| Q8_0 | 3 | 45.400 → 44.940 | -1.01% | 13.635 → 13.180 | -3.34% |
| Q8_0 | 4 | 45.565 → 45.100 | -1.02% | 13.980 → 13.665 | -2.25% |
| Q8_0 | 8 | 45.935 → 45.625 | -0.67% | 14.720 → 14.690 | -0.20% |

## Memory traffic

Cold Nsight Compute replay, eight columns, RTX 4090 at 450 W.
All launches use 128 blocks of 256 threads.

| Format | Warp instructions | Shared load conflicts | L2 read sectors | DRAM read MB |
|---|---:|---:|---:|---:|
| Q5_K | 5,217,792 → 4,032,512 | 1,449,984 → 147,764 | 626,478 → 624,362 | 17.354 → 17.348 |
| Q6_K | 7,450,368 → 6,898,688 | 491,990 → 491,862 | 1,196,123 → 1,177,166 | 34.512 → 34.459 |
| Q8_0 | 4,450,944 → 4,027,136 | 655,490 → 655,837 | 1,509,357 → 1,492,088 | 44.662 → 44.608 |

The 16-byte Q5_K padding prototype nearly eliminated bank conflicts
but raised L2 read sectors from 626,471 to 896,998. The selected
32-byte padding cuts conflicts by about 90% and keeps L2 reads
slightly below baseline.

| Format | Registers/thread | Shared bytes/block |
|---|---:|---:|
| Q5_K | 109 → 122 | 77,952 → 79,488 |
| Q6_K | 120 → 98 | 77,568 → 77,568 |
| Q8_0 | 116 → 80 | 97,408 → 97,408 |

The new kernels compiled without spills for sm_89 and sm_86. Only
sm_89 was run. Parallel `nvcc --time` totals for `dense_tc.cu` were
22.39 s and 21.67 s respectively. The sm_89 build of `qsa_mid.cu`,
which includes the shared implementation, took 8.15 s.

## Model measurements

Development A/B against `ec169f51` on the RTX 4090 at 450 W. The
engine used exclusive CUDA, RAM n-grams, full pinned expert mirrors,
INT8 KV, 16 workers and up to eight tokens per verification window.
Adaptive swaps, PCIe balancing, suffix drafting, prompt and conversation
caches were off. There were no expert blob reads from the model file
during requests.

With a 49,152-token cap, 12 greedy requests per model reproduced all
1,536 output IDs. Qwen4 DFlash2 used 10,240 GPU slots and prompts of
14,337–32,767 tokens. Flash-Next MTP used prompts of 4,095–32,767 tokens.
Both Flash-Next builds went from 7,233 to 7,208 and then 7,131 slots as
the KV cache grew. All 12 pairs of expert hit and lookup counts matched.

The `qwada-bench` runs used a 32,768-token cap and fixed placements
of 10,240 and 7,233 GPU slots respectively. Each model ran in A/B/B/A
order, two repetitions per run, seed 47 and no extra warm-up.
The table shows medians of four samples per build. Verify time weights
each width's median by its share of windows. Passes count verification
windows and tokens count output IDs. All structured checksums passed.

| Model and drafter | Task | Verify ms | ms/window | Tokens/window | Passes/s | Tokens/s | Change |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen4 DFlash2 | conv | 4.910 → 4.865 | 5.606 → 5.572 | 2.614 → 2.610 | 178.39 → 179.48 | 465.29 → 467.51 | +0.476% |
| Qwen4 DFlash2 | struct | 6.697 → 6.636 | 7.433 → 7.368 | 7.494 → 7.502 | 134.54 → 135.72 | 1,008.68 → 1,019.09 | +1.032% |
| Qwen4 DFlash2 | prose | 4.482 → 4.421 | 5.174 → 5.100 | 1.899 → 1.896 | 193.27 → 196.07 | 365.23 → 369.95 | +1.291% |
| Flash-Next MTP | conv | 18.450 → 18.125 | 19.697 → 19.420 | 1.962 → 1.962 | 50.79 → 51.50 | 98.62 → 100.00 | +1.400% |
| Flash-Next MTP | prose | 19.264 → 18.882 | 20.171 → 19.887 | 1.894 → 1.894 | 49.59 → 50.29 | 93.46 → 94.77 | +1.402% |

For Qwen4 structured output, eight-token verification fell from
6.787 to 6.723 ms. All four candidate throughput measurements exceeded
the baseline range for structured output and prose. Conversation
ranges overlapped.

Flash-Next throughput ranges overlapped on both tasks. Baseline
conversation varied from 95.20 to 100.56 tokens/s across restarts
and the candidate from 98.05 to 101.17. The median increase is
within this variation. Expert hit rates stayed at 70.56% for
conversation and 68.00% for prose.

Fresh 16,384-token prompts in the same runs served as a prefill control.
All samples are included. The first Flash-Next baseline took 3,449.1 ms
on its first prompt and 2,057.9 ms on its repeat.

| Model and drafter | Prompt ms | Tokens/s |
|---|---:|---:|
| Qwen4 DFlash2 | 950.10 → 949.20 | 17,244.5 → 17,260.9 |
| Flash-Next MTP | 2,129.20 → 2,127.55 | 7,694.9 → 7,700.9 |
