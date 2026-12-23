# Shared expert down projection in decode

[简体中文](../zh/precision/shared-down.md) · [Ada validation](ada.md) · [GPU timelines](../benchmarks/cutlass-traces.md)

The Q8_0 down projection uses one warp per output row for 512 → 2,048
(Qwen4) and 640 → 2,560 (Flash-Next). This covers single-token calls and
two to eight tokens in exact mode. Paired projections, explicit streaming
loads, other shapes and the alternative multi-column reduction keep their
usual dispatches.

Four lanes share a 32-value weight block. The warp visits eight blocks at
a time, so each row takes two steps on Qwen4 or three on Flash-Next.
The last step at width 640 uses 16 lanes. All lanes participate in the
final reduction. `__fadd_rn` keeps each scaled integer dot rounded before
the addition, preserving the generic four-warp reduction order.

An XOR addition puts the same partial sum in two lanes. Each step
uses those lanes to keep results for different tokens. For two tokens,
the first step keeps token 0 in the low half and token 1 in the high
half. The remaining four steps reduce both tokens together. For larger
windows, successive steps divide the warp into four or eight groups.
When the window does not fill all groups, only valid groups store results.
Blocks contain eight warps for one or two tokens and four otherwise.
Scratch, weight layout and FP32 outputs are unchanged.

## Checks · development A/B, RTX 4090 at 450 W

Run `mmvq_multi_parity --exclusive-cuda --bench`. For each shape and
window size compare two random matrices against the streamed one-token
kernel, the paired kernel for multiple tokens, and a double-precision
CPU dot product on the decoded blocks. The fixture checks guards and a
fixed token at both ends of the window. A second test uses distinct
inputs for every token to detect permutations. The one- and eight-token
outputs also match frozen hashes.

| Model | Max absolute / relative vs GPU | Max absolute / relative vs CPU | Hash, 1 / 8 tokens |
|---|---:|---:|---|
| Qwen4 | 0 / 0 | 7.034e-06 / 2.930e-03 | `67ec428239cf5923` / `090a63e6000cbaa1` |
| Flash-Next | 0 / 0 | 7.132e-06 / 6.422e-03 | `b7e830f4b19703e1` / `852daf24def0c393` |

The sm_89 and sm_86 builds use 25–40 registers per thread, no shared
memory and no spills. Only sm_89 ran on hardware. At two, four and
eight tokens the sm_89 code uses 5, 6 and 9 warp shuffles per row,
down from 10, 20 and 40. One store instruction writes all tokens.

## Projection · development A/B, RTX 4090 at 450 W

CUDA 13.3. For one token the baseline uses four warps for four rows
and combines their contributions in shared memory. For two to eight
tokens it uses one warp per row with a separate XOR sum and store for
each token. The candidate uses one warp per row at every width and
shares the final reduction across tokens.

Each CUDA graph cycles through 192 distinct matrices, covering 204
or 318.75 MiB. Discard two warmups and take the median of 12 graph
timings per run. Average the two medians per build in A/B/B/A order.
Throughput counts the packed weight bytes once per call.

| Model | Tokens | µs | GB/s | Time saved |
|---|---:|---:|---:|---:|
| Qwen4 | 1 | 2.732 → 2.194 | 407.9 → 507.8 | 19.68% |
| Qwen4 | 2 | 2.256 → 2.257 | 493.8 → 493.6 | -0.04% |
| Qwen4 | 3 | 2.279 → 2.282 | 488.9 → 488.1 | -0.15% |
| Qwen4 | 4 | 2.304 → 2.279 | 483.6 → 489.0 | 1.11% |
| Qwen4 | 5 | 2.380 → 2.266 | 468.1 → 491.7 | 4.79% |
| Qwen4 | 6 | 2.453 → 2.284 | 454.3 → 487.9 | 6.89% |
| Qwen4 | 7 | 2.597 → 2.341 | 429.0 → 475.8 | 9.84% |
| Qwen4 | 8 | 2.803 → 2.410 | 397.5 → 462.3 | 14.01% |
| Flash-Next | 1 | 3.232 → 2.894 | 538.6 → 601.4 | 10.44% |
| Flash-Next | 2 | 2.990 → 2.954 | 582.3 → 589.3 | 1.19% |
| Flash-Next | 3 | 3.039 → 3.002 | 572.7 → 579.8 | 1.22% |
| Flash-Next | 4 | 3.105 → 3.018 | 560.6 → 576.7 | 2.79% |
| Flash-Next | 5 | 3.169 → 3.014 | 549.3 → 577.6 | 4.89% |
| Flash-Next | 6 | 3.312 → 3.002 | 525.6 → 579.8 | 9.34% |
| Flash-Next | 7 | 3.586 → 3.143 | 485.4 → 553.9 | 12.35% |
| Flash-Next | 8 | 3.759 → 3.223 | 463.2 → 540.2 | 14.26% |

Nsight Compute uses application range replay with clock and cache
controls disabled. Measure a sweep of 192 matrices after one warmup
sweep. The table reports per-call averages. L2 reads count requested
32-byte sectors. Instruction counts sum all warps in the grid. The
graph overwrites one output buffer, so DRAM writes exclude stores
retained in cache.

| Width | Tokens | DRAM reads (KiB) | DRAM writes (KiB) | L2 reads (KiB) | Warp instructions |
|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 1,089 → 1,089 | 3 → 3 | 1,167 → 1,167 | 511,488 → 227,328 |
| 512 | 2 | 1,089 → 1,088 | 3 → 3 | 1,239 → 1,240 | 282,624 → 274,432 |
| 512 | 4 | 1,089 → 1,089 | 3 → 3 | 1,383 → 1,383 | 411,648 → 374,784 |
| 512 | 8 | 1,089 → 1,089 | 3 → 3 | 1,671 → 1,672 | 667,648 → 563,200 |
| 640 | 1 | 1,701 → 1,701 | 3 → 3 | 1,800 → 1,800 | 664,320 → 381,440 |
| 640 | 2 | 1,700 → 1,700 | 3 → 3 | 1,887 → 1,891 | 478,720 → 468,480 |
| 640 | 4 | 1,700 → 1,701 | 3 → 3 | 2,067 → 2,068 | 688,640 → 640,000 |
| 640 | 8 | 1,701 → 1,700 | 3 → 3 | 2,427 → 2,428 | 1,113,600 → 980,480 |

At one token, warp instruction counts dropped by 55.6% on Qwen4 and
42.6% on Flash-Next. The barrier stall metric fell from 29.2% and 19.4%
to zero. DRAM reads changed by less than 1 KiB per call at every
measured width. At two tokens the instruction reduction was only
2.9% and 2.1%, respectively.

## Engine · development A/B, RTX 4090 at 450 W

Run `qwada-bench` in A/B/B/A order with two repetitions per process and
seed 47. Use the default fixture order without a warmup. Test plain
decode with `--spec 0` and the two drafters with a maximum window of eight.
Use exclusive CUDA, RAM n-grams, full pinned expert mirrors, 16 CPU
workers, INT8 KV and a 32,768-token context. Disable adaptive swaps,
PCIe balancing and suffix drafting.

With and without drafting, Qwen4 keeps 10,240 GPU expert slots and
Flash-Next keeps 7,233. No expert blobs were read from disk during
inference. The prefill tests have no prefix reuse.

Medians of four observations per build. The change column uses tokens/s.

| Model and drafter | Fixture | ms/window | Passes/s | Tokens/s | Change |
|---|---|---:|---:|---:|---:|
| Qwen4 plain | conv | 3.899 → 3.906 | 256.45 → 256.03 | 256.45 → 256.03 | -0.16% |
| Qwen4 DFlash2 | conv | 5.772 → 5.766 | 173.26 → 173.44 | 451.33 → 451.79 | +0.10% |
| Qwen4 DFlash2 | struct | 7.634 → 7.634 | 131.00 → 130.99 | 980.43 → 980.88 | +0.05% |
| Qwen4 DFlash2 | prose | 5.305 → 5.302 | 188.50 → 188.60 | 355.67 → 355.41 | -0.07% |
| Flash-Next plain | conv | 12.756 → 12.707 | 78.40 → 78.70 | 78.40 → 78.70 | +0.38% |
| Flash-Next MTP | conv | 19.454 → 19.424 | 51.40 → 51.48 | 99.82 → 99.97 | +0.16% |
| Flash-Next MTP | prose | 19.796 → 19.817 | 50.52 → 50.46 | 95.21 → 95.10 | -0.11% |

Prefill control at 16,384 tokens, with throughput based on median prompt time.

| Model and drafter | Prompt ms | Tokens/s |
|---|---:|---:|
| Qwen4 DFlash2 | 942.30 → 941.20 | 17,387.2 → 17,407.6 |
| Flash-Next MTP | 2,140.20 → 2,126.25 | 7,655.4 → 7,705.6 |

All decode timing ranges overlapped. There is no clear single-request
throughput gain. Earlier [32K GPU timelines](../benchmarks/cutlass-traces.md)
show why a shorter projection can have little effect on a request.
In plain decode, 98.9% of Qwen4's projection time and 99.95% of
Flash-Next's overlapped other kernels. These fractions use the union of
other kernels' execution intervals across 32 generated tokens. Concurrent
requests remain untested.

For the greedy check, each model generated 64 tokens for each of 12
prompts with a 49,152-token context limit. All 1,536 tokens matched
the saved baseline. As KV grew, Flash-Next moved from 7,233 to 7,208
and then 7,131 slots in both builds. Qwen4 retained all 10,240 slots.
