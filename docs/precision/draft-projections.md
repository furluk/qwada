# Q4_K projections in DFlash2 and DMTP

[简体中文](../zh/precision/draft-projections.md) · [Qwen4](qwen4-35b-a3b.md) · [Flash-Next](qwen38-flash-next.md)

In exact mode, the eight-token BF16 output kernel shares each Q8_1 input
among several output rows. The output count must be at least 1,024 and
divisible by four. Other sizes keep their existing dispatch. A single
warp handles the separate 512-input case.

| Input width | Output rows per block | Warps per block |
|---:|---:|---:|
| 2,048 / 4,096 / 6,144 | 2 | 4 |
| 2,560 | 4 | 5 |
| 7,680 | 4 | 4 |

Each warp reads two 256-element weight blocks per iteration. With ten
blocks per row, a fifth warp handles the last two. Its partial sum is
added to warp zero's before adding warps one, two and three in order.
This reproduces warp zero's second iteration. With thirty blocks, only
three warps work on the last iteration. All warps reach the barrier.

One warp then finishes each row using the [shared expert reduction](shared-down.md).
This preserves the FP32 sum order and rounds only the final output to BF16.
Batched DMTP prompt projections retain four output rows and four warps per
block and use the same final reduction. The changes require no repacking,
additional persistent storage or graph workspace.

## Checks and profiling · RTX 4090 at 450 W, development A/B

Run `dflash2_parity --exclusive-cuda` and `mmvq_multi_parity --exclusive-cuda`.
The six draft hashes cover window sizes one to eight, including odd output
counts. They match the previous kernels. The BF16 outputs agree bit for bit
with one-column calls and the rounded generic FP32 results. Both batched
prompt shapes match separate eight-token calls exactly. Maximum absolute and
relative GPU errors are zero throughout.

The CPU reference dequantizes weights and accumulates in double precision.
For draft tests it reads the same Q8_1 inputs. For batched prompts it samples
the original BF16 inputs, so the errors include Q8_1 quantization. Relative
errors use a denominator floor of 1e-4 and can be large near zero.

| Test | Maximum absolute | Maximum relative | Normalized RMS |
|---|---:|---:|---:|
| Draft, all widths | 0.248874 | 0.015980 | — |
| Prompt, 2,048 → 1,024 | 0.175502 | 17.579 | 0.004102 |
| Prompt, 10,240 → 2,048 | 0.369581 | 6.316 | 0.003773 |

Compute Sanitizer found no memory, initialization, synchronization or race
errors in focused runs of the changed draft and prompt kernels. Builds for
sm_86 and sm_89 used 80–147 registers per thread without spills. Only sm_89
ran on hardware.

Compare with `de5fe9d7` in the same process. For eight tokens each CUDA graph
cycles through 24 different matrices. The four FFN working sets span 162–506.25 MiB
each. For 256 tokens, time four launches on one matrix per sample. Alternate
A/B then B/A. Discard two samples and average the medians of 24 samples from
each of two runs. GB/s counts packed weights once per call.

| Input → output | Tokens | µs | GB/s | Time saved |
|---|---:|---:|---:|---:|
| 2,048 → 12,288 | 8 | 28.48 → 18.54 | 497.1 → 763.7 | 34.9% |
| 6,144 → 2,048 | 8 | 15.66 → 10.60 | 452.1 → 667.7 | 32.3% |
| 2,560 → 15,360 | 8 | 46.62 → 26.52 | 474.4 → 833.9 | 43.1% |
| 7,680 → 2,560 | 8 | 25.80 → 15.58 | 428.6 → 709.7 | 39.6% |
| 2,048 → 1,024 | 8 | 4.18 → 3.78 | 282.1 → 312.3 | 9.7% |
| 2,048 → 4,096 | 8 | 11.53 → 7.55 | 409.4 → 625.3 | 34.5% |
| 2,048 → 5,120 | 8 | 13.20 → 8.96 | 446.7 → 658.4 | 32.2% |
| 4,096 → 2,048 | 8 | 9.08 → 7.64 | 519.6 → 617.8 | 15.9% |
| 2,048 → 1,024 | 256 | 55.92 → 50.62 | 21.1 → 23.3 | 9.5% |
| 10,240 → 2,048 | 256 | 416.48 → 396.02 | 28.3 → 29.8 | 4.9% |

Nsight Compute application range replay, after one warm sweep, with cache and
clock controls disabled. Per-call averages over 24 matrices for the eight-token
FFN kernels. L2 reads count requested 32-byte sectors. The graph reuses an
output buffer. Stores retained in cache do not appear as DRAM writes.

| Input | DRAM reads (KiB) | DRAM writes (KiB) | L2 reads (KiB) | Warp instructions |
|---:|---:|---:|---:|---:|
| 2,048 | 13,825 → 13,826 | 23 → 23 | 43,385 → 18,094 | 14,438,400 → 14,659,584 |
| 6,144 | 6,915 → 6,917 | 22 → 21 | 30,445 → 20,949 | 9,123,840 → 6,465,536 |
| 2,560 | 21,601 → 21,606 | 23 → 22 | 31,039 → 29,030 | 33,377,280 → 19,845,120 |
| 7,680 | 10,801 → 10,804 | 23 → 22 | 70,344 → 28,420 | 13,908,480 → 8,650,240 |

The 2,048-input gate/up kernel issues 1.5% more warp instructions but requests
58% fewer bytes from L2. The other three kernels reduce both counts. DRAM
reads change by less than 0.1% across all four shapes.

## Engine · RTX 4090 at 450 W, development A/B

Run `qwada-bench` on both UD-IQ4_XS packs with DFlash2, the Q4_K FFN and
a maximum window of eight. Flash-Next uses DFlash2 explicitly in this test.
Native MTP does not use these projections. Use exclusive CUDA, INT8 KV,
RAM n-grams, full pinned expert mirrors, 16 workers and a 32,768-token
context. Turn off adaptive swaps, PCIe balancing and suffix drafting.
Qwen4 holds 10,240 expert slots and Flash-Next 7,233. No expert blobs
were read from disk during inference.

Use seed 47 and the standard fixture order without a warmup. Alternate
A/B/B/A with two repetitions per process for DFlash2. For Qwen4 DMTP use
A/B/B/A then B/A/A/B with one repetition per process and a probability
threshold of 0.99. Report medians of four observations per build.
Flash-Next uses conversation and prose. The preliminary structured run
overlapped compilation and is excluded.

The commit and draft column is the median time from the end of verification
through preparation of the next window, in milliseconds. Take the median
over windows within each request first. The change column uses tokens/s.

| Model | Fixture | Commit and draft | ms/window | Passes/s | Tokens/s | Change |
|---|---|---:|---:|---:|---:|---:|
| Qwen4 DFlash2 | conv | 0.746 → 0.691 | 5.779 → 5.720 | 173.05 → 174.83 | 450.77 → 455.40 | +1.03% |
| Qwen4 DFlash2 | struct | 0.790 → 0.730 | 7.636 → 7.585 | 130.96 → 131.84 | 981.52 → 987.92 | +0.65% |
| Qwen4 DFlash2 | prose | 0.743 → 0.686 | 5.297 → 5.239 | 188.77 → 190.87 | 355.67 → 359.36 | +1.04% |
| Flash-Next DFlash2 | conv | 1.272 → 1.130 | 20.604 → 20.483 | 48.54 → 48.85 | 94.36 → 94.84 | +0.51% |
| Flash-Next DFlash2 | prose | 1.278 → 1.136 | 21.084 → 20.714 | 47.43 → 48.28 | 91.04 → 92.08 | +1.14% |
| Qwen4 DMTP | conv | 0.321 → 0.282 | 5.283 → 5.272 | 189.29 → 189.68 | 426.55 → 426.95 | +0.09% |
| Qwen4 DMTP | struct | 1.166 → 1.113 | 7.972 → 7.919 | 125.44 → 126.27 | 957.65 → 964.05 | +0.67% |
| Qwen4 DMTP | prose | 0.266 → 0.307 | 4.965 → 4.958 | 201.43 → 201.68 | 346.29 → 346.73 | +0.13% |

The time spent on commit and drafting fell in every DFlash2 comparison.
Request throughput ranges overlap for all DFlash2 fixtures except Qwen4
prose. On Flash-Next, the conversation results span 93.52–94.89 tokens/s
before and 93.05–97.90 after. Verification time and tokens per window vary.

DMTP first proposes a token with native MTP. It runs the additional
block only on selected windows. Group the commit and draft times by
the number of proposal probabilities in the next window's draft log
entry. Exclude terminal windows. The share column counts windows with
more than one proposal. Times are medians in ms.

| Fixture | Block share (%) | Native MTP only | With DMTP block |
|---|---:|---:|---:|
| conv | 33.3 → 33.3 | 0.207 → 0.199 | 1.062 → 1.006 |
| struct | 98.2 → 98.3 | 0.270 → 0.250 | 1.167 → 1.114 |
| prose | 30.4 → 30.4 | 0.202 → 0.203 | 1.055 → 1.006 |

The slowest candidate conversation run also spent 0.346 ms on native-only
windows, compared with about 0.2 ms in the other candidate runs. The
slowest baseline run reached 0.303 ms there. Both are included. The evidence for a throughput gain is strongest on
structured output, where almost every window runs the DMTP block.

Prefill control with 16,384 new tokens and no prefix reuse.

| Model | Prompt ms | Tokens/s |
|---|---:|---:|
| Qwen4 DFlash2 | 942.40 → 942.80 | 17,385.4 → 17,378.0 |
| Flash-Next DFlash2 | 2,176.60 → 2,143.95 | 7,527.3 → 7,642.0 |
| Qwen4 DMTP | 996.25 → 995.75 | 16,445.7 → 16,453.9 |

For the greedy check, each of Qwen4 DFlash2, Flash-Next DFlash2 and Qwen4
DMTP generated 64 tokens for each of 12 prompts with a 49,152-token context
limit. All 2,304 token IDs matched. As KV grew, Flash-Next moved from 7,233
to 7,210 and then 7,139 GPU expert slots in both builds. Qwen4 retained
all 10,240 slots with either drafter.
