# Q4_K projections in DFlash2 and DMTP

[简体中文](../zh/precision/draft-projections.md) · [Qwen4](qwen4-35b-a3b.md) · [Flash-Next](qwen38-flash-next.md)

These projections write the context of prompts and lone requests. The
draft blocks use the [wide projections](shared-drafts.md) instead, so the
timings of FFN and attention shapes below describe the kernels only.

In exact mode the following Q4_K projections read Q8_1 activations and
write BF16 output. Widths are in elements. Other shapes and single-token
calls keep their generic dispatch.

| Input | Output | Tokens | Rows per block | Warps per block |
|---:|---|---:|---:|---:|
| 512 | Any | 8 | Up to 4 | 4 |
| 2,048 | 512 | 8 | 2 | 4 |
| 2,048 | 1,024 | 2–8 | 2 | 4 |
| 2,048 / 4,096 / 6,144 | ≥ 1,024, multiple of 4 | 8 | 2 | 4 |
| 2,560 | ≥ 1,024, multiple of 4 | 8 | 4 | 5 |
| 7,680 | ≥ 1,024, multiple of 4 | 8 | 4 | 4 |
| 10,240 | 2,048 | 5–8 | 4 | 4 |

For 512 inputs each warp handles a full row independently, including the
initial addition to positive zero. Wider projections share each input
across rows. For the Q4_K minimum correction, scale the sum of eight
signed bytes once per input before multiplying by each row's minimum.
The sum has magnitude at most 1,024. Its product with an FP16 scale
is exact in FP32, as is the original integer product with a six-bit
minimum. The final multiply and accumulation keep the same rounding.

Each warp reads two 256-element weight blocks per iteration. With ten
blocks per row, a fifth warp handles the last two. Its partial sum is
added to warp zero's before adding warps one, two and three in order.
This reproduces warp zero's second iteration. With thirty blocks, only
three warps work on the last iteration. All warps reach the barrier.

Warps exchange FP32 partial sums through shared memory. Each transfer
covers four adjacent tokens when possible, two for windows of two or six,
and one for odd windows. No padding is needed. One warp finishes each row
using the [shared expert reduction](shared-down.md).
This preserves the FP32 sum order and rounds only the final output to BF16.
Batched DMTP prompt projections retain four output rows and four warps per
block and use the same final reduction. The changes require no repacking,
additional persistent storage or graph workspace.

## Checks and profiling · RTX 4090 at 450 W, development A/B

Run `dflash2_parity --exclusive-cuda` and `mmvq_multi_parity --exclusive-cuda`.
The seven draft hashes cover window sizes one to eight, including odd output
counts. They match `1a69fe01`. The tests also check signed zero, incomplete
blocks and untouched storage past the output. The BF16 outputs agree bit for bit
with one-column calls and the rounded generic FP32 results. Both batched
prompt shapes match separate eight-token calls exactly. Maximum absolute and
relative GPU errors are zero throughout.

The CPU reference dequantizes weights and accumulates in double precision.
For draft tests it reads the same Q8_1 inputs. For batched prompts it samples
the original BF16 inputs, so the errors include Q8_1 quantization. Relative
errors use a denominator floor of 1e-4 and can be large near zero.

| Test | Maximum absolute | Maximum relative | Normalized RMS |
|---|---:|---:|---:|
| Draft, all widths | 0.249144 | 0.015980 | — |
| Prompt, 2,048 → 1,024 | 0.175502 | 17.579 | 0.004102 |
| Prompt, 10,240 → 2,048 | 0.369581 | 6.316 | 0.003773 |

Compute Sanitizer found no memory, initialization, synchronization or race
errors in focused runs of the changed draft and prompt kernels. Builds for
sm_86 and sm_89 used 40–156 registers per thread without spills. Only sm_89
ran on hardware.

Compare with `1a69fe01` in the same process. For two to eight tokens,
each CUDA graph cycles through 192 matrices of up to 2,097,152 weights
or 24 larger matrices. The weight sets span 108–506.25 MiB. For 256
tokens, time four launches on one matrix per sample. Alternate A/B then
B/A. Discard two samples and average the medians of 24 samples from
each of two runs. GB/s counts packed weights once per call.

| Input → output | Tokens | µs | GB/s | Time saved |
|---|---:|---:|---:|---:|
| 512 → 2,048 | 8 | 3.494 → 2.693 | 168.8 → 219.0 | 22.9% |
| 2,048 → 512 | 8 | 3.619 → 3.256 | 163.0 → 181.2 | 10.0% |
| 2,048 → 1,024 | 2 | 2.549 → 2.478 | 462.8 → 476.1 | 2.8% |
| 2,048 → 1,024 | 3 | 2.741 → 2.580 | 430.3 → 457.2 | 5.9% |
| 2,048 → 1,024 | 4 | 3.045 → 2.728 | 387.4 → 432.4 | 10.4% |
| 2,048 → 1,024 | 5 | 3.399 → 2.899 | 347.0 → 406.8 | 14.7% |
| 2,048 → 1,024 | 6 | 3.901 → 2.997 | 302.4 → 393.6 | 23.2% |
| 2,048 → 1,024 | 7 | 4.344 → 3.195 | 271.6 → 369.3 | 26.5% |
| 2,048 → 1,024 | 8 | 3.598 → 3.631 | 327.8 → 324.9 | -0.9% |
| 2,048 → 4,096 | 8 | 7.509 → 7.072 | 628.3 → 667.2 | 5.8% |
| 2,048 → 5,120 | 8 | 8.850 → 8.234 | 666.5 → 716.3 | 7.0% |
| 2,048 → 12,288 | 8 | 18.517 → 16.721 | 764.5 → 846.6 | 9.7% |
| 2,560 → 15,360 | 8 | 27.002 → 24.575 | 819.2 → 900.1 | 9.0% |
| 4,096 → 2,048 | 8 | 7.997 → 7.819 | 590.0 → 603.5 | 2.2% |
| 6,144 → 2,048 | 8 | 11.136 → 10.814 | 635.6 → 654.5 | 2.9% |
| 7,680 → 2,560 | 8 | 15.851 → 15.274 | 697.7 → 724.1 | 3.6% |
| 10,240 → 2,048 | 5 | 16.107 → 14.069 | 732.4 → 838.4 | 12.6% |
| 10,240 → 2,048 | 6 | 20.075 → 14.287 | 587.6 → 825.7 | 28.8% |
| 10,240 → 2,048 | 7 | 25.874 → 16.192 | 455.9 → 728.5 | 37.4% |
| 10,240 → 2,048 | 8 | 33.462 → 17.834 | 352.5 → 661.5 | 46.7% |
| 2,048 → 1,024 | 256 | 50.544 → 50.304 | 23.3 → 23.5 | 0.5% |
| 10,240 → 2,048 | 256 | 399.488 → 370.622 | 29.5 → 31.8 | 7.2% |

Nsight Compute application range replay, after one warm sweep, with cache and
clock controls disabled. Per-call averages for eight tokens
over the same matrix sets. The 2,048 and 2,560 inputs use FFN gate/up,
6,144 and 7,680 use FFN down, 512 uses DMTP down and 10,240 uses DMTP
feature projection. L2 reads count requested 32-byte sectors. Each sweep reuses an
output buffer. Stores retained in cache do not appear as DRAM writes.

| Input | DRAM reads (KiB) | DRAM writes (KiB) | L2 reads (KiB) | Warp instructions |
|---:|---:|---:|---:|---:|
| 2,048 | 13,825 → 13,828 | 31 → 25 | 18,072 → 18,078 | 14,659,584 → 13,123,584 |
| 6,144 | 6,913 → 6,913 | 22 → 23 | 20,908 → 20,565 | 6,465,536 → 6,012,928 |
| 2,560 | 21,601 → 21,601 | 23 → 21 | 29,032 → 29,176 | 19,845,120 → 16,922,880 |
| 7,680 | 10,802 → 10,804 | 22 → 22 | 28,434 → 28,355 | 8,650,240 → 7,672,320 |
| 512 | 577 → 577 | 3 → 3 | 1,160 → 1,160 | 1,226,752 → 763,904 |
| 10,240 | 11,521 → 11,525 | 22 → 22 | 106,257 → 32,039 | 14,465,024 → 8,081,408 |

The DMTP feature projection requests 70% fewer L2 read sectors and
executes 44% fewer warp instructions. DRAM reads change by less than
0.1% across all six shapes. The 2,048 → 1,024 KV projection saves
2.8–26.5% at two to seven tokens and costs 0.033 µs more at eight.

## Engine · RTX 4090 at 450 W, development A/B

Run `qwada-bench` on both UD-IQ4_XS packs with DFlash2 and on Qwen4
with DMTP. Use the Q4_K FFN and a maximum window of eight. Flash-Next
uses DFlash2 explicitly in this test. Its native MTP path does not use
these projections. Use exclusive CUDA, INT8 KV, RAM n-grams, full pinned
expert mirrors, 16 workers and a 32,768-token context. Turn off adaptive
swaps, PCIe balancing and suffix drafting. During decode Qwen4 holds 10,240
expert slots and Flash-Next 7,233. Prefill can borrow slots for workspace.
No expert blobs were read from disk during inference.

Use seed 47 and the standard fixture order without a warmup. Flash-Next
uses conversation and prose. Qwen4 also runs structured output.
Use a probability threshold of 0.99 for DMTP. Run A/B/B/A with two
repetitions per process. Report medians of four observations per build.

The commit and draft column is the median time from the end of verification
through preparation of the next window, in milliseconds. Take the median
over windows within each request first. The change column uses tokens/s.
All pairs show `1a69fe01` first, followed by the optimized build.

| Model | Fixture | Commit and draft | ms/window | Passes/s | Tokens/s | Change |
|---|---|---:|---:|---:|---:|---:|
| Qwen4 DFlash2 | conv | 0.685 → 0.683 | 5.706 → 5.706 | 175.26 → 175.26 | 456.04 → 456.52 | +0.10% |
| Qwen4 DFlash2 | struct | 0.731 → 0.726 | 7.587 → 7.581 | 131.80 → 131.91 | 988.24 → 987.74 | -0.05% |
| Qwen4 DFlash2 | prose | 0.692 → 0.686 | 5.259 → 5.246 | 190.17 → 190.62 | 358.25 → 358.94 | +0.19% |
| Flash-Next DFlash2 | conv | 1.132 → 1.119 | 20.388 → 20.188 | 49.05 → 49.53 | 95.78 → 96.19 | +0.43% |
| Flash-Next DFlash2 | prose | 1.138 → 1.126 | 20.976 → 21.004 | 47.67 → 47.61 | 91.49 → 91.26 | -0.25% |
| Qwen4 DMTP | conv | 0.283 → 0.212 | 5.246 → 5.183 | 190.66 → 192.96 | 428.16 → 432.83 | +1.09% |
| Qwen4 DMTP | struct | 1.119 → 1.091 | 7.904 → 7.902 | 126.52 → 126.55 | 965.54 → 966.23 | +0.07% |
| Qwen4 DMTP | prose | 0.203 → 0.252 | 4.898 → 4.928 | 204.15 → 202.95 | 350.97 → 348.90 | -0.59% |

DFlash2 commit and draft medians fell by 2–5.25 µs on Qwen4 and
12–12.5 µs on Flash-Next. All four Flash-Next samples for each fixture
spent less time on this stage than any baseline sample for that fixture.
On prose, median verification time rose from 17.18 to 17.45 ms.
Throughput ranges overlap for every DFlash2 fixture.

DMTP first proposes a token with native MTP. It runs the additional
block only on selected windows. Group the commit and draft times by
the number of proposal probabilities in the next window's draft log
entry. Exclude terminal windows. The share column counts windows with
more than one proposal. Times are medians in ms.

| Fixture | Block share (%) | Native MTP only | With DMTP block |
|---|---:|---:|---:|
| conv | 33.2 → 33.2 | 0.250 → 0.197 | 1.097 → 0.983 |
| struct | 98.0 → 98.2 | 0.253 → 0.251 | 1.121 → 1.093 |
| prose | 30.4 → 30.4 | 0.194 → 0.202 | 0.992 → 0.992 |

On structured output, keeping eight tokens and drafting another block
took 1,125.5 → 1,099.5 µs for commit and draft (3,307 → 3,305 windows).
This saves 26 µs in a window of about 7.9 ms. The conversation and prose
runs varied even on the native-only path. All three DMTP throughput
ranges overlap.

Prefill control with 16,384 new tokens and no prefix reuse.

| Model | Prompt ms | Tokens/s |
|---|---:|---:|
| Qwen4 DFlash2 | 943.35 → 943.35 | 17,367.9 → 17,367.9 |
| Flash-Next DFlash2 | 2,223.60 → 2,168.55 | 7,368.2 → 7,555.3 |
| Qwen4 DMTP | 992.15 → 989.70 | 16,513.6 → 16,554.5 |

Flash-Next prompt times span 2,085.9–2,973.2 ms before and
2,083.3–2,214.2 ms after. These DFlash2 runs use Q4_K only in
the FFN. Their prompt projections are unchanged. The spread limits
what can be inferred from the prefill medians.

For the greedy check, each of Qwen4 DFlash2, Flash-Next DFlash2 and Qwen4
DMTP generated 64 tokens for each of 12 prompts with a 49,152-token context
limit. All 2,304 token IDs matched. As KV grew, Flash-Next moved from 7,233
to 7,210 and then 7,139 GPU expert slots in both builds. Qwen4 retained
all 10,240 slots with either drafter.
