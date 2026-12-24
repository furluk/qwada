# Q6_K vocabulary heads

[简体中文](../zh/precision/q6k-head.md) · [Qwen4](qwen4-35b-a3b.md) · [Flash-Next](qwen38-flash-next.md)

## Execution

Qwen4 verification scores all 248,320 rows for each required pick. Up to four columns use
the generic Q6_K matrix-vector kernel. Five to eight columns share
Q8_1 activations in a block and assign one warp to each output row.
The warp combines the original four partial sums in order.
At seven and eight columns the warp reduces several columns together
with the [same XOR tree](shared-down.md) as the shared expert.
This also applies to the exact Flash-Next head when selected.

Flash-Next verification normally scores the 2-bit copy of the head
before rescoring candidates with Q6_K. Consecutive groups of 128 logits
go to successive blocks. Each warp reads consecutive groups of four logits
per thread. This spreads clusters of high scores across blocks.
The screening grid, thresholds, exact row set and approximate tail are
unchanged. Folded prompt columns can skip exact rescoring.

In a single request, the verifier stages the first needed column with
the token IDs. When a prompt window commits every input token and
discards all picks, the shared-activation Q6_K kernel exits before
reading weights. A partially used window still runs the full exact
kernel. The generic kernel for one to four Qwen4 columns is unchanged.

For sampled Flash-Next requests with a list longer than 64 entries
(including unbounded top-k), the sampler needs exact logits for every
row. The two-stage head skips screening and rescoring in this case.
It still preloads one proxy tile per block. The full Q6_K pass runs
before the sampler reads the logits. Batched and split heads keep their
existing behavior.

The mapped DFlash2 head uses one warp per selected row for seven columns
at both widths. DMTP also uses this path at six columns on Qwen4.
Unused IDs produce negative infinity. Weight formats, accumulation order,
the selection algorithm and persistent memory use are unchanged.

## Validation · RTX 4090 at 450 W

Use the full model geometries and fixed random inputs.

```
q6k_head_parity --exclusive-cuda 248320 36
q6k_vhead_parity --exclusive-cuda 248320 36
dflash2_parity --exclusive-cuda
mmvq_multi_parity --exclusive-cuda
```

The full head checks each column against the independent single-column
call and the generic kernel at widths one through eight. It compares every
logit at eight columns with dequantization and a double-precision CPU dot.
For each supported shape the same captured graph runs with all columns
discarded, only the last column needed, then all columns needed.
The first replay preserves a sentinel and both live replays match every
bit of the unguarded result.
The mapped test also checks holes and the ordering of the output rows.
Maximum absolute and relative errors against the GPU references were zero. The hashes cover the
first 257 rows of each full-head column or all 10,003 mapped rows.
The full-head CPU comparison divides by at least 1e-30 for relative error
and bounds absolute error by 2e-6 times the sum of absolute products
to handle cancellation. The mapped test uses a relative floor of 1e-4.

| Head | Inputs | Frozen hash | CPU max absolute | CPU max relative |
|---|---:|---|---:|---:|
| Full | 2,048 | `1a568313bf36e084` | 7.067323e-4 | 7.749776e-2 |
| Full | 2,560 | `1a1469ce3574c4e6` | 7.028580e-4 | 1.515861e-1 |
| Mapped | 2,048 | `a2aeb4686e3d7dad` | 2.588138e-6 | 3.536519e-3 |
| Mapped | 2,560 | `ce0523ce0b1705ce` | 2.746216e-6 | 3.306678e-3 |

The two-stage head passed both spread and flat inputs for one to eight
columns, including discarded columns, exact near-top scores, the CPU
screening reference and argmax. In a separate comparison against the
baseline build, hashes of the entire score buffer matched in all 16 cases
(17,879,040 logits including the approximate tail).
The unmasked top-1 comparison uses `draft_top1` as the reference.
The logits, winning ID and probability matched.

With `nvcc --time`, `q6k_head.cu` took 22.4 s and
`native_mmvq.cu` took 53.8 s to compile for sm_89. The sm_86 compile checks took
22.4 and 55.2 s respectively. Only sm_89 ran on hardware.

## Kernel timings · RTX 4090 at 450 W, development A/B

Baseline is `2f80d6e9`. Compare the full head at 248,320 rows and
the mapped head with ascending IDs in each of two shuffled vocabulary
partitions. Rotate the kernel order, drop four warmups and take the
median of three runs of 36 full-head calls or at least 60 mapped calls
per variant. Bandwidth counts the nominal Q6_K row bytes divided by time.
Base rows can fit in cache. The Flash-Next full-head rows below exercise
the exact fallback.

| Head | Inputs | Rows | Columns | µs before → after | GB/s after | Time saved |
|---|---:|---:|---:|---:|---:|---:|
| Full | 2,048 | 248,320 | 5 | 482.3 → 430.1 | 970 | 10.8% |
| Full | 2,048 | 248,320 | 7 | 444.4 → 430.1 | 970 | 3.2% |
| Full | 2,048 | 248,320 | 8 | 460.1 → 434.2 | 961 | 5.6% |
| Full | 2,560 | 248,320 | 7 | 536.6 → 536.6 | 972 | 0.0% |
| Full | 2,560 | 248,320 | 8 | 562.2 → 541.7 | 963 | 3.6% |
| Mapped | 2,048 | 40,282 | 7 | 68.6 → 62.3 | 1,086 | 9.2% |
| Mapped | 2,560 | 40,525 | 7 | 143.4 → 89.1 | 955 | 37.9% |
| Mapped | 2,048 | 106,056 | 7 | 200.1 → 199.3 | 894 | 0.4% |
| Mapped | 2,560 | 106,299 | 7 | 384.9 → 245.7 | 909 | 36.2% |

Nsight Compute application range replay, one launch after a warm call,
with cache and clock controls disabled. DRAM and L2 quantities are MiB.
L2 reads count requested 32-byte sectors. Warp instructions are in millions.
Profiled mapped rows use the seven-column DFlash2 head.

| Inputs | Rows | Columns | DRAM read | DRAM write | L2 read | Warp instructions |
|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 248,320 | 5 | 397.9 → 397.9 | 4.5 → 4.2 | 445.1 → 400.6 | 368.51 → 217.79 |
| 2,048 | 248,320 | 8 | 397.9 → 397.9 | 6.9 → 6.6 | 402.3 → 402.6 | 299.26 → 277.16 |
| 2,560 | 40,525 | 7 | 69.5 → 67.9 | 0.7 → 0.8 | 106.5 → 85.8 | 100.18 → 52.10 |
| 2,560 | 106,299 | 7 | 215.1 → 215.1 | 2.5 → 2.3 | 277.2 → 221.6 | 262.78 → 135.70 |

At five columns, Qwen4 reduces L2 read traffic by 10% and reads
the same amount from DRAM. At eight columns its L2 reads rise by less
than 0.1%. For Flash-Next both mapped sizes request about 20% fewer
bytes from L2. The base case has a small increase in DRAM writes.

A separate Nsight Systems comparison used Flash-Next MTP on prompts of
8,192, 19 and 32,767 tokens. The 384 generated tokens matched across
210 verification windows. Mean screening time was 187.86 µs in both
builds. Mean rescoring fell from 47.99 to 15.28 µs, saving 13.9% of
the two kernels' combined time. The table gives median times by width.
Both runs include two eight-column calls that skipped all columns.

| Columns | Calls | Rescoring µs before → after |
|---:|---:|---:|
| 1 | 74 | 26.59 → 8.18 |
| 2 | 89 | 42.85 → 14.24 |
| 3 | 31 | 57.53 → 21.70 |
| 4 | 9 | 76.42 → 25.66 |
| 5 | 3 | 82.85 → 30.14 |
| 6 | 2 | 97.92 → 39.14 |
| 8 | 2 | 1.70 → 1.68 |

Load distribution matters. With 1,024 uniformly scattered candidates
per column in an isolated two-column scan, the median stayed at 13.3 µs.
With half concentrated in the first 8,192 rows it fell from 24.6 to
15.2 µs. The synthetic case that rescores every row rose from 1,159 to
1,191 µs. That case has no clusters to distribute.

## Engine · RTX 4090 at 450 W, development A/B

Use `qwada-bench` with exclusive CUDA, UD-IQ4_XS models, INT8 KV,
RAM n-grams, full pinned mirrors, 16 workers, a 32,768-token context and
seed 47. Disable dynamic swaps, suffix drafting and PCIe balancing.
Qwen4 has 10,240 GPU expert slots and Flash-Next has 7,233 during decode.
Run twice per process without warmup, A/B/B/A on Qwen4 and A/B for each
Flash-Next drafter. Entries are medians per build. Verification is
`mix_verify_ms`, the median at each width weighted by its window share.
The last column gives the change in tokens/s.

| Model | Fixture | Verify ms | Window ms | Tokens/window | Passes/s | Tokens/s | Change |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen4 DFlash2 | conv | 5.006 → 4.994 | 5.707 → 5.691 | 2.610 → 2.610 | 175.21 → 175.71 | 456.40 → 457.69 | +0.283% |
| Qwen4 DFlash2 | struct | 6.831 → 6.823 | 7.571 → 7.556 | 7.510 → 7.494 | 132.08 → 132.35 | 991.67 → 991.62 | -0.005% |
| Qwen4 DFlash2 | prose | 4.552 → 4.553 | 5.240 → 5.231 | 1.895 → 1.895 | 190.85 → 191.17 | 359.59 → 360.13 | +0.150% |
| Flash-Next DFlash2 | conv | 18.486 → 18.578 | 20.271 → 20.413 | 1.942 → 1.962 | 49.35 → 48.99 | 95.18 → 95.46 | +0.289% |
| Flash-Next DFlash2 | prose | 19.385 → 19.119 | 21.060 → 20.712 | 1.920 → 1.907 | 47.49 → 48.28 | 90.93 → 91.87 | +1.029% |
| Flash-Next MTP | conv | 18.614 → 18.531 | 20.049 → 19.747 | 1.962 → 1.962 | 49.88 → 50.64 | 96.86 → 98.34 | +1.527% |
| Flash-Next MTP | prose | 19.043 → 18.977 | 20.292 → 19.944 | 1.894 → 1.894 | 49.28 → 50.14 | 92.88 → 94.50 | +1.745% |

Qwen4 by selected window widths. The four-column kernel is unchanged.
Window lengths can vary as DFlash2 adapts to measured costs.

| Fixture | Width | Window share (%) | Verify ms | Time change |
|---|---:|---:|---:|---:|
| conv | 4 | 18.4 → 18.0 | 5.085 → 5.073 | -0.25% |
| conv | 5 | 8.2 → 8.3 | 5.665 → 5.594 | -1.26% |
| conv | 7 | 3.5 → 3.5 | 6.370 → 6.351 | -0.29% |
| conv | 8 | 9.1 → 9.1 | 6.743 → 6.749 | +0.10% |
| struct | 8 | 88.3 → 88.1 | 6.922 → 6.921 | -0.01% |
| prose | 4 | 13.7 → 13.4 | 4.924 → 4.928 | +0.08% |
| prose | 5 | 6.9 → 7.3 | 5.369 → 5.302 | -1.25% |

Five-column Qwen4 verification is about 1.25% faster on conversation and
prose. Few windows use that width. At eight columns on structured output,
verification is essentially unchanged. On Flash-Next DFlash2 the median
combined commit and drafting interval fell from 1.119 to 1.077 ms on
conversation and from 1.123 to 1.083 ms on prose. MTP acceptance and
tokens per window matched. The isolated head savings account for only
part of the Flash-Next throughput differences. The paired runs alone
cannot establish a repeatable gain of that size.

Prefill control with 16,384 new tokens and no prefix reuse.

| Model | Prompt ms | Tokens/s |
|---|---:|---:|
| Qwen4 DFlash2 | 942.00 → 943.50 | 17,392.8 → 17,365.1 |
| Flash-Next DFlash2 | 2,146.25 → 2,153.70 | 7,633.8 → 7,607.4 |
| Flash-Next MTP | 2,123.95 → 2,132.40 | 7,713.9 → 7,683.4 |

The greedy comparison uses a 49,152-token context limit on Qwen4 DFlash2,
Qwen4 DMTP, Flash-Next MTP and Flash-Next DFlash2. Each combination
matched the baseline on 12 prompts of up to 32,767 tokens with 64 new
tokens each (3,072 IDs). The tests include Flash-Next KV growth with
GPU expert eviction. No new BF16 quality run was needed for these
bitwise-equivalent paths.

## Discarded scores · RTX 4090 at 450 W, development A/B

Baseline `0bf1c0d4`. Use the same pinned placement and engine options
as above. Nsight Systems medians sum only the vocabulary projection
kernels per window. The wide Flash-Next total includes the exact pass.

| Path | Windows | µs before → after |
|---|---:|---:|
| Qwen4 DFlash2, eight prompt tokens | 42 | 422.7 → 1.0 |
| Flash-Next MTP, wide sampling | 120 | 699.8 → 510.5 |
| Flash-Next MTP, narrow sampling | 162 | 197.7 → 197.3 |

With all eight columns live, the guarded Qwen4 projection took 429.1 µs
(972 GB/s) over 248,320 rows in the 36-call parity benchmark. The
standalone `nvcc --time` build of `q6k_head.cu` took 16.4 s for sm_89
and 18.9 s for sm_86. Only sm_89 ran on hardware.

Use fresh requests with zero prefix reuse. Run the two builds in
A/B/B/A order for Qwen4 and B/A/A/B for Flash-Next. Drop the first
round of each process. Short requests generate eight greedy tokens at
most. After warmup, each length has 30 Qwen4 requests per build.
Prefill times are medians. Rates divide total input tokens by total
prefill time.

| Qwen4 prompt tokens | Prefill ms | Tokens/s |
|---:|---:|---:|
| 9 | 8.10 → 7.70 | 1,112.94 → 1,171.37 |
| 17 | 14.80 → 14.00 | 1,145.81 → 1,215.44 |
| 33 | 28.10 → 26.30 | 1,176.19 → 1,254.12 |
| 49 | 41.20 → 38.55 | 1,186.34 → 1,266.48 |
| 65 | 54.50 → 51.00 | 1,191.20 → 1,276.09 |

Flash-Next sampled decode uses 529 input tokens, temperature 0.6
and up to 96 generated tokens. Each group contains 24 timed requests
per build. Rates divide generated tokens by total decode time.

| Flash-Next top-k | Tokens/s | Change |
|---|---:|---:|
| 20, 64, 32 | 60.82 → 60.35 | −0.78% |
| 65, 0, 128 | 58.87 → 58.65 | −0.37% |

Wide sampling saved 189 µs of GPU work per verification window.
The two pairs moved in opposite directions for overall throughput,
so these runs establish no repeatable Flash-Next decode gain.

Across 114 Qwen4 and 50 Flash-Next requests, including warmups, all
4,692 generated IDs matched. The Qwen4 checks cover every prompt length
from one through sixteen. The checks include greedy and fixed-seed
sampling. No scoring arithmetic changed.

For ordinary decode, run `qwada-bench` in A/B/B/A order on both
models, twice per process with its normal fixture order. Values are
medians. Long prefill uses 16,384 new tokens.

| Model | Fixture | Window ms | Passes/s | Tokens/s |
|---|---|---:|---:|---:|
| Qwen4 DFlash2 | conv | 5.702 → 5.717 | 175.37 → 174.92 | 456.80 → 455.63 |
| Qwen4 DFlash2 | struct | 7.567 → 7.578 | 132.16 → 131.96 | 990.65 → 990.30 |
| Qwen4 DFlash2 | prose | 5.224 → 5.229 | 191.44 → 191.23 | 360.63 → 360.25 |
| Flash-Next MTP | conv | 19.608 → 19.684 | 51.00 → 50.80 | 99.03 → 98.65 |
| Flash-Next MTP | prose | 20.030 → 19.954 | 49.93 → 50.12 | 94.09 → 94.45 |

| Model | Prefill ms | Tokens/s |
|---|---:|---:|
| Qwen4 DFlash2 | 943.15 → 944.00 | 17,371.6 → 17,355.9 |
| Flash-Next MTP | 2,127.95 → 2,133.35 | 7,699.4 → 7,679.9 |
