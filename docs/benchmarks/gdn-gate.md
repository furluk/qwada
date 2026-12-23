# GDN gate projection and output normalization

[简体中文](../zh/benchmarks/gdn-gate.md)

The [CUTLASS scan](full-mirror.md#cutlass-gdn-prefill) projects the gate after
each batch of the recurrence. A block computes 64 rows of one 128-channel head.
The FP32 gate stays in shared memory. A warp reads the recurrence output, applies
RMS normalization, the learned scale and the sigmoid gate, then writes FP16.
The buffer normally used for the FP32 gate holds its unpacked FP16 weights.
The activation, state, convolution history and scratch sizes are unchanged.

The gate requires a [fused QKV scan](gdn-reductions.md), 4,095–32,768 rows.
It uses the same one-sum and alternating two-sum FP32 accumulation as QKV.
The output widths differ, so the full chunk height
selects each reduction independently. Every batch, including the tail,
inherits that choice. When neither matches, only the gate stays on cuBLAS.
Use `--exp qwen4_cutlass=0` or `--exp flash_cutlass=0` to disable both fusions.

## Gate reduction sweep · RTX 4090 at 450 W

Windows development test with CUDA 13.3 and CUTLASS 4.9.0 under exclusive
CUDA. Compare every FP32 projection element at every height in the interval
with the corresponding rows of both candidate products. Use the parity
fixture's FP16 distribution and seed 4119. In the two-sum case, alternate
32-channel panels between two register fragments, then add them in FP32.

| Model | One sum | Two sums | cuBLAS only | cuBLAS-only rows, inclusive |
|---|---:|---:|---:|---|
| Qwen4 | 21,600 | 6,882 | 192 | 4,097–4,224 and 4,353–4,416 |
| Flash-Next | 24,464 | 4,051 | 159 | 4,225–4,288 and 4,865–4,959 |

These are counts of heights, independent of request frequency. Flash-Next
used two sums at 17,039–17,040, one at 17,041–17,042 and two at 17,043.
Both tests check the entire selection against the sweep hash.
Recheck after GPU or library changes. A second sweep verified the normalized
FP16 output of the production batches for all 10,933 two-sum heights against
cuBLAS and the original normalization. All elements matched.

At 8,193 rows the gate timings include normalization. The throughput
counts the projection only. The last column compares the fused FP16
output with the sampled CPU double reference.

| Model | cuBLAS → fused, µs | TFLOP/s | CPU max abs / rel |
|---|---:|---:|---:|
| Qwen4 | 1,222.66 → 1,036.16 | 112.42 → 132.66 | 0.0004875 / 0.0004685 |
| Flash-Next | 2,184.19 → 1,892.35 | 118.00 → 136.20 | 0.0009171 / 0.0004730 |

The sm_89 gate at `d1a93f39` used 96 registers per thread for one sum and 158 for two,
without spills. Isolated `nvcc --time` took 20.38 s for `gdn_cutlass.cu`
and 7.95 s for `gdn_chunk_parity.cu`. The sm_86 kernel compiled in 20.95 s.
Runtime tests used sm_89 only.

## Wider gate fusion · RTX 4090 at 450 W

Development ABBA against `187df6ca`. QKV fusion stays enabled on both builds.
Use the [QKV comparison setup](gdn-reductions.md) with `-p 8080,8192,16643`
for Qwen4 DFlash2 and `-p 8091,8203,16654` for Flash-Next MTP. Each build
ran two processes per model with two repetitions each. Divide prompt tokens
by median engine time. The first 8,250-token request includes initialization.
The last two columns use only the second repetition in each process.

| Model | Tokens | Gate sums | All, tokens/s | Repeats, tokens/s | Repeat change |
|---|---:|---:|---:|---:|---:|
| Qwen4 | 8,250 | 2 | 14,298 → 14,545 | 16,213 → 16,227 | +0.09% |
| Qwen4 | 8,364 | 2 | 17,171 → 17,235 | 17,178 → 17,217 | +0.23% |
| Qwen4 | 16,950 | 1 | 16,174 → 16,333 | 16,175 → 16,291 | +0.72% |
| Flash-Next | 8,250 | 2 | 4,448 → 4,489 | 4,666 → 4,691 | +0.54% |
| Flash-Next | 8,364 | 1 | 4,750 → 4,742 | 4,751 → 4,746 | −0.12% |
| Flash-Next | 16,950 | 1 | 7,916 → 7,956 | 7,923 → 7,962 | +0.50% |

The longest prompt improved in both process orders for each model. Shorter
prompts had smaller or mixed repeat gains. The decode control was stable.

| Model | ms/window | Passes/s | Tokens/s |
|---|---:|---:|---:|
| Qwen4 | 5.785 → 5.776 | 172.87 → 173.14 | 450.28 → 450.40 |
| Flash-Next | 19.585 → 19.581 | 51.06 → 51.07 | 99.16 → 99.17 |

At 49,152 context, separate greedy comparisons against `187df6ca` matched
all 768 generated tokens per model across 12 prompts of 4,095–32,767 tokens.
These included fallback heights and the Flash-Next reduction change near
17,040 rows. The standard 256-row quality prefill bypasses this fusion.

## Paired panels · RTX 4090 at 450 W

The gate and QKV use two FP32 sums at selected heights. With CUTLASS
`PublicPipeState`, each iteration updates the even panel and then the odd
panel in separate registers. The final addition and ordering within each
sum stay unchanged. Builds without that interface rotate the fragments.
Pairing single-sum iterations did not consistently improve timing, so they
keep the standard CUTLASS loop.

Windows development comparison against `d1a93f39`, CUDA 13.3, CUTLASS 4.9.0,
exclusive CUDA. Alternate the committed, paired and forced fallback paths.
Use 24 timed rounds of 28 launches after two warm-up rounds. Rates count
matrix work only. Gate times include normalization. QKV times include
convolution, SiLU and history. The table shows the regular batch and largest
tail. Intermediate batches of 1,279 and 1,536 rows also improved.

| Model | Projection | Rows | Median µs | TFLOP/s | Time saved |
|---|---|---:|---:|---:|---:|
| Qwen4 | Gate | 1,024 | 125.65 → 110.68 | 136.73 → 155.22 | 11.91% |
| Qwen4 | Gate | 2,047 | 261.34 → 224.84 | 131.41 → 152.74 | 13.97% |
| Flash-Next | Gate | 1,024 | 232.70 → 205.09 | 138.43 → 157.06 | 11.87% |
| Flash-Next | Gate | 2,047 | 493.93 → 418.65 | 130.37 → 153.81 | 15.24% |
| Qwen4 | QKV | 1,024 | 229.96 → 224.24 | 149.42 → 153.23 | 2.49% |
| Qwen4 | QKV | 2,047 | 464.22 → 457.01 | 147.96 → 150.29 | 1.55% |
| Flash-Next | QKV | 1,024 | 361.98 → 354.04 | 148.31 → 151.64 | 2.19% |
| Flash-Next | QKV | 2,047 | 717.11 → 712.21 | 149.66 → 150.69 | 0.68% |

Registers per thread fell from 158 to 128 for the gate and 242 to 218
for QKV with no spills. Isolated `nvcc --time` for `gdn_cutlass.cu`
was 22.73 s for sm_89 and 22.64 s for sm_86. Only sm_89 was run.
All three paths matched bitwise at all four batch sizes. The production
parity suites matched output, state and history in 37 Qwen4 and 43 Flash-Next
cases. Sampled CPU errors remained as reported above for the gate and on
the [Qwen4](../precision/qwen4-35b-a3b.md) and [Flash-Next](../precision/qwen38-flash-next.md)
precision pages for QKV.

The engine comparison uses the same ABBA setup as the wider gate test,
against `d1a93f39`. Select `-p 8080,11110,16200` for Qwen4 and
`-p 8091,4475,8475,16211` for Flash-Next to exercise two-sum heights.
The table gives tokens/s from median prompt time and the repeat-only change.

| Model | Tokens | Two sums | All | Repeats | Repeat change |
|---|---:|---|---:|---:|---:|
| Qwen4 | 8,250 | Both | 14,613 → 14,809 | 16,250 → 16,474 | +1.38% |
| Qwen4 | 11,328 | Both | 16,459 → 16,694 | 16,446 → 16,611 | +1.00% |
| Qwen4 | 16,500 | Gate | 16,148 → 16,252 | 16,154 → 16,257 | +0.64% |
| Flash-Next | 8,250 | Gate | 4,481 → 4,499 | 4,671 → 4,687 | +0.34% |
| Flash-Next | 4,576 | Both | 3,393 → 3,404 | 3,439 → 3,438 | −0.03% |
| Flash-Next | 8,640 | QKV | 4,861 → 4,888 | 4,874 → 4,891 | +0.33% |
| Flash-Next | 16,500 | Gate | 7,854 → 7,879 | 7,783 → 7,801 | +0.22% |

Qwen4 improved in both orders on repeats. Flash-Next changes were small
relative to timing variation. These selected lengths cannot predict
average gains across prompts. Qwen4 decode measured 5.780 → 5.773 ms/window,
173.03 → 173.21 passes/s and 450.70 → 450.69 tokens/s. Flash-Next measured
19.626 → 19.586 ms/window, 50.95 → 51.06 passes/s and 98.94 → 99.15 tokens/s.
Repeating the 12 greedy prompts at 49,152 context reproduced all 768
saved token IDs per model from `d1a93f39`.

## Arithmetic and development checks · RTX 4090 at 450 W

Each lane reads four adjacent values. XOR distances 4, 2 and 1 reproduce
the original distances 16, 8 and 4. The two remaining sums run within
each lane before adding the four 32-channel results in order.

Run `gdn_chunk_parity_a3b --exclusive-cuda --bench` and
`gdn_chunk_parity --exclusive-cuda --bench`. Gate outputs, full scan outputs,
state and convolution history matched the GPU references bitwise.
CPU errors use double products and normalization on sampled heads with a
relative denominator floor of 1e−8. Gate timings include normalization,
using medians of ten alternating samples after three warm-ups at 8,191 rows.
Throughput counts the matrix product only. The following two comparisons
use the four-warp gate from `9f0a35fd`.

| Model | cuBLAS + norm, µs | Fused, µs | TFLOP/s | CPU max abs / rel |
|---|---:|---:|---:|---:|
| Qwen4 | 1,203.20 | 847.68 | 114.21 → 162.12 | 0.0004849 / 0.0004751 |
| Flash-Next | 2,088.96 | 1,570.82 | 123.35 → 164.03 | 0.0004861 / 0.0004716 |

The 8,191-row FP16 reference hashes were `62897c4177855ea3` for Qwen4 and
`0d9496cdbd1f7fac` for Flash-Next. The fused results matched every element,
including shifted input rows and short tails. Isolated `nvcc --time` totals
for sm_89 were 15.94 s for `gdn_cutlass.cu` and 5.82 s for `gdn_chunked.cu`.

## Engine comparison · RTX 4090 at 450 W

Development ABBA against `36cbae6a`, with the existing QKV fusion on in both builds.
Use one fresh process per run with `qwada-bench -t conv --seed 47 -r 2`.
Use `-p 24148,32211` for Qwen4 DFlash2 and `-p 16097,32222` for Flash-Next MTP.
Ryzen 9 3950X, 16 workers, 45% prefill CPU share, automatic chunks, exclusive CUDA,
RAM n-grams, full pinned expert mirror, −550 MiB reserve, INT8 KV, 49,152 context
and draft width 8. Use the same profiles and `--expert-cache` budgets of 10,240
and 6,200 respectively. Flash-Next packs 7,233 variable-size slots into that
budget and retains 7,131 when KV grows. Disable swaps, PCIe balancing, suffix
drafting and prompt reuse. Include both repetitions.

Rates divide actual prompt tokens by the median of the four engine times.

| Model | Prompt tokens | Separate, tok/s | Fused, tok/s | Change |
|---|---:|---:|---:|---:|
| Qwen4 | 24,576 | 15,526 | 15,637 | +0.71% |
| Qwen4 | 32,768 | 15,797 | 15,920 | +0.78% |
| Flash-Next | 16,384 | 7,545 | 7,589 | +0.58% |
| Flash-Next | 32,768 | 8,179 | 8,130 | −0.60% |

On Flash-Next at 32,768 tokens, growing KV displaced the same 102 experts.
Resizing took 95.5 and 123.8 ms in one fused process and 14.9–19.5 ms in
the other three processes. The table includes these delays. Subtracting each
logged resize before taking the median gives 3,990.5 → 3,973.2 ms. The cause
of the timing difference is unresolved.

| Decode | ms/window | Passes/s | tok/s |
|---|---:|---:|---:|
| Qwen4 | 5.763 → 5.758 | 173.53 → 173.66 | 452.0 → 452.4 |
| Flash-Next | 19.790 → 19.611 | 50.53 → 50.99 | 98.1 → 99.0 |

Decode does not use the gate fusion. Its timings overlap.

A separate greedy pair per model used the [WikiText prefix](context-residency.md)
and conversation fixture with 8,192, 12,288, 16,384, 24,576, 32,000, 32,768
and 8,364 prompt tokens, in that order. All 448 output IDs per model matched.
The Flash-Next 32,768-token prompt took 4,000 → 3,978 ms in this pair.

## Eight warps per gate tile · RTX 4090 at 450 W

The 64 × 128 block uses eight 32 × 32 warp tiles in place of four 64 × 32
tiles. Each thread holds half as many accumulators. The normalization loop
unrolls four rows at a time. The shared buffer, VRAM use, accumulation
order and eligible heights stay the same.

Development comparison against `9f0a35fd` with both kernels in one process,
exclusive CUDA and identical random inputs. At each height, alternate the
order of the two kernels. After two warm-up rounds, take the median of
20 samples of 24 launches each. All FP16 outputs matched bitwise.
The parity tests also time the regular 1,024-row batch and the largest
2,047-row tail with `--bench`.

| Model | Rows | Four warps, µs | Eight warps, µs | Time saved |
|---|---:|---:|---:|---:|
| Qwen4 | 1,024 | 113.195 | 110.079 | 2.75% |
| Qwen4 | 1,279 | 140.651 | 137.438 | 2.28% |
| Qwen4 | 1,536 | 168.106 | 164.622 | 2.07% |
| Qwen4 | 2,047 | 223.637 | 220.498 | 1.40% |
| Flash-Next | 1,024 | 208.548 | 204.671 | 1.86% |
| Flash-Next | 1,279 | 275.749 | 271.403 | 1.58% |
| Flash-Next | 1,536 | 316.731 | 311.035 | 1.80% |
| Flash-Next | 2,047 | 435.835 | 429.696 | 1.41% |

Nsight Compute sampled the second 1,024-row launch of each kernel without
flushing caches or controlling clocks. Registers per thread fell from 140
to 96 with no spills. The extra warps increased occupancy and barrier stalls.
Math pipeline throttling still accounted for 66–69% of active warp cycles.

| Model | Active warps, % of peak | Barrier stalls, % | L2 hits, % | Tensor pipe active, % |
|---|---:|---:|---:|---:|
| Qwen4 | 14.87 → 29.56 | 1.51 → 10.76 | 96.13 → 96.14 | 43.70 → 45.22 |
| Flash-Next | 15.37 → 30.68 | 1.34 → 10.37 | 96.22 → 96.21 | 45.79 → 46.80 |

The engine ABBA used the same setup as above with `-p 24148,31455` for
Qwen4 and `-p 16097,31466` for Flash-Next. The rates include KV resizing.

| Model | Prompt tokens | Four warps, tok/s | Eight warps, tok/s | Change |
|---|---:|---:|---:|---:|
| Qwen4 | 24,576 | 15,588.5 | 15,617.2 | +0.18% |
| Qwen4 | 32,000 | 15,805.2 | 15,834.9 | +0.19% |
| Flash-Next | 16,384 | 7,572.0 | 7,554.9 | −0.23% |
| Flash-Next | 32,000 | 8,194.5 | 8,189.2 | −0.07% |

At 32,000 tokens KV grew to 49,144 cells. Qwen4 kept all experts, with
one 68.4 ms resize in the eight-warp runs. Flash-Next dropped from 7,233
to 7,142 slots each time. Subtracting each resize before taking the median
gives 2,017.10 → 2,017.25 ms and 3,890.60 → 3,892.10 ms respectively.
The kernel improvement is too small to separate from engine timing variation.

| Decode | ms/window | Passes/s | tok/s |
|---|---:|---:|---:|
| Qwen4 | 5.761 → 5.750 | 173.58 → 173.93 | 452.1 → 453.0 |
| Flash-Next | 19.584 → 19.882 | 51.06 → 50.30 | 99.2 → 97.7 |

The 38-token Flash-Next decode fixture skips the gate fusion. The eight-warp
build ranged from 92.8 to 99.2 tok/s on that fixture.
The same seven greedy prompts matched all 448 IDs per model against
`9f0a35fd`. Isolated sm_89 `nvcc --time` totals were 16.28 s for
`gdn_cutlass.cu` and 7.50 s for `gdn_chunk_parity.cu`.
