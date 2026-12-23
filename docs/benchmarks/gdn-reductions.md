# QKV reduction order and quality

[简体中文](../zh/benchmarks/gdn-reductions.md) · [Quality gate](../precision/quality.md)

## Projection sweep · RTX 4090 at 450 W

Windows development test at `317f06af`, CUDA 13.3, CUTLASS 4.9.0,
exclusive CUDA. The enabled counts below refer to that build.
For every integer height from 4,095 through 32,768, compare all FP32
QKV elements from the engine's full-height cuBLAS call to the same rows
of a 32,768-row CUTLASS product before convolution. Use the four-stage
projection with the parity fixture's random FP16 distribution and seed 4119.
The input width and output width are 2,048 × 8,192 for Qwen4 and
2,560 × 10,240 for Flash-Next.

| Model | Heights | Enabled for fusion | Exact matches | Different, even / odd |
|---|---:|---:|---:|---:|
| Qwen4 | 28,674 | 3,202 | 26,253 | 1,211 / 1,210 |
| Flash-Next | 28,674 | 4,482 | 27,284 | 695 / 695 |

All enabled heights matched. Every tested height from 14,977 on Qwen4
and 11,905 on Flash-Next through 32,768 matched. These counts weight each
height equally. They do not estimate the share of requests that would benefit.
The [scalar gate](shared-cutlass.md) and [GDN gate](gdn-gate.md) have
separate reduction patterns.

An additional full-scan check sampled the first, middle and last previously
excluded heights in each matching interval, plus selected long tails.
All 78 Qwen4 and 63 Flash-Next cases matched cuBLAS followed by the original
scan bitwise on FP16 output, recurrent state and convolution history.
The exhaustive projection comparison covers one set of random operands.
The scan check covers a sample of heights.

The mismatching ranges below are inclusive. For repeated ranges add the
stride to both endpoints for each successive range.

| Model | First range | Stride | Range count |
|---|---:|---:|---:|
| Qwen4 | 4,097–4,224 | 512 | 15 |
| Qwen4 | 11,788–11,904 | — | 1 |
| Qwen4 | 12,353–12,416 | 512 | 6 |
| Flash-Next | 4,481–4,608 | 2,048 | 3 |
| Flash-Next | 4,865–4,992 | 2,048 | 3 |
| Flash-Next | 5,313–5,376 | 2,048 | 4 |
| Flash-Next | 5,697–5,760 | 2,048 | 3 |
| Flash-Next | 10,689–10,752 | 384 | 2 |
| Flash-Next | 11,859–11,904 | — | 1 |

For all 3,811 mismatching cases, split the input channels into consecutive
32-element panels. Accumulate even and odd panels separately in FP32,
then add the two sums in FP32. This reproduced every cuBLAS element on
the same inputs. The probe repacked operands and ran two half-width
products solely to identify the reduction. It gives no speed estimate
for a fused implementation. Recheck the map after GPU or library changes.

The pattern has limits. At 256 rows the two-sum version matched on Qwen4,
but neither order matched on Flash-Next. At 2,048 rows the single sum
matched on Qwen4 and the two sums matched on Flash-Next.

## Fused QKV scan · RTX 4090 at 450 W

The CUTLASS path covers all 4,095–32,768 rows on both models. It chooses
the reduction once from the full chunk height, including for the final
partial batch. In the ranges above, two FP32 register fragments accumulate
alternating 32-channel panels. Their sum feeds the existing convolution.
Other heights in the interval use one fragment. No repacking or extra global
scratch is needed. The [gate](gdn-gate.md) retains its own limits.

Development checks with the same GPU and libraries. Both parity binaries
check the selection against a hash of all 28,674 measured choices per model.
With `--exclusive-cuda --bench`, all 32 full-scan cases per model matched
the reference bitwise on output, recurrent state and convolution history.
The [Qwen4](../precision/qwen4-35b-a3b.md) and [Flash-Next](../precision/qwen38-flash-next.md)
precision pages give the sampled CPU errors. Timings below compare full
cuBLAS plus convolution with fusion. Scan times include the recurrence
and use the same precomputed gate. Projection rates count matrix work only.

| Model | Rows | Sums | Projection + convolution µs (TFLOP/s) | Scan ms |
|---|---:|---:|---:|---:|
| Qwen4 | 8,193 | 2 | 2,313.12 (118.85) → 1,759.97 (156.20) | 3.127 → 2.724 |
| Qwen4 | 8,363 | 1 | — | 3.132 → 2.694 |
| Qwen4 | 16,949 | 1 | — | 6.336 → 5.457 |
| Flash-Next | 8,577 | 2 | 3,515.10 (127.93) → 2,854.91 (157.51) | 4.891 → 4.364 |
| Flash-Next | 8,363 | 1 | — | 4.660 → 4.133 |
| Flash-Next | 16,949 | 1 | — | 9.381 → 8.369 |

Before [panel pairing](gdn-gate.md#paired-panels--rtx-4090-at-450-w), the sm_89 projection used 144
registers per thread with one sum and 242 with two, with zero spills. Isolated `nvcc --time` was 20.05 s for
`gdn_cutlass.cu` and 8.28 s for `gdn_chunk_parity.cu`. The sm_86 kernel
compile took 20.06 s. Only sm_89 was run.

An additional sweep ran the fused convolution in production batches for
every two-sum height on random operands (seed 4119), carrying history
between calls. Every FP32 output and history element matched full cuBLAS
plus the original convolution at all 2,421 Qwen4 and 1,390 Flash-Next heights.

## Engine comparison · RTX 4090 at 450 W

Development A/B against `317f06af`, four fresh processes per model in ABBA order.
Run `qwada-bench -t conv --seed 47 -r 2` with `-p 8080,8192,16643` for Qwen4
DFlash2 and `-p 8475,8203,16654` for Flash-Next MTP. Use IQ4_XS, INT8 KV,
32,768 context, automatic prefill, exclusive CUDA, RAM n-grams, full pinned mirror,
16 workers, 45% prefill CPU share, fixed placement and no prefix reuse.
Qwen4 held 10,240 GPU slots and Flash-Next held 7,233. The first prefill in each
process also pays initialization costs. Rates divide actual prompt tokens by
median engine time across four requests per build or just the two repeats.

| Model | Prompt tokens | All, tokens/s | Change | Repeats, tokens/s |
|---|---:|---:|---:|---:|
| Qwen4 | 8,250 | 14,179 → 14,467 | +2.03% | 15,891 → 16,237 |
| Qwen4 | 8,364 | 16,866 → 17,233 | +2.17% | 16,871 → 17,245 |
| Qwen4 | 16,950 | 15,831 → 16,196 | +2.31% | 15,756 → 16,201 |
| Flash-Next | 8,640 | 4,650 → 4,652 | +0.02% | 4,885 → 4,886 |
| Flash-Next | 8,364 | 4,741 → 4,733 | −0.17% | 4,742 → 4,737 |
| Flash-Next | 16,950 | 7,869 → 7,928 | +0.76% | 7,869 → 7,811 |

Qwen4 improved at all three lengths. Flash-Next had no consistent single-request
gain. The decode control on Qwen4 went from 5.773 to 5.781 ms/window,
173.23 to 172.99 passes/s and 451.23 to 450.61 tokens/s. Flash-Next went from
19.706 to 19.778 ms/window, 50.75 to 50.56 passes/s and 98.55 to 98.18 tokens/s.

Separate greedy runs with 49,152 context matched all 576 generated tokens
per model across nine prompts of 4,095–32,767 tokens. Both Flash-Next
builds went from 7,233 to 7,131 GPU slots as KV grew. The diagnostic
rounding tests below deliberately use a different reduction at selected
heights. The fused path above preserves the measured order.

## Paired text test · RTX 4090 at 450 W

A diagnostic build alternated the original cuBLAS path and forced single-sum QKV fusion
on the same token IDs. Count fused calls to verify the switch at all 30
Qwen4 or 36 Flash-Next GDN layers. Keep the GDN gate product unchanged.
Use IQ4_XS, INT8 KV, automatic prefill, 32,768 context, RAM n-grams, full
pinned mirror, 16 workers, 45% prefill CPU share and a 6,200-slot budget.
Disable adaptive swaps, PCIe balancing, prompt reuse and suffix drafting.

Use 24 WikiText-2 training prefixes starting 10,240 tokens apart, alternating
8,193 and 8,194 prefill rows for Qwen4 or 8,577 and 8,578 for Flash-Next.
After each prefix, teacher-force 96 targets in three-token verification
windows. Both paths see the same continuation regardless of their predictions.
Compute text perplexity from mean negative log likelihood. Resample the
24 prompt pairs together 10,000 times for percentile intervals.

| Model | Text PPL, original → fused | Relative change and 95% interval | Top choices changed | Mean KL(original ‖ fused) |
|---|---:|---:|---:|---:|
| Qwen4 | 6.2762 → 6.2619 | −0.23% [−1.01%, +0.62%] | 108 / 2,304 | 0.01195 |
| Flash-Next | 4.1495 → 4.1637 | +0.34% [−0.07%, +0.73%] | 48 / 2,304 | 0.00518 |

The KL values measure drift between the two quantized runs over the full
vocabulary. Accuracy against the next text token went from 59.46% to 58.90%
on Qwen4 and 66.80% to 67.01% on Flash-Next. Four control pairs at 8,363,
8,364, 16,949 and 16,950 rows matched on all 384 top choices and logged
target losses per model. The runs kept 6,200 Qwen4 slots and 7,233 variable-size
Flash-Next slots. No matching long-context BF16 scores were available.
These intervals allow both gains and losses.

## BF16 comparison · RTX 4090 at 450 W

The [standard 100 chunks](../precision/quality.md) prefill 256 rows, where
Qwen4 normally uses the two-sum cuBLAS product. The diagnostic build forced
the single-sum path only on the second request of each pair. Use the same
decode scoring as above, the standard Qwen4 BF16 base, all 10,240 expert
slots on GPU and 255 targets per chunk. Verify the target IDs and the
number of fused calls. Intervals resample the 100 chunk pairs 10,000 times.

| Metric | Production | Forced fusion | Paired change and 95% interval |
|---|---:|---:|---:|
| Perplexity | 7.58466 | 7.58737 | +0.036% [−0.300%, +0.378%] |
| Mean KL(BF16 ‖ engine) | 0.063657 | 0.063521 | −0.000136 [−0.001176, +0.000909] |
| Top-1 agreement with BF16 | 89.996% | 89.827% | −0.169 pp [−0.443, +0.110] |

The two paths' top choices differed on 1,491 of 25,500 positions.
The changes in reference metrics are small and uncertain. This test isolates
the effect of rounding on short contexts. It cannot establish long-context
equivalence. As a control, 20 Qwen4 chunks with 2,048 prefill rows and
255 scored positions each matched on all logged scores and top choices.
That control used 6,200 expert slots and a 4,096-token BF16 base.
