# QKV reduction order and quality

[简体中文](../zh/benchmarks/gdn-reductions.md) · [Quality gate](../precision/quality.md)

## Projection sweep · RTX 4090 at 450 W

Windows development test at `317f06af`, CUDA 13.3, CUTLASS 4.9.0,
exclusive CUDA. The experiment leaves production dispatch unchanged.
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

## Paired text test · RTX 4090 at 450 W

A diagnostic build alternated the production path and forced QKV fusion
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
