# GDN gate projection and output normalization

[简体中文](../zh/benchmarks/gdn-gate.md)

The [CUTLASS scan](full-mirror.md#cutlass-gdn-prefill) projects the gate after
each batch of the recurrence. A block computes 64 rows of one 128-channel head.
The FP32 gate stays in shared memory. A warp reads the recurrence output, applies
RMS normalization, the learned scale and the sigmoid gate, then writes FP16.
The buffer normally used for the FP32 gate holds its unpacked FP16 weights.
The activation, state, convolution history and scratch sizes are unchanged.

The gate path requires the fused QKV scan and a height divisible by 2,048 or
equal to 32,000, including one row short in either case. The lower full heights
are 4,096 for Qwen4 and 8,192 for Flash-Next. The upper limit is 32,768.
Other heights keep the full cuBLAS gate product. To disable both GDN fusions
use `--exp qwen4_cutlass=0` or `--exp flash_cutlass=0`.

## Arithmetic and development checks · RTX 4090 at 450 W

Windows, CUDA 13.3, CUTLASS 4.9.0. A height sweep compared the first 1,024
FP32 output rows of the gate product at full heights and one row short.
The selected heights matched for both models. Other heights can change
the cuBLAS reduction, including 4,545 on Qwen4 and 8,960 on Flash-Next.
Recheck when changing GPU or library versions.

Each lane reads four adjacent values. XOR distances 4, 2 and 1 reproduce
the original distances 16, 8 and 4. The two remaining sums run within
each lane before adding the four 32-channel results in order.

Run `gdn_chunk_parity_a3b --exclusive-cuda --bench` and
`gdn_chunk_parity --exclusive-cuda --bench`. Gate outputs, full scan outputs,
state and convolution history matched the GPU references bitwise.
CPU errors use double products and normalization on sampled heads with a
relative denominator floor of 1e−8. Gate timings include normalization,
using medians of ten alternating samples after three warm-ups at 8,191 rows.
Throughput counts the matrix product only.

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
