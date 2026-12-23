# Shared-expert prefill fusion

[简体中文](../zh/benchmarks/shared-cutlass.md) · [Precision](../precision/ada.md)

## Method

The optional CUTLASS path unpacks gate and up weights side by side in the
existing GEMM scratch. Each warp loads both sets of channels for the same
input rows. It applies SwiGLU to FP32 accumulators and saturates to FP16
before writing the down-projection input. The scalar gate and down projection
stay separate. The two FP32 intermediates no longer travel through global
memory, though their storage is still shared with the routed experts.

Schedule channel tiles for the same rows together. At 32,768 rows the input
alone is 128 / 160 MiB on Qwen4 / Flash-Next. Finishing one channel tile
across all rows before the next was slower than the original path on both.

The experiment is disabled by default. Qwen4 uses one accumulation chain,
Flash-Next two alternating sets of 32-element panels with a final FP32 add.
These match the library dispatches observed at 16,384, 24,576, 32,000 and
32,768 rows plus 12,288 for Qwen4 or 8,192 for Flash-Next. Each size can
also leave the last token to decode. Other heights, absent CUTLASS or
insufficient scratch retain the original path.

## Validation · RTX 4090 at 450 W

Windows Release, CUDA 13.3 and CUTLASS 4.9.0. Run
`shared_cutlass_parity --exclusive-cuda --bench`. Compare the complete
activation against two cuBLAS products plus the existing SwiGLU. Check
three rows against CPU double products from the same random FP16 operands,
including deliberate saturation. Repeat one token in the first and last
positions at every eligible height. Check that the next row remains untouched.

All 20 cases had zero maximum absolute and relative error against the GPU
reference. Against double, maxima were 0.123 absolute and 0.092 relative
on Qwen4, 0.469 and 1.0 on Flash-Next. The absolute test allowed
`0.001 × (1 + |reference|)`. Relative errors use a denominator floor of
1e−8 and can be large near zero after rounding to FP16. With placement
controlled, all 448 greedy tokens per model matched across 8,192, 12,288,
16,384, 24,576, 32,000, 32,768 and 8,364-token prompts. Each used 64 new
tokens and the conversation fixture with a WikiText-2 prefix.
Recheck parity when changing the GPU or cuBLAS version.

The isolated translation unit took 15.3 s for sm_89 and 15.6 s for sm_86
by summed `nvcc --time` phases. Neither build spilled registers. Only sm_89
was run. Median CUDA event time per call over eight alternating groups of
ten after two warm-up groups, with operands already in FP16. TFLOP/s counts
both matrix products. Timings include activation.

| Model | Rows | Original µs | Fused µs | TFLOP/s |
|---|---:|---:|---:|---:|
| Qwen4 | 16,383 | 491.36 | 414.26 | 139.85 → 165.88 |
| Qwen4 | 24,575 | 767.95 | 618.75 | 134.22 → 166.59 |
| Qwen4 | 32,000 | 1,018.21 | 822.73 | 131.82 → 163.14 |
| Qwen4 | 32,767 | 1,017.80 | 824.00 | 135.03 → 166.79 |
| Flash-Next | 8,191 | 373.09 | 333.36 | 143.88 → 161.03 |
| Flash-Next | 16,383 | 796.88 | 692.58 | 134.74 → 155.03 |
| Flash-Next | 24,575 | 1,184.20 | 1,045.76 | 136.00 → 154.01 |
| Flash-Next | 32,000 | 1,546.91 | 1,400.63 | 135.57 → 149.73 |
| Flash-Next | 32,767 | 1,563.85 | 1,409.17 | 137.32 → 152.39 |

## Serving · RTX 4090 at 450 W

Development ABBA against the unmodified `f5a671a0` engine using `qwada-bench`.
Four fresh processes per model in one session. Run the conversation fixture
and the depths below three times in the standard order. Discard the first
repetition per process. Report the median of the four remaining times per
build, and prefill tok/s calculated from that median. The fixture inserts
four nonce tokens. The depths compensate for wrapper and body lengths.

- Qwen4 DFlash2 used `-t conv -p 16086,24148,31455,32211 -r 3 --seed 47`.
- Flash-Next MTP used `-t conv -p 8034,16097,24159,31466,32222 -r 3 --seed 47`.

Both used UD-IQ4_XS, INT8 KV, width eight, exclusive CUDA, RAM n-grams,
full pinned expert mirrors, automatic prefill, CPU share 0.45, 16 workers,
a 49,152-token context and a −550 MiB reserve. Use the shipped profiles
with swaps, PCIe balancing, suffix drafting and prompt caches off. Qwen4 used
early fusion, 2,048 MiB prefill reuse and 10,240 expert slots. Flash used
`--expert-cache 6200`, initially 7,233 variable-size slots. KV growth
followed the same schedule in both builds.

| Model | Prompt tokens | Prefill ms | Prefill tok/s |
|---|---:|---:|---:|
| Qwen4 | 16,384 | 990.25 → 988.10 | 16,545 → 16,581 |
| Qwen4 | 24,576 | 1,529.15 → 1,523.85 | 16,072 → 16,128 |
| Qwen4 | 32,000 | 2,036.20 → 2,029.60 | 15,716 → 15,767 |
| Qwen4 | 32,768 | 2,078.85 → 2,070.85 | 15,763 → 15,824 |
| Flash-Next | 8,192 | 1,758.25 → 1,759.50 | 4,659 → 4,656 |
| Flash-Next | 16,384 | 2,095.60 → 2,097.10 | 7,818 → 7,813 |
| Flash-Next | 24,576 | 3,021.25 → 3,011.85 | 8,134 → 8,160 |
| Flash-Next | 32,000 | 3,929.90 → 3,920.50 | 8,143 → 8,162 |
| Flash-Next | 32,768 | 4,028.60 → 4,014.45 | 8,134 → 8,163 |

Conversation decode, independent medians.

| Model | ms/window | Passes/s | tok/s |
|---|---:|---:|---:|
| Qwen4 | 5.759 → 5.747 | 173.64 → 174.02 | 452.31 → 453.28 |
| Flash-Next | 19.390 → 19.338 | 51.57 → 51.71 | 100.14 → 100.42 |

At 32,768 tokens the median prefill rate rose 0.39% / 0.35%. This is a small
single-slot effect. Flash-Next at 8K and 16K was flat to slightly slower.
Decode results overlap. A separate Systems trace confirmed one fused launch
per layer at 16,383 and 32,767 rows and the original activation at 8,363.

A separate Flash-Next control with a 7,330-slot budget started at 7,689
variable-size slots and just 121 MiB free. Decode on the first five greedy
prompts fell to 25–27 tok/s versus 88–103 with 1,017 MiB free. Restarted
before comparisons and excluded the tight run. Paging was not directly measured.
