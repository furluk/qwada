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

The initial fusion's isolated translation unit took 15.3 s for sm_89 and 15.6 s for sm_86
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

## Flash-Next register reduction · RTX 4090 at 450 W

The initial fusion assigns alternating 32-element panels to different warps.
One warp group writes its accumulators to shared memory and the other reads
them after a barrier. The revised kernel gives each warp 32 × 64 outputs and
keeps both FP32 partial sums in registers. Two successive K=16 MMA instructions
update the same sum before switching. All warps participate in activation.
Qwen4 retains 64 × 64 outputs per warp and one sum.

In the same parity benchmark, run the initial and revised kernels in ABBA
order. Each entry is the mean of the two process medians at **450 W**.

| Flash-Next rows | Initial µs | Revised µs | TFLOP/s |
|---|---:|---:|---:|
| 8,191 | 336.38 | 329.54 | 159.58 → 162.89 |
| 16,383 | 686.02 | 666.60 | 156.51 → 161.07 |
| 24,575 | 1,035.36 | 1,011.53 | 155.55 → 159.22 |
| 32,000 | 1,392.12 | 1,349.01 | 150.64 → 155.46 |
| 32,767 | 1,397.18 | 1,368.86 | 153.70 → 156.88 |
| 32,768 | 1,406.68 | 1,365.24 | 152.66 → 157.30 |

At 32,767 rows, Nsight Compute measured 94.94% L2 hits in both kernels
and 45.84% → 47.05% tensor pipe activity at **450 W**.
Registers per thread fell from 234 to 220 on sm_89. The revised translation
unit took 16.5 s for sm_89 and 15.8 s for sm_86 by summed `nvcc --time`
phases. Neither build spilled. Only sm_89 was run.
All 448 Flash-Next greedy tokens matched the initial fusion on the same
seven prompts described above.

The parity test also places +4,096 and −4,096 in even panels with 1/8,192
in an intervening odd panel. The correct FP16 activation is 0.25. A single
FP32 accumulation chain loses the small term and returns zero. All 20
cases matched cuBLAS plus SwiGLU bitwise, with the same CPU error maxima.

Flash-Next MTP development ABBA at **450 W** used the serving procedure
above with fusion enabled in both builds. Only the reduction changed.

| Prompt tokens | Initial tok/s | Revised tok/s |
|---|---:|---:|
| 8,192 | 4,654.9 | 4,651.5 |
| 16,384 | 7,821.8 | 7,822.6 |
| 24,576 | 8,146.5 | 8,157.7 |
| 32,000 | 8,154.7 | 8,156.5 |
| 32,768 | 8,161.1 | 8,159.9 |

At **450 W**, decode medians were 19.379 → 19.493 ms/window,
51.60 → 51.30 passes/s and 100.20 → 99.62 tok/s. All eight measured
continuations had 868 tokens. The kernel speedup did not produce a
consistent single-request throughput change.

## Reusing router inputs for the shared gate · RTX 4090 at 450 W

The same experiment also tiles the BF16 router and scalar gate. Both read
the same rows. Compute their products back to back in tiles of 8,192 rows,
then run expert selection. The input and router logits for one tile occupy
40 MiB on Qwen4 and 56 MiB on Flash-Next. The weights and scalar output
fit alongside them in the 72 MiB L2. No cache reservation or extra
allocation is required.

The full-height library reduction determines which rows can be tiled.
CUTLASS uses two warp groups to sum alternating 32-element panels before
adding the two FP32 partial sums. The single-chain case uses cuBLAS on
each tile. The scalar product always uses cuBLAS.

| Model | Input rows | Router |
|---|---|---|
| Qwen4 | 24,575 / 24,576 / 31,999 / 32,000 | CUTLASS |
| Qwen4 | 32,767 / 32,768 | cuBLAS |
| Flash-Next | 16,383 / 24,575 / 31,999 / 32,767 | CUTLASS |

Other heights keep the full-height router and scalar gate. Tiling both
cuBLAS products changed router scores at several heights. Tiling the
scalar gate on Flash-Next also changed results at the even heights above
8,192. Tiling SwiGLU with the down projection was slower on both models.

At **450 W**, `shared_cutlass_parity --exclusive-cuda --bench` compared
every router logit and scalar output with the full-height cuBLAS calls.
All ten cases matched bitwise. Against double products on the first and
last rows and both sides of the first tile boundary, maximum absolute /
relative errors were 5.081e−6 / 0.00323 for Qwen4 and 3.786e−6 / 0.00550
for Flash-Next. The same seven prompts matched all 448 greedy tokens per
model. The revised translation unit compiled in 18.0 s for sm_89 and
17.7 s for sm_86 without spills. Only sm_89 was run.

Median time for both products in the alternating benchmark above at **450 W**.

| Model | Rows | Full µs | Tiled µs | TFLOP/s |
|---|---:|---:|---:|---:|
| Qwen4 | 24,575 | 239.10 | 216.48 | 108.19 → 119.50 |
| Qwen4 | 31,999 | 319.64 | 289.42 | 105.38 → 116.39 |
| Qwen4 | 32,767 | 310.86 | 298.79 | 110.96 → 115.44 |
| Flash-Next | 16,383 | 326.01 | 312.58 | 131.99 → 137.66 |
| Flash-Next | 24,575 | 500.48 | 477.86 | 128.97 → 135.08 |
| Flash-Next | 31,999 | 661.85 | 635.48 | 126.99 → 132.26 |
| Flash-Next | 32,767 | 671.27 | 638.00 | 128.21 → 134.90 |

Development ABBA at **450 W** used the serving procedure above with the
shared fusion on in both builds. Compare the register reduction alone with
the same reduction plus input tiling. Use depths `24148,31455,32211` for
Qwen4 DFlash2 and `16097,31466,32222` for Flash-Next MTP.

| Model | Prompt tokens | Prefill ms | Prefill tok/s |
|---|---:|---:|---:|
| Qwen4 | 24,576 | 1,524.60 → 1,523.90 | 16,119.6 → 16,127.0 |
| Qwen4 | 32,000 | 2,029.65 → 2,027.85 | 15,766.3 → 15,780.3 |
| Qwen4 | 32,768 | 2,072.60 → 2,072.30 | 15,810.1 → 15,812.4 |
| Flash-Next | 16,384 | 2,093.85 → 2,093.30 | 7,824.8 → 7,826.9 |
| Flash-Next | 32,000 | 3,926.30 → 3,921.30 | 8,150.2 → 8,160.6 |
| Flash-Next | 32,768 | 4,017.10 → 4,009.70 | 8,157.1 → 8,172.2 |

| Decode at 450 W | ms/window | Passes/s | tok/s |
|---|---:|---:|---:|
| Qwen4 | 5.754 → 5.757 | 173.79 → 173.71 | 452.70 → 452.18 |
| Flash-Next | 19.499 → 19.382 | 51.29 → 51.60 | 99.59 → 100.19 |

The median prefill changes stayed below 0.2%. Decode does not use this
path and the observed ranges overlap.

At **450 W**, Nsight Compute application range replay covered 40 router
and gate pairs at 32,767 rows, four pairs per CUDA graph and ten replays
after warm-up, without cache flushing. Per pair, Qwen4 DRAM reads fell
from 220.2 to 134.2 MB and the L2 hit rate rose from 78.23% to 90.53%.
Flash-Next reads fell from 293.4 to 193.3 MB and hits rose from 86.93% to
87.78%. Profiling perturbed launch timing. In a separate unprofiled ABBA
at **450 W**, Flash-Next graphs took 668–672 µs per pair before tiling and
631–634 µs after tiling.
