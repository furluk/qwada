# Flash-Next single-token expert down projections

[简体中文](../zh/precision/flash-down.md) · [IQ4_XS projections](flash-iq4.md) · [IQ3_XXS projections](flash-iq3.md)

For one token, the routing plan keeps at most one entry per expert.
The group number is therefore also the entry number. For 640 inputs,
2,560 outputs and a grid that covers every route, the Q5_0 and IQ4_NL
down projections use this property in `dm_single_down_kernel`.
Wider windows and grids that must loop over groups retain the grouped
path. Qwen4 uses different dimensions.

Each block checks the active group count before reading the pointer,
destination or packed activation. It stages one Q8_1 row in shared
memory and decodes the weights before a single barrier. Four warps
compute 16 output rows. The eight lanes per row use the same five
weight calls, scale products and reduction order as the grouped dot.
The scratch layout and persistent allocations are unchanged.

## Parity

Run `native_grouped_parity --exclusive-cuda --glue-down`. With
fixed random weights and activations, the test compares output
bits against the reference GPU path and checks token positions
across windows of one to eight. Frozen hashes cover all eight
tokens for the first expert. Tests also include empty plans,
repeated and invalid IDs and the grouped fallback. The full
`--glue` sweep passed 185 cases. The grouped suite and
`dec_moe_parity --kq --exclusive-cuda` passed. Compute Sanitizer
reported no memory errors, synchronization errors or races.

| Down | Frozen hash | GPU max error | CPU max absolute error | CPU max error / max reference magnitude |
|---|---|---:|---:|---:|
| Q5_0 | `90052fa5931e4693` | 0 | 2.053669 | 1.043667e−2 |
| IQ4_NL | `72401a3a4675a0b1` | 0 | 1.400036e−4 | 8.815088e−8 |

Both GPU errors are zero in absolute and relative terms. The CPU
column uses a dequantized double-precision dot. For Q5_0 the GPU
subtracts the code offset using the FP16 sum stored before activation
quantization. Using that same sum in the CPU calculation reduces
the maximum absolute error to 3.240927e−5 and the relative measure
to 1.644769e−7. Both builds give the same errors.

## Down projection timings

Development A/B against `28e00103` on an RTX 4090 at 450 W.
Run `native_grouped_parity --exclusive-cuda --glue-down --bench`.
The graph prepares a separate routing plan and packed input for
each of 48 layers, then disables the producers. Each layer has
seven resident experts with distinct weight addresses. Times are
the mean of two run medians per build in A/B/B/A order, with 20
warm-ups and 40 timed graphs per run. Bandwidth counts only weights.

| Down | Grouped µs | Single µs | Time change | Grouped GB/s | Single GB/s |
|---|---:|---:|---:|---:|---:|
| Q5_0 | 11.062 | 10.515 | −4.94% | 712.8 | 749.9 |
| IQ4_NL | 11.090 | 9.344 | −15.74% | 581.7 | 690.4 |

Cold Nsight Compute captures on the RTX 4090 at 450 W used eight
resident experts out of ten routes. The launches used 160 × 10
blocks of 128 threads, replacing 80 × 10 blocks of 256 threads.

| Down | Warp instructions | L2 read sectors | DRAM read MB |
|---|---:|---:|---:|
| Q5_0 | 2,272,000 → 1,834,240 | 307,497 → 299,150 | 9.065 → 9.027 |
| IQ4_NL | 2,604,160 → 2,054,400 | 265,376 → 247,882 | 7.444 → 7.389 |

Both kernels used 40 registers per thread, 720 bytes of static shared
memory per block and no spills on sm_89 and sm_86. Only sm_89 was
run. Parallel `nvcc --time` totals for `dec_moe.cu` were 296.46 s
(sm_89) and 308.88 s (sm_86). The sm_89 build of `iq_kernels.cu`
took 154.84 s.

## Live verification

Development Nsight Systems comparison on the RTX 4090 at 450 W,
using `--exclusive-cuda`, `--ple-io ram`, INT8 KV, the full pinned
expert mirror, 16 workers and 7,233 GPU slots. Adaptive swaps,
PCIe balancing and suffix drafting were off. The MTP runs used
ten short greedy requests and six seeded requests with a 32,768-token
cap. All 339 output IDs matched.

Times are medians in µs. The GPU interval runs from the preceding
hyper-connection's end to the start of the merge. The full interval
includes the merge and its CPU wait.

| Gate and up | Down | Calls | Down µs | GPU interval µs | Full interval µs |
|---|---|---:|---:|---:|---:|
| IQ4_XS | Q5_0 | 2,795 | 7.296 → 6.944 | 23.296 → 22.688 | 382.395 → 386.746 |
| IQ4_XS | IQ4_NL | 860 | 7.680 → 6.240 | 23.727 → 22.064 | 350.043 → 355.355 |
| IQ3_XXS | Q5_0 | 4,300 | 7.872 → 7.520 | 25.056 → 24.575 | 294.988 → 299.308 |
| IQ3_XXS | IQ4_NL | 1,720 | 7.488 → 6.816 | 24.703 → 23.824 | 263.644 → 271.436 |
| IQ2_S | IQ4_NL | 215 | 6.591 → 5.535 | 26.495 → 25.888 | 307.419 → 311.163 |

Across 9,890 eligible calls the down median fell 7.648 → 6.976 µs
(−8.79%). The GPU interval fell 24.768 → 24.128 µs (−2.58%).
The full interval rose 316.619 → 320.764 µs (+1.31%). The unchanged
430 single-token IQ2_S calls with Q2_0 down also spent longer in the
full interval (+2.50%). The 5,232 wider calls stayed on the grouped
kernel with a down median of 12.367 → 12.384 µs.

Twelve long greedy prompts of 4,095 to 32,767 tokens used a
49,152-token cap and generated 64 tokens each. All 768 MTP and
768 DFlash2 output IDs matched. DFlash2 draft counts differed on
ten prompts. As KV grew, the slot counts matched between builds
(MTP 7,233 → 7,208 → 7,131 and DFlash2 7,233 → 7,210 → 7,139).
Neither build read expert blobs from disk.

## Single-request throughput

Development `qwada-bench` A/B against `28e00103` on the RTX 4090
at 450 W. The runs used the placement above, a 32,768-token cap,
seed 47 and two repetitions per process. Each column gives the
median of four samples per build in A/B/B/A process order.

| Mode | Workload | Verify ms | ms/window | Tokens/window | Passes/s | Tokens/s | Rate change |
|---|---|---:|---:|---:|---:|---:|---:|
| Plain | conv | 11.805 → 11.837 | 12.494 → 12.443 | 1.000 | 80.04 → 80.37 | 80.04 → 80.37 | +0.41% |
| MTP | conv | 18.194 → 18.048 | 19.457 → 19.393 | 1.962 | 51.39 → 51.56 | 99.80 → 100.13 | +0.33% |
| MTP | prose | 18.931 → 18.832 | 20.016 → 19.820 | 1.894 | 49.96 → 50.45 | 94.16 → 95.09 | +0.98% |

Plain decode used 868 windows. MTP conversation used 447 windows
with 87.09% acceptance, prose 633 with 84.81% in every sample.
Sample ranges overlapped for every workload. The kernel time
savings did not produce a clear single-request decode speedup.

Fresh 16,384-token prefill in the same runs took 2,125.90 → 2,208.55 ms
(7,706.9 → 7,418.4 tokens/s). One of the two second repetitions with
the new build took 2,248.0 ms. The other three second repetitions
across both builds took 2,059.1–2,060.1 ms.

A separate prefill-only A/B/B/A on the RTX 4090 at 450 W used eight
fresh 16,384-token prompts per process. No prompt tokens were reused.
The larger sample did not reproduce the drop.

| Prefill | Samples per build | Median ms | Tokens/s | Rate change |
|---|---:|---:|---:|---:|
| All | 16 | 2,058.10 → 2,059.05 | 7,960.7 → 7,957.1 | −0.05% |
| First per process | 2 | 2,433.65 → 2,416.30 | 6,732.3 → 6,780.6 | +0.72% |
| Subsequent | 14 | 2,057.95 → 2,058.10 | 7,961.3 → 7,960.7 | −0.01% |
