# Flash-Next expert down projections

[简体中文](../zh/precision/flash-down.md) · [IQ4_XS projections](flash-iq4.md) · [IQ3_XXS projections](flash-iq3.md)

For one token, the routing plan keeps at most one entry per expert.
The group number is therefore also the entry number. For 640 inputs,
2,560 outputs and a grid that covers every route, the Q5_0 and IQ4_NL
down projections use this property in `dm_single_down_kernel`.
Both formats also support multi-token groups. Other windows and
short single-token grids use the grouped path. Qwen4 has different
dimensions.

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

## Single-token down projection timings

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

## Single-token verification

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

## Single-request throughput with the single-token kernel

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

## Multi-token Q5_0 and IQ4_NL

For two to eight tokens and packed 640 × 2,560 weights,
`dm_multi_down_kernel` assigns eight lanes to each output row. The
planner keeps at most one entry per token for an expert. A block
can therefore stage all the group's Q8_1 inputs for 32 rows at
once. It starts aligned 16-byte copies, loads five weight fragments
per lane and looks up output destinations before waiting for the
inputs. A block that handles a second group waits for the previous
readers before reusing shared memory.

Each lane holds the same weights across the group's dot products.
Groups of seven or eight entries no longer reload weights after the
sixth. The XOR reduction leaves the sum in every lane, so lane
`j` writes entry `j` to its own destination. Q5_0 uses the FP16 sum in
Q8_1 for the code offset. IQ4_NL expands the packed codes with the
same lookup table as the grouped dot. Both preserve the reduction
order and require a 16-byte aligned activation buffer. Weight rows
are 440 bytes for Q5_0 and 360 for IQ4_NL. Other layouts and windows
above eight use the grouped kernel.

Run `native_grouped_parity --exclusive-cuda --glue-down`. The test
compares every active output row with the reference GPU path,
checks rotated inputs across all widths, and checks untouched CPU
routes. It also scatters group sizes eight through one across the
window, repeats a resident ID and tests an empty GPU plan. The
frozen hashes and CPU errors in the parity table apply here too.

### Multi-token timings for Q5_0

Development A/B against `6681e10e` on the RTX 4090 at 450 W.
Run `native_grouped_parity --exclusive-cuda --glue-down --bench`.
The same 48-layer graph now uses three recurring experts, four
private experts per token and three CPU routes per token. Each
layer has distinct weights. Times are medians of four run medians
per build (ABBA, BAAB), with 20 warm-ups and 40 timed graphs per
run. Bandwidth counts each expert's weights once.

| Tokens | Experts | µs/call | Time change | GB/s |
|---:|---:|---:|---:|---:|
| 2 | 11 | 15.296 → 14.827 | -3.07% | 810.0 → 835.7 |
| 3 | 15 | 19.840 → 19.136 | -3.55% | 851.6 → 882.9 |
| 4 | 19 | 24.063 → 23.253 | -3.37% | 889.4 → 920.4 |
| 8 | 35 | 41.703 → 40.010 | -4.06% | 945.4 → 985.4 |

Cold Nsight Compute captures on the RTX 4090 at 450 W count
32-byte L2 read sectors. The first four rows use the graph above.
The last three vary sharing with `--glue` and pools of 11, 35 and
9 IDs. The 16-row prototype used 1,557,821 sectors with 35 experts.
Computing 32 rows per block halves the number of blocks that stage
each group's activations.

| Tokens | Experts | Warp instructions | L2 read sectors | L2 change | DRAM read MB |
|---:|---:|---:|---:|---:|---:|
| 2 | 11 | 3,354,720 → 2,912,320 | 419,827 → 407,706 | -2.89% | 12.448 → 12.412 |
| 3 | 15 | 5,194,800 → 4,093,920 | 567,279 → 557,522 | -1.72% | 16.959 → 16.923 |
| 4 | 19 | 6,510,640 → 5,249,040 | 717,775 → 706,901 | -1.51% | 21.476 → 21.434 |
| 8 | 35 | 11,586,560 → 9,709,360 | 1,320,056 → 1,304,591 | -1.17% | 39.521 → 39.476 |
| 2 | 9 | 3,053,280 → 2,718,880 | 351,238 → 340,058 | -3.18% | 10.197 → 10.161 |
| 8 | 25 | 11,384,080 → 8,559,040 | 976,994 → 971,117 | -0.60% | 28.252 → 28.216 |
| 8 | 8 | 8,702,080 → 5,927,040 | 368,368 → 356,563 | -3.20% | 9.105 → 9.069 |

The 185 `--glue` cases, including the nine-token fallback, matched
bit for bit. The grouped suite and `dec_moe_parity --kq --exclusive-cuda`
passed. Compute Sanitizer found no memory or synchronization errors
in `--glue-down` and no races on the first eight-token Q5_0 down
launch. Both sm_89 and sm_86 used 60 registers per thread, 5,760
bytes of shared memory per block and no spills. Parallel
`nvcc --time` totals for `dec_moe.cu` were 237.70 s and 237.97 s
respectively. Only sm_89 was run.

### Multi-token verification for Q5_0

Development Nsight Systems comparison against `6681e10e` on the RTX
4090 at 450 W. The same MTP settings and mix of ten greedy and six
seeded requests as above gave identical IDs for all 339 tokens.
The calls below cover 20 IQ3_XXS layers and 13 IQ4_XS layers with
Q5_0 down. The GPU and full intervals use the same boundaries as
in the single-token comparison. Times are medians.

| Tokens | Calls | Down µs | GPU interval µs | Full interval µs |
|---:|---:|---:|---:|---:|
| 2 | 1,782 | 10.112 → 9.407 | 35.823 → 34.976 | 554.216 → 525.721 |
| 3 | 429 | 11.360 → 10.560 | 37.695 → 37.087 | 944.402 → 875.091 |
| 8 | 1,386 | 18.688 → 17.824 | 53.648 → 52.895 | 1,853.381 → 1,792.935 |

Across 3,597 matched calls the median paired saving was 0.673 µs
for the projection and 0.863 µs for the GPU interval. The baseline
trace overlapped a build. The 1,417 unchanged multi-token IQ4_NL
calls had nearly identical projection medians (11.712 → 11.711 µs)
but a 4.51% shorter full interval too. The CPU waits in these traces
cannot establish an end-to-end speedup.

For each drafter the same twelve long greedy prompts as above
gave 768 matching output IDs. Draft counts matched on MTP and
differed on nine DFlash2 prompts. Both builds followed the same
slot counts (7,233 → 7,208 → 7,131 on MTP and 7,233 → 7,210 → 7,139
on DFlash2), with no expert blob reads from disk.

### Single-request throughput with multi-token Q5_0

Development `qwada-bench` A/B against `6681e10e` on the RTX 4090
at 450 W. MTP used the same placement, 32,768-token cap and seed 47.
No compilation overlapped the timed runs. Medians use two repetitions
per process and four samples per build in A/B/B/A order.

| Workload | Verify ms | ms/window | Tokens/window | Passes/s | Tokens/s | Rate change |
|---|---:|---:|---:|---:|---:|---:|
| conv | 18.190 → 18.112 | 19.512 → 19.316 | 1.962 → 1.962 | 51.25 → 51.77 | 99.52 → 100.53 | +1.016% |
| prose | 18.792 → 18.772 | 19.729 → 19.758 | 1.894 → 1.894 | 50.69 → 50.61 | 95.53 → 95.39 | -0.141% |

Conversation used 447 windows at 87.09% acceptance and prose used
633 at 84.81% in every run. The sample ranges overlapped on both
workloads. The kernel savings did not give a consistent single-request
throughput gain. Fresh 16,384-token prefill took 2,126.15 → 2,126.25 ms
(7,705.9 → 7,705.6 tokens/s).

### Multi-token IQ4_NL

Development A/B against `8467ad0d` on the RTX 4090 at 450 W. The
same 48-layer `--glue-down --bench` runs and cold Nsight Compute
captures as for Q5_0 give the following medians and read counts.

| Tokens | Experts | µs/call | Time change | GB/s | L2 read sectors | DRAM read MB |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 11 | 15.253 → 12.797 | -16.10% | 664.6 → 792.2 | 359,564 → 336,856 | 10.213 → 10.160 |
| 3 | 15 | 19.635 → 16.339 | -16.79% | 704.0 → 846.1 | 484,142 → 460,657 | 13.905 → 13.851 |
| 4 | 19 | 23.495 → 19.741 | -15.98% | 745.3 → 887.0 | 608,340 → 584,503 | 17.597 → 17.543 |
| 8 | 35 | 40.317 → 33.429 | -17.08% | 800.1 → 964.9 | 1,102,474 → 1,075,526 | 32.363 → 32.309 |

Warp instructions fell 16.52–22.64%. L2 reads also fell 7.89%,
3.16% and 11.69% with pools of 11, 35 and 9 IDs. The Q5_0 control
changed by at most 0.26% across these four widths.

All 186 `--glue` cases including both nine-token fallbacks, the
grouped suite and `dec_moe_parity --kq --exclusive-cuda` matched
bitwise. Compute Sanitizer reported no memory or sync errors on
`--glue-down` and no races on the first eight-token IQ4_NL launch.
On sm_89 and sm_86 the kernel used 57 registers per thread, 5,760
shared bytes per block and no spills. Parallel `nvcc --time` totals
for `dec_moe.cu` were 265.86 s and 266.14 s. Only sm_89 was run.

In the same Nsight Systems MTP workload, 1,417 IQ4_NL calls took
11.680 → 9.824 µs at the median. The GPU interval fell from 39.807
to 37.951 µs. Including the merge and CPU wait gave 733.013 → 734.198 µs.
All 339 output IDs matched. The twelve long prompts also reproduced
all 768 greedy IDs per drafter at the same slot counts. Draft counts
matched for MTP and differed for seven DFlash2 prompts.

MTP medians use the same `qwada-bench` A/B/B/A setup at 450 W.

| Workload | Verify ms | ms/window | Tokens/window | Passes/s | Tokens/s | Rate change |
|---|---:|---:|---:|---:|---:|---:|
| conv | 18.230 → 18.127 | 19.499 → 19.386 | 1.962 → 1.962 | 51.29 → 51.58 | 99.59 → 100.17 | +0.579% |
| prose | 18.823 → 18.815 | 19.660 → 19.758 | 1.894 → 1.894 | 50.87 → 50.61 | 95.87 → 95.39 | -0.497% |

Both workloads had overlapping ranges. Fresh 16,384-token prefill
took 2,127.15 → 2,127.80 ms (7,702.3 → 7,700.0 tokens/s).
