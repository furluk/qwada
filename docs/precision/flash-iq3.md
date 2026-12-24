# Flash-Next IQ3_XXS routing and expert projections

[简体中文](../zh/precision/flash-iq3.md) · [Routed IQ4_XS](routed-gate-up.md) · [Ada validation](ada.md)

Flash-Next's fused routing and gate/up kernel builds a list of GPU
experts from the routed expert IDs and residency table. Each warp
computes two rows of an expert. With 2,560 inputs this takes two full
passes of 32 blocks each, then a half pass. The IQ3_XXS path keeps the
full passes in a loop to shorten the lifetime of the decoded weights.
All 256 threads load one codebook entry each. A block barrier makes
the table visible before the first integer dot product.

For a single token with at most 32 routes, the first warp of each
block matches identical expert IDs, skips invalid and nonresident
entries, and keeps the earliest occurrence of each resident expert.
A ballot and population count assign consecutive indices in routing
order. Each expert now has exactly one entry. The lead block writes
the plan for the later projections, including the final offset even
when no experts are resident. This specialization uses the same
IQ3_XXS decoder, Q8_1 inputs and `DP4A` dot products. It bypasses
the shared mask table and inter-warp scans. Other windows use the
general plan.

For four through eight tokens, the block copies the Q8_1 inputs to
shared memory asynchronously while building its routing plan. It
waits at the plan barrier before using the inputs. Shorter windows,
windows beyond eight and inputs without 16-byte alignment use direct
loads. The general kernel reserves an extra 22.5 KiB of shared
memory per block even on its direct path. The single-token
specialization omits that buffer. Persistent memory and expert
slots do not change.

This applies to matching IQ3_XXS gate and up projections in the
640-unit routing kernel. The separate publication block, CPU expert
work, peer path, other formats and Qwen4's grouped kernel are unchanged.
The integer dot, its signed truncation, the order of floating-point
accumulation and the final warp reduction are unchanged.

## Parity

Run `native_grouped_parity --exclusive-cuda --glue-iq3` for the focused
check or `native_grouped_parity --exclusive-cuda --glue` for the format
sweep. In the focused test, each token selects ten experts from 512.
Three GPU experts recur across tokens, four GPU experts are private
to each token and three routes are off the GPU. The test checks both
projections before SwiGLU. It rotates the inputs through all positions
at widths one through eight and offsets the eight-token input by four
bytes to check direct loads on the same values. The single-token
checks cover 32 and 33 routes, repeated IDs, out-of-range IDs and
an empty GPU plan. They also verify that skipped rows stay untouched.

The raw gate/up floats matched the unfused grouped reference bit for
bit and retained the `669088fd` hash `4cc94b6f42bdd515`. Against scalar
dequantization with double accumulation for the first expert, maximum
absolute error was 2.903510e−5 and maximum absolute error divided by
the largest reference magnitude was 6.328686e−6. Applying the engine's
integer truncation per 32 values on the CPU reduced maximum absolute
error to 3.744781e−7. Compute Sanitizer reported no memory errors,
synchronization errors or races. The 160 routing cases, full grouped
suite and `dec_moe_parity --kq --exclusive-cuda` passed, including
late-arriving weights and the CPU publication block.

## Loop and shared memory

Development A/B on an RTX 4090 at 450 W, `669088fd` to `ead1704c`. Run
`native_grouped_parity --exclusive-cuda --glue-iq3 --bench`.
The graph replays the production routing and gate/up nodes on 48
independent sets of weights with the engine's shared memory preference.
The CPU publication block is off in this test. Each time averages the
two run medians in A/B/B/A order, with 20 warm-ups and 40 measured
graphs per process and width. Effective bandwidth counts 1,254,400
bytes per distinct GPU expert.

| Tokens | GPU experts | Baseline µs | Revised µs | Time change | Baseline GB/s | Revised GB/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7 | 12.992 | 12.370 | −4.79% | 675.9 | 709.8 |
| 2 | 11 | 19.102 | 17.429 | −8.76% | 722.4 | 791.7 |
| 3 | 15 | 24.596 | 22.684 | −7.77% | 765.0 | 829.5 |
| 4 | 19 | 31.562 | 28.594 | −9.41% | 755.1 | 833.5 |
| 5 | 23 | 37.812 | 34.237 | −9.45% | 763.0 | 842.7 |
| 6 | 27 | 43.272 | 39.712 | −8.23% | 782.7 | 852.9 |
| 7 | 31 | 50.634 | 46.515 | −8.13% | 768.0 | 836.0 |
| 8 | 35 | 55.957 | 51.606 | −7.78% | 784.6 | 850.8 |

In cold Nsight Compute captures with 100 KiB allocated to shared memory
per SM, the eight-token kernel read 2.38 → 1.69 million L2 sectors and
44.02 → 44.00 MB from DRAM. DRAM throughput rose from 66.13% to
78.06% of peak. Barrier stalls rose from 0.95% to 3.16%.
The revised kernel used 108 registers per thread without spills on
both sm_89 and sm_86, down from 128 on the sm_89 baseline. Only sm_89
was run. During parallel compilation, `nvcc --time` totals for
`dec_moe.cu` were 295.65 s (sm_89) and 290.89 s (sm_86).
The sm_89 build took 119.84 s for `iq_kernels.cu` and 155.59–201.05 s
per peer translation unit.

## Flash-Next verification

Development A/B on an RTX 4090 at 450 W against `669088fd` using
`--exclusive-cuda`, `--ple-io ram`, INT8 KV, the 56.24 GiB full pinned
mirror and 16 pool workers. Adaptive swaps, PCIe balancing and suffix
drafting were off. Both builds started with 7,233 GPU expert slots.

The Nsight Systems MTP traces covered ten short greedy requests and
six seeded requests. Both generated the same 339 tokens. Each trace
included 9,072 IQ3_XXS routing launches, 28 of 48 layers per window.
Both grids had 224 work blocks and one publication block. The GPU
interval runs from the end of the preceding hyper-connection to the
start of the expert merge. It includes overlap with the shared expert.
The full interval extends through the merge, including CPU waits.
Times are medians in µs.

| Tokens | Calls | Kernel | GPU interval | Full interval |
|---:|---:|---:|---:|---:|
| 1 | 6,020 | 15.584 → 13.632 | 28.480 → 26.528 | 298.587 → 284.716 |
| 2 | 1,512 | 23.360 → 21.023 | 39.424 → 36.671 | 505.081 → 486.169 |
| 3 | 364 | 24.959 → 22.111 | 42.032 → 38.640 | 875.204 → 813.829 |
| 8 | 1,176 | 32.016 → 27.343 | 57.743 → 52.671 | 1,738.710 → 1,654.809 |

Weighting these medians by call counts gives 19.386 → 16.982 µs
for the kernel and 34.641 → 32.093 µs for the GPU interval.
The full interval decreased by 4.73%, but the IQ4_XS and IQ2_S
controls also decreased by 4.46% and 6.62% respectively. Their
routing kernels changed by +0.19% and −0.60%. The traces cannot
isolate the effect on time spent waiting for other tiers.

With a 49,152-token context cap, twelve greedy prompts from 4,095 to
32,767 tokens each produced 64 tokens. All 768 tokens matched under
MTP and all 768 matched under DFlash2. Elastic KV reduced the number
of GPU slots to 7,208 then 7,131 for MTP and to 7,210 then 7,139 for
DFlash2. The counts matched within each pair, and neither build read
expert blobs from disk. The DFlash2 runs differed in the number of
proposals, so these checks compare output IDs only.

## Throughput

Development `qwada-bench` with MTP on the RTX 4090 at 450 W. Each
process ran two repetitions with seed 47 and a 32,768-token context
cap. The columns show independent medians of four samples per build,
in A/B/B/A process order. One pass verifies one window.

| Workload | Verify ms | ms/window | Tokens/window | Passes/s | Tokens/s | Rate change |
|---|---:|---:|---:|---:|---:|---:|
| conv | 18.363 → 18.237 | 19.702 → 19.546 | 1.962 → 1.962 | 50.76 → 51.16 | 98.56 → 99.35 | +0.80% |
| prose | 18.987 → 18.962 | 19.906 → 20.025 | 1.894 → 1.894 | 50.24 → 49.94 | 94.68 → 94.12 | −0.60% |

Every run used 447 windows on conversation and 633 on prose. Acceptance
was unchanged at 87.09% and 84.81% respectively. Conversation ranged
from 96.26–99.90 tokens/s on the baseline and 98.49–100.28 with the
change. Prose ranged from 94.37–95.03 and 93.48–94.88 tokens/s.
The ranges overlap for both workloads. The kernel improvement is
measurable, but a consistent single-request speedup remains unproven.

Fresh 16,384-token prefill took 2,127.45 → 2,126.15 ms
(7,701.2 → 7,705.9 tokens/s, +0.06%).

## Single-token routing

Development A/B against `ead1704c` on the RTX 4090 at 450 W, with
the same 48-layer graph and placement controls as above. At one token
and seven resident experts, the mean of the two run medians fell
from 12.384 to 11.979 µs (−3.27%, 709.0 → 733.0 GB/s). At two through
eight tokens the changes ranged from −0.19% to +1.06%. A prototype
that put both paths in the same compiled kernel slowed some wide
windows by 3–7%, so dispatch selects the specialization before launch.

In cold Nsight Compute captures the one-token kernel executed
4.13 → 3.74 million warp instructions. Barrier stalls fell from
3.32% to 2.92%, while long scoreboard stalls rose from 55.76% to
62.35%. DRAM traffic barely changed (8.855 → 8.835 MB read).
Static shared memory fell from 33,888 to 9,792 bytes per block and
registers per thread fell from 108 to 71. The grid keeps the same
work budget to leave room for the shared expert. The sm_86 build
also used 71 registers with no spills. Only sm_89 was run.
Parallel `nvcc --time` totals for `dec_moe.cu` were 301.27 s
(sm_89) and 296.78 s (sm_86).

The paired MTP traces produced identical IDs for all 339 tokens.
The single-token path ran on 6,020 of 9,072 IQ3_XXS calls. Both
grids used 224 work blocks plus the publication block. Interval
definitions and trace workload match the verification test above.

| Tokens | Calls | Kernel µs | GPU interval µs | Full interval µs |
|---:|---:|---:|---:|---:|
| 1 | 6,020 | 13.632 → 12.096 | 26.528 → 24.928 | 308.923 → 290.796 |
| 2 | 1,512 | 20.928 → 20.864 | 36.624 → 36.559 | 508.457 → 487.081 |
| 3 | 364 | 22.336 → 21.919 | 38.751 → 38.607 | 861.348 → 826.197 |
| 8 | 1,176 | 27.360 → 28.048 | 52.591 → 53.231 | 1,714.072 → 1,703.176 |

For one token, median kernel time fell by 11.27% and the GPU interval
by 6.03%. The full interval also fell for the unchanged IQ4_XS and
IQ2_S controls (403.066 → 385.371 and 270.044 → 253.597 µs).
The full interval includes host waits and cannot isolate the GPU gain.

Across the same twelve long prompts, all 768 greedy tokens matched
for MTP and all 768 for DFlash2. GPU slot counts matched at each
step (MTP 7,233 → 7,208 → 7,131 and DFlash2 7,233 → 7,210 → 7,139).
The full mirror supplied every displaced expert. DFlash2 proposal or
acceptance counts differed on ten prompts, so only output IDs are
compared for DFlash2.

### End-to-end rates

Development `qwada-bench` on the RTX 4090 at 450 W against `ead1704c`.
Each mode ran in A/B/B/A order with two repetitions per process,
seed 47, the same fixed placement settings and a 32,768-token cap.
Columns are independent medians of four samples per build.

| Mode | Workload | Verify ms | ms/window | Tokens/window | Passes/s | Tokens/s | Rate change |
|---|---|---:|---:|---:|---:|---:|---:|
| MTP | conv | 18.342 → 18.232 | 19.739 → 19.492 | 1.962 | 50.66 → 51.30 | 98.38 → 99.62 | +1.27% |
| MTP | prose | 18.982 → 18.837 | 20.085 → 19.843 | 1.894 | 49.79 → 50.40 | 93.84 → 94.98 | +1.22% |
| Plain | conv | 11.937 → 11.964 | 12.607 → 12.603 | 1.000 | 79.32 → 79.35 | 79.32 → 79.35 | +0.04% |

The MTP runs had identical window counts and acceptance. Single-token
windows made up 35.57% of conversation and 37.44% of prose. All 868
windows per plain run had one token. Plain decode went in opposite
directions in the two pairs. The MTP sample ranges also overlap
(conversation 97.76–99.46 vs 98.36–100.12 tokens/s, prose 93.09–94.66
vs 93.79–95.29). The kernel saving is measurable, but these runs do
not establish a consistent end-to-end gain. Fresh 16,384-token prefill
took 2,127.35 → 2,127.55 ms (7,701.6 → 7,700.9 tokens/s).
