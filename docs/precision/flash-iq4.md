# Flash-Next IQ4_XS routing and expert projections

[简体中文](../zh/precision/flash-iq4.md) · [Flash-Next IQ3_XXS](flash-iq3.md) · [Qwen4 IQ4_XS](routed-gate-up.md) · [Single-token down](flash-down.md)

The Flash-Next pack uses IQ4_XS for both gate and up in 17 of 48
layers. The 2,560 × 640 projection uses the custom CUDA routing
kernel `dm_glue_gu_kernel`. Its integer dot products use `DP4A`
with Q8_1 activations, followed by floating-point accumulation.
The Qwen4 fused projection and mixed-format layers use separate paths.

Matching IQ4_XS projections share the [IQ3_XXS routing and input
staging policy](flash-iq3.md). For one token with up to 32 routes,
one warp compacts the resident experts in routing order. For four
through eight tokens with aligned inputs, the general kernel copies
the inputs to shared memory while building the plan. The extra
22.5 KiB buffer is present even when the general kernel uses direct
loads. The single-token specialization omits it. Persistent VRAM
and expert storage are unchanged.

The row-pair loop limits the number of decoded weights held in
registers. When seven or eight tokens select the same expert, the
kernel now applies each pair of weights to all of them in one pass.
The previous limit was six entries per pass. Every token keeps its
own accumulators, the same scale products, the same fused multiply-add
order and the same warp reduction. The CPU and peer paths are unchanged.

For a single token with at most 32 routes, one block now computes
32 hidden units of a resident expert. Each warp pairs the gate and
up rows of the same unit. The warps write their sums to shared
memory, then the first warp applies SwiGLU and packs the result
directly into a Q8_1 block for the down projection. This removes one
launch and the global gate and up intermediates. The scratch layout
and the CPU publication block are unchanged. Other windows still use
the separate activation kernel.

## Parity

Run `native_grouped_parity --exclusive-cuda --glue-iq4`. The test
compares packed activation bytes for widths one through eight
against the unfused GPU reference and checks raw gate and up floats
for widths two through eight. It rotates token positions and tests
word-aligned offsets, repeated and invalid IDs, an empty GPU plan
and the 32 and 33 route boundary.

The packed hash was `8432f073b45ead75` before and after fusion.
Maximum absolute error and maximum absolute error divided by the
largest reference magnitude were zero for the packed values against
both the GPU and scalar CPU references. The CPU calculation uses
double accumulation before SwiGLU and Q8_1 packing. Raw projections
matched the GPU reference exactly. Against the CPU reference their
errors were 4.769757e−6 and 1.246853e−7 respectively.

The `native_grouped_parity --exclusive-cuda --glue` sweep passed
all 185 cases, including a nine-token group that needs a second
pass for one token. The complete grouped suite and
`dec_moe_parity --kq --exclusive-cuda` passed. Compute Sanitizer
reported no memory errors, synchronization errors or races.

## Routing and row-pair measurements before fusion

Development A/B against `4868afe6` on an RTX 4090 at 450 W.
All 48 layers use distinct weight addresses. Three resident experts
repeat across the window, four are unique to each token and three
routes per token are off the GPU. The graph timed only the routing
and gate/up nodes, without the publication block. Times average
two run medians per build in A/B/B/A order, with 20 warm-ups and
40 timed graphs per width. Bandwidth counts 1,740,800 bytes per
distinct resident expert.

| Tokens | GPU experts | Baseline µs | Revised µs | Time change | Baseline GB/s | Revised GB/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7 | 15.488 | 14.706 | −5.05% | 786.8 | 828.6 |
| 2 | 11 | 22.503 | 21.940 | −2.50% | 850.9 | 872.8 |
| 3 | 15 | 29.472 | 28.598 | −2.97% | 886.0 | 913.1 |
| 4 | 19 | 38.763 | 36.170 | −6.69% | 853.3 | 914.4 |
| 5 | 23 | 46.655 | 43.323 | −7.14% | 858.2 | 924.2 |
| 6 | 27 | 54.323 | 50.304 | −7.40% | 865.2 | 934.4 |
| 7 | 31 | 62.773 | 57.600 | −8.24% | 859.7 | 936.9 |
| 8 | 35 | 70.120 | 64.198 | −8.45% | 868.9 | 949.1 |

At eight tokens, cold Nsight Compute captures showed 19.71 → 17.08
million warp instructions and 2.62 → 2.12 million L2 read sectors.
DRAM reads were 61.030 → 61.021 MB and DRAM throughput rose from
75.83% to 86.59% of peak. Long scoreboard stalls increased from
42.37% to 73.56%. The one-token path used 62 registers per thread
and 8,752 bytes of static shared memory per block. The general path
used 93 registers and 32,864 bytes, compared with 126 registers and
9,824 bytes for the baseline. The sm_86 build had the same register
counts without spills. Only sm_89 was run. Parallel `nvcc --time`
totals for `dec_moe.cu` were 285.78 s (sm_89) and 292.51 s (sm_86).

## Live verification before fusion

Development comparison with `4868afe6` on the RTX 4090 at 450 W.
The runs used `--exclusive-cuda`, `--ple-io ram`, INT8 KV, the
56.24 GiB pinned expert mirror and 16 workers. Both started with
7,233 GPU expert slots. Adaptive swaps, PCIe balancing and suffix
drafting were off.

The Nsight Systems MTP traces covered ten short greedy requests
and six seeded requests. All 339 generated tokens matched. Of the
5,508 IQ4_XS calls, 4,212 preceded Q5_0 down projections and 1,296
preceded IQ4_NL. Both builds launched 224 work blocks plus one
publication block. The GPU interval runs from the preceding
hyper-connection's end to the start of the expert merge, including
overlap with the shared expert. The full interval extends through
the merge and includes waiting for the CPU. Times are medians.

| Tokens | Calls | Kernel µs | GPU interval µs | Full interval µs |
|---:|---:|---:|---:|---:|
| 1 | 3,655 | 15.232 → 13.216 | 27.488 → 24.960 | 385.371 → 374.395 |
| 2 | 918 | 24.304 → 18.143 | 39.359 → 32.912 | 574.232 → 566.888 |
| 3 | 221 | 25.696 → 19.712 | 41.919 → 36.223 | 984.594 → 964.178 |
| 8 | 714 | 32.608 → 30.431 | 55.407 → 53.295 | 1,963.412 → 1,875.238 |

Weighting each width's medians by call count gives 19.416 → 16.529 µs
for the kernel (−14.87%) and 33.665 → 30.410 µs for the GPU interval
(−9.67%). The same GPU interval changed by less than 0.2% for each
of the IQ3_XXS and IQ2_S controls. Full intervals fell by 3.22% for
IQ4_XS and by 3.58% and 3.76% for those controls. The change in time
spent waiting for the CPU cannot be attributed to this kernel.

Twelve greedy prompts of 4,095 to 32,767 tokens produced 64 tokens
each with a 49,152-token cap. All 768 MTP tokens and all 768 DFlash2
tokens matched the saved IDs from the baseline build. Slot counts
also matched as KV grew (MTP 7,233 → 7,208 → 7,131 and DFlash2
7,233 → 7,210 → 7,139). Neither build read expert blobs from disk.
DFlash2 draft counts differed on nine prompts, so the comparison
uses only output IDs.

## Throughput before fusion

Development `qwada-bench` against `4868afe6` on the RTX 4090 at 450 W.
Both modes used the same placement settings as the traces, a 32,768-token
cap, seed 47 and two repetitions per process. Each column shows the
median of four samples per build from an A/B/B/A process sequence.

| Mode | Workload | Verify ms | ms/window | Tokens/window | Passes/s | Tokens/s | Rate change |
|---|---|---:|---:|---:|---:|---:|---:|
| MTP | conv | 18.139 → 18.243 | 19.382 → 19.427 | 1.962 | 51.59 → 51.48 | 100.19 → 99.97 | −0.22% |
| MTP | prose | 18.917 → 18.823 | 19.975 → 19.835 | 1.894 | 50.06 → 50.42 | 94.35 → 95.02 | +0.71% |
| Plain | conv | 11.910 → 11.903 | 12.486 → 12.492 | 1.000 | 80.09 → 80.05 | 80.09 → 80.05 | −0.05% |

All MTP samples used 447 windows with 87.09% acceptance for conversation
and 633 with 84.81% for prose. Plain decode used 868 windows. Sample
ranges overlap in each case. The shorter GPU interval did not produce
a consistent single-request throughput gain. Fresh 16,384-token prefill
took 2,127.85 → 2,129.20 ms (7,699.8 → 7,694.9 tokens/s).

## Single-token SwiGLU fusion

Development A/B on the RTX 4090 at 450 W against the routing and
row-pair changes above. Run
`native_grouped_parity --exclusive-cuda --glue-iq4 --bench`.
The same 48-layer graph now includes SwiGLU and Q8_1 packing in
both builds. It excludes the down projection. For one token the
router selects ten experts and the table varies how many are
resident. Times average two run medians per build in A/B/B/A order
with 20 warm-ups and 40 timed graphs each.

| GPU experts | Separate µs | Fused µs | Time change | Separate GB/s | Fused GB/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 5.364 | 8.139 | +51.72% | 324.5 | 213.9 |
| 2 | 7.478 | 8.768 | +17.26% | 465.6 | 397.1 |
| 3 | 9.824 | 9.472 | −3.58% | 531.6 | 551.4 |
| 4 | 10.816 | 10.517 | −2.76% | 643.8 | 662.1 |
| 5 | 12.544 | 11.819 | −5.78% | 693.9 | 736.4 |
| 6 | 14.550 | 13.225 | −9.10% | 717.9 | 789.8 |
| 7 | 15.680 | 14.986 | −4.42% | 777.1 | 813.1 |
| 8 | 17.447 | 16.491 | −5.48% | 798.2 | 844.5 |
| 9 | 19.285 | 18.089 | −6.20% | 812.4 | 866.1 |
| 10 | 20.587 | 19.733 | −4.14% | 845.6 | 882.2 |

Fusion reduces independent work from 80 to 20 tiles per resident
expert. One and two hits take longer because so few blocks are
available. The host knows the route count at graph capture, but the
device determines residency during replay. Dispatch therefore does
not switch kernels by hit count. At two through eight tokens, the
unchanged two-launch path varied by at most 0.17%.

With seven resident experts, cold Nsight Compute captures showed
3.17 → 2.75 million warp instructions across the stage, with DRAM
reads of 12.280 → 12.242 MB. The fused kernel used 61 registers
per thread and 8,496 bytes of static shared memory per block.
The sm_86 build used 61 registers without spills. Only sm_89 was run.
The `nvcc --time` totals for `dec_moe.cu` were 301.34 s (sm_89)
and 282.10 s (sm_86).

### Live single-token calls

Development MTP traces on the RTX 4090 at 450 W with the placement,
requests and power limit above. The baseline used the same IQ4_XS
routing and row-pair loop with a separate packing launch. All 339
output IDs matched. Fusion removed one launch on each of 3,655
single-token calls. The grid used 200 work blocks plus the publication
block, down from 224 plus one.

| One-token interval, µs | Separate median | Fused median | Separate p95 | Fused p95 |
|---|---:|---:|---:|---:|
| Projection start to down projection start | 15.327 | 13.120 | 21.312 | 19.616 |
| Routed down projection | 6.688 | 7.552 | 11.488 | 12.288 |
| GPU interval before merge | 24.960 | 23.519 | 35.529 | 34.665 |
| Full interval through merge | 374.395 | 375.642 | 614.119 | 611.457 |

Projection and packing together took 14.40% less time at the median.
Part of this gain was lost in the unchanged down kernel. Its
median increased from 6.592 to 7.296 µs for Q5_0 and from 6.880
to 7.712 µs for IQ4_NL. In the same traces the down median after
IQ3_XXS stayed at 7.775 µs across 6,020 calls. The shared expert
finished before routed down began in every single-token IQ4_XS
call. These traces do not isolate the cause of the slowdown.

The GPU interval was shorter in 85.66% of calls paired in execution
order and its median fell 5.77%. The full interval includes CPU
waits. It was shorter in only 49.90% of pairs.

The same twelve long prompts on the RTX 4090 at 450 W yielded
identical greedy output with and without fusion, including after
KV growth displaced experts. All 768 tokens matched in each of
MTP and DFlash2. DFlash2 draft counts differed on six prompts.
Slot counts matched and there were no expert blob reads from disk.

### Single-request throughput

Development `qwada-bench` on the RTX 4090 at 450 W comparing
separate packing with fusion. The settings, seed and A/B/B/A
sequence match the throughput test above. Each median includes all
four samples per build.

| Mode | Workload | Verify ms | ms/window | Tokens/window | Passes/s | Tokens/s | Rate change |
|---|---|---:|---:|---:|---:|---:|---:|
| MTP | conv | 18.138 → 18.167 | 19.465 → 19.309 | 1.962 | 51.38 → 51.79 | 99.76 → 100.57 | +0.81% |
| MTP | prose | 18.786 → 18.768 | 19.794 → 19.764 | 1.894 | 50.52 → 50.60 | 95.21 → 95.36 | +0.15% |
| Plain | conv | 12.092 → 12.021 | 12.824 → 12.686 | 1.000 | 78.03 → 78.83 | 78.03 → 78.83 | +1.02% |

Plain decode used 868 windows per sample. The slowest verification
windows were 453 ms with separate packing and 144 ms with fusion.
The ranges overlapped (68.83–80.12 and 77.58–80.35 tokens/s).

MTP conversation used 447 windows with 87.09% acceptance and prose
used 633 with 84.81% in every sample. The two builds' ranges also
overlapped on both MTP workloads. Fresh 16,384-token prefill took
2,130.20 → 2,130.40 ms (7,691.3 → 7,690.6 tokens/s). The shorter
GPU interval did not establish a reliable single-request speedup.
