# Fused QSA query projection

[简体中文](../zh/precision/qsa-projection.md) · [Qwen4](qwen4-35b-a3b.md) · [Flash-Next](qwen38-flash-next.md) · [Decode projections](qsa-decode.md)

## Execution

CUTLASS builds fuse the prompt query projection with RMS normalization
and rotary embedding for chunks of 4,095–32,768 rows. Use
`--exp qsa_cutlass=0` to select cuBLAS. The separate path also covers
other heights and weights that need more than one dequantization batch.

Weights and activations stay FP16 with FP32 accumulation. One block
computes 64 tokens by 256 columns, covering either a query head or
its gate. The gate goes to its usual offset. The query stays in registers
through normalization and rotation, then goes directly to attention.
The reduction follows the existing XOR tree. Rotation rounds the second
product before the fused multiply-add.

For a single FP32 sum, four warps per block each compute 32 × 128
values. Two asynchronous operand stages leave space for a second block
on the same multiprocessor. Where CUTLASS exposes its pipeline state,
each loop processes four panels in order. With two FP32 sums each warp
keeps twice as many accumulators per output, so the kernel keeps eight
32 × 64 warps and three stages. Only the first 64 columns rotate in
both layouts.

Flash-Next splits its 24 heads into two groups of 12 in a single launch.
The grid covers all token tiles for one group before the next in linear
block order. Each group uses 30 MiB of FP16 weights. Qwen4 keeps all
16 heads together. Each block still owns one complete query or gate.

A separate kernel computes 32 cosine and sine pairs per token across all
heads. It borrows 64 floats per token from the attention buffer. With the
compact layout, selection finishes before query projection reuses the
indexer and attention buffers. The other layout projects before selection.
Neither layout needs a larger allocation. Rotated KV still applies the
query transform after projection.

## Reduction order · development check, RTX 4090 at 450 W

CUDA 13.3, CUTLASS 4.9.0. The cuBLAS reduction can change with the full
chunk height. The fused kernel uses one FP32 sum or two alternating
sums over 32-element panels, sharing code with the GDN projections.

With layer 3 query weights and synthetic FP16 input, compare the first,
middle and last projected rows at each sampled height against the same
rows at 32,768. Qwen4 (Q8_0, 2,048 × 8,192) matched the
[GDN QKV pattern](../benchmarks/gdn-reductions.md) at all 2,697 sampled
heights. Flash-Next (Q6_K, 2,560 × 12,288) used a different reduction
at 960 of 28,674 heights. The two-sum kernel matched at both ends of
all 12 Flash-Next intervals below. Add the stride to both endpoints
for each successive interval.

| First interval | Stride | Intervals |
|---|---:|---:|
| 4,417–4,480 | 1,024 | 6 |
| 4,737–4,864 | 1,024 | 3 |
| 7,873–7,936 | 1,024 | 3 |

These are observations for this GPU and cuBLAS version. Other versions
or architectures may choose a different reduction.

## Parity and profile · development A/B, RTX 4090 at 450 W

Run `qsa_cutlass_parity --exclusive-cuda --bench`. For each model,
compare every query and gate element against cuBLAS and `q_norm_rope`
at 4,096, 4,101, 4,479, 8,191, 16,384 and 32,767 rows. Repeat after
dropping the first token and advancing the position, keeping the same
reduction. Cases include YaRN, positions starting at 200,000 and
multimodal position IDs. Maximum absolute and relative GPU differences
were zero. All guard checks passed.

A CPU double reference samples one head at the first, middle and last
rows. Flash-Next also checks one head on each side of the
group boundary at the final row. This adds samples to the relative
error check. All 12 output hashes match the single-group kernel.
The largest differences occur in rotary coordinates at long
positions because the GPU computes phase in FP32. Relative error uses
nonzero reference elements. Peak-normalized error divides the largest
absolute error by the largest reference magnitude within each case.

| Model | Max absolute, rotated / normalized / gate | Max relative | Max / peak |
|---|---:|---:|---:|
| Qwen4 | 0.0076692 / 8.4835e-06 / 8.3676e-06 | 0.043071 | 0.0022452 |
| Flash-Next | 0.007078 / 9.4763e-06 / 1.5854e-05 | 0.12614 | 0.0018917 |

Alternate cuBLAS plus normalization and the current fused kernel, discard four warmups and take
the median of 18 CUDA event samples per path. Include angle preparation,
exclude weight dequantization and count only projection FLOPs.

| Model | Rows | µs | TFLOP/s |
|---|---:|---:|---:|
| Qwen4 | 4,101 | 1,036.22 → 948.72 | 132.80 → 145.04 |
| Qwen4 | 4,479 | 1,105.94 → 988.67 | 135.89 → 152.01 |
| Qwen4 | 8,191 | 1,952.64 → 1,710.59 | 140.76 → 160.67 |
| Qwen4 | 32,767 | 7,595.49 → 6,727.17 | 144.75 → 163.44 |
| Flash-Next | 4,101 | 1,808.85 → 1,643.52 | 142.64 → 156.99 |
| Flash-Next | 4,479 | 1,924.43 → 1,799.57 | 146.43 → 156.59 |
| Flash-Next | 8,191 | 3,475.46 → 3,071.49 | 148.28 → 167.78 |
| Flash-Next | 32,767 | 13,738.50 → 12,540.86 | 150.05 → 164.38 |

Single-file `nvcc --time` totals for sm_89 and sm_86 respectively were
20.3 and 16.9 s for `qsa_cutlass.cu`, 19.2 and 19.6 s for
`gdn_cutlass.cu`. The wider warp uses 255 registers per thread on
both builds. Neither projection spilled registers. Only sm_89 ran
on hardware.

The shared GDN projection passed `gdn_chunk_parity_a3b` and
`gdn_chunk_parity` with `--exclusive-cuda` before the tile change.
All 51 Qwen4 and 49 Flash-Next CUTLASS scans matched output, state and
history. All eight GDN kernels retained identical machine instructions
after the change. At 32,767 rows the query and gate hashes matched
cuBLAS on Qwen4 (`d4d1bce56c918489`) and Flash-Next (`d6d60717898f2a6a`).

## Tile comparison · development A/B, RTX 4090 at 450 W

Compare the original three-stage fusion to wider warps with one head group on the
same layer 3 weights and synthetic inputs, including FP16 unpacking.
The medians below use 24 alternating CUDA event measurements after
eight warmups. All queries and gates matched bitwise at 11 heights per
model. Two-sum controls include Qwen4 at 8,250 and Flash-Next at 4,479.

| Model | Rows | µs | Time saved |
|---|---:|---:|---:|
| Qwen4 | 4,096 | 906.24 → 880.13 | +2.88% |
| Qwen4 | 8,191 | 1,764.86 → 1,714.56 | +2.85% |
| Qwen4 | 8,250 | 1,806.85 → 1,806.14 | +0.04% |
| Qwen4 | 16,384 | 3,490.82 → 3,394.05 | +2.77% |
| Qwen4 | 32,767 | 6,994.43 → 6,800.38 | +2.77% |
| Flash-Next | 4,096 | 1,708.54 → 1,673.66 | +2.04% |
| Flash-Next | 4,479 | 1,887.23 → 1,887.71 | -0.03% |
| Flash-Next | 8,191 | 3,423.23 → 3,351.55 | +2.09% |
| Flash-Next | 16,384 | 6,732.29 → 6,597.46 | +2.00% |
| Flash-Next | 32,767 | 13,273.50 → 12,967.42 | +2.31% |

Nsight Compute application ranges at 32,767 rows include dequantization
and angle preparation. Average six calls after six warmups with cache
and clock control disabled.

| Model | DRAM reads (MiB) | DRAM writes (MiB) | L2 read sectors (MiB) | L2 hit rate (%) |
|---|---:|---:|---:|
| Qwen4 | 152.9 → 153.0 | 1,044.4 → 1,049.2 | 20,632.4 → 20,642.4 | 99.59 → 99.59 |
| Flash-Next | 814.5 → 1,587.6 | 1,602.3 → 1,601.6 | 38,630.5 → 38,650.0 | 98.95 → 97.99 |

Qwen4's read traffic barely changed. With all heads in one group,
Flash-Next read about 773 MiB more per projection after the tile change.
The L2 sector count changed little, but more accesses missed. The FP16
weights alone occupy 60 MiB on Flash-Next and 32 MiB on Qwen4.
Neither the tile change nor grouping requires additional VRAM.

## Flash-Next head groups · development A/B, RTX 4090 at 450 W

Compare one group with two groups in the same run. Each group reads
the prompt inputs, but the smaller weight set improves L2 reuse.
Grouping just a few consecutive token tiles revisits the other half
of the weights too often. The grid covers the full prompt for each
group, without a cache reservation.

Use layer 3 weights and synthetic inputs with unpacking, normalization
and rotation included. Nsight Compute uses the same six-call method as
above. Times are separate CUDA event medians over 24 alternating runs
after eight warmups. Rows 4,479 and 9,984 use the two-sum path.

| Rows | DRAM reads (MiB) | DRAM writes (MiB) | L2 hit rate (%) | Time (µs) |
|---:|---:|---:|---:|---:|
| 4,096 | 247.4 → 112.9 | 250.2 → 248.0 | 97.34 → 98.63 | 1,680.90 → 1,682.80 |
| 4,479 | 235.3 → 113.9 | 268.8 → 266.1 | 97.66 → 98.74 | 1,924.08 → 1,931.22 |
| 8,191 | 468.4 → 156.5 | 443.4 → 440.9 | 97.56 → 99.08 | 3,375.98 → 3,369.94 |
| 9,984 | 429.9 → 172.0 | 528.6 → 525.5 | 98.15 → 99.18 | 4,121.50 → 4,135.41 |
| 16,384 | 912.1 → 243.1 | 829.5 → 827.0 | 97.67 → 99.32 | 6,526.46 → 6,509.87 |
| 32,767 | 1,642.1 → 413.8 | 1,601.6 → 1,599.0 | 97.92 → 99.44 | 12,959.10 → 12,985.30 |

At 32,767 rows the two groups cut read traffic by 74.8% and total
DRAM traffic by 37.9%. In a separate grid sweep at the same height,
one, two and four groups read 1,312, 414 and 756 MiB. Two groups on
Qwen4 raised reads from 153 to 305 MiB, so it stays on one group.
Across 14 heights per model, all query and gate values matched the
single-group kernel bitwise.

## Engine · development A/B, RTX 4090 at 450 W

Each comparison runs in A/B/B/A order with
`qwada-bench -t conv`, two repetitions per process. Use exclusive CUDA,
RAM n-grams, full pinned expert mirrors, INT8 KV, a 32,768-token
context and 16 CPU workers. Disable adaptive swaps and PCIe balancing.
Qwen4 used DFlash2 and 10,240 GPU expert slots. Flash-Next used MTP
and 7,233 slots. No prompt reused a prefix or read expert blobs from disk.

Median of four times per build. The first 8,250-token prompt in each
process includes setup. Decode generated 969 tokens on Qwen4 and
868 on Flash-Next per repetition.

### cuBLAS → original three-stage fusion

| Model | Tokens | Prompt ms | Tokens/s | Change |
|---|---:|---:|---:|---:|
| Qwen4 | 8,250 | 549.00 → 546.80 | 15,027.3 → 15,087.8 | +0.40% |
| Qwen4 | 16,384 | 951.40 → 948.80 | 17,220.9 → 17,268.1 | +0.27% |
| Qwen4 | 24,576 | 1,450.00 → 1,444.85 | 16,949.0 → 17,009.4 | +0.36% |
| Qwen4 | 31,975 | 1,920.75 → 1,914.65 | 16,647.1 → 16,700.2 | +0.32% |
| Flash-Next | 8,250 | 1,829.30 → 1,830.20 | 4,509.9 → 4,507.7 | -0.05% |
| Flash-Next | 16,384 | 2,076.65 → 2,073.45 | 7,889.6 → 7,901.8 | +0.15% |
| Flash-Next | 24,576 | 2,803.75 → 2,790.65 | 8,765.4 → 8,806.6 | +0.47% |
| Flash-Next | 32,000 | 3,651.25 → 3,639.75 | 8,764.1 → 8,791.8 | +0.32% |

| Model | ms/window | Passes/s | Tokens/s |
|---|---:|---:|---:|
| Qwen4 | 5.766 → 5.772 | 173.43 → 173.26 | 451.14 → 451.31 |
| Flash-Next | 19.793 → 19.720 | 50.52 → 50.71 | 98.11 → 98.48 |

### Original fusion → wider warps with one head group

| Model | Tokens | Prompt ms | Tokens/s | Change |
|---|---:|---:|---:|---:|
| Qwen4 | 8,250 | 549.35 → 547.85 | 15,017.7 → 15,058.9 | +0.27% |
| Qwen4 | 16,384 | 951.70 → 947.85 | 17,215.5 → 17,285.4 | +0.41% |
| Qwen4 | 24,576 | 1,445.35 → 1,443.35 | 17,003.5 → 17,027.1 | +0.14% |
| Qwen4 | 31,975 | 1,914.25 → 1,911.85 | 16,703.7 → 16,724.6 | +0.13% |
| Flash-Next | 8,250 | 1,834.30 → 1,835.50 | 4,497.6 → 4,494.7 | -0.07% |
| Flash-Next | 16,384 | 2,071.45 → 2,070.65 | 7,909.4 → 7,912.5 | +0.04% |
| Flash-Next | 24,576 | 2,787.00 → 2,778.75 | 8,818.1 → 8,844.3 | +0.30% |
| Flash-Next | 32,000 | 3,636.60 → 3,635.50 | 8,799.4 → 8,802.1 | +0.03% |

| Model | ms/window | Passes/s | Tokens/s |
|---|---:|---:|---:|
| Qwen4 | 5.763 → 5.760 | 173.51 → 173.60 | 451.82 → 451.60 |
| Flash-Next | 19.581 → 19.504 | 51.07 → 51.27 | 99.17 → 99.56 |

### Wider warps → two head groups on Flash-Next

| Model | Tokens | Prompt ms | Tokens/s | Change |
|---|---:|---:|---:|---:|
| Qwen4 | 8,250 | 547.35 → 548.85 | 15,072.6 → 15,031.4 | -0.27% |
| Qwen4 | 16,384 | 948.45 → 948.35 | 17,274.5 → 17,276.3 | +0.01% |
| Qwen4 | 24,576 | 1,444.05 → 1,443.45 | 17,018.8 → 17,025.9 | +0.04% |
| Qwen4 | 31,975 | 1,912.00 → 1,912.55 | 16,723.3 → 16,718.5 | -0.03% |
| Flash-Next | 8,250 | 1,887.00 → 1,835.60 | 4,372.0 → 4,494.4 | +2.80% |
| Flash-Next | 16,384 | 2,068.85 → 2,070.35 | 7,919.4 → 7,913.6 | -0.07% |
| Flash-Next | 24,576 | 2,787.20 → 2,781.60 | 8,817.5 → 8,835.2 | +0.20% |
| Flash-Next | 32,000 | 3,638.65 → 3,636.90 | 8,794.5 → 8,798.7 | +0.05% |

| Model | ms/window | Passes/s | Tokens/s |
|---|---:|---:|---:|
| Qwen4 | 5.754 → 5.776 | 173.80 → 173.12 | 452.72 → 450.35 |
| Flash-Next | 19.582 → 19.490 | 51.07 → 51.31 | 99.16 → 99.63 |

Compare builds only within each table. In the second and third comparisons
the timing ranges overlapped at every prompt length. Qwen4 at 8,250 uses
the unchanged two-sum path. Neither wider warps nor grouping showed a
clear single-request throughput gain. Grouping reduced DRAM traffic.
Decode code is unchanged. Concurrent requests remain untested. Track
memory bandwidth alongside tokens/s when testing concurrent slots.

Across 12 prompts per model with a 49,152-token context limit, all
1,536 greedy tokens matched the saved output of the single-group build.
Each prompt generated 64 tokens. Qwen4 retained 10,240 GPU expert
slots. Flash-Next moved from 7,233 to 7,208 and then to 7,131 as KV
grew in both builds. Neither model read expert blobs from disk during
inference.
