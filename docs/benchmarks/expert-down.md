# Routed expert down projection during prefill

[简体中文](../zh/benchmarks/expert-down.md) · [Expert prefetch](expert-prefetch.md)

## Direct rows and paired stores

Gate/up gathers token rows. Its output already follows expert order, so
the v2 down projection can address each activation row directly. This
removes one block barrier per work item and 512 bytes of shared memory
per block. For Qwen4 Q4_K, interleaving the two halves of each 16-row
weight tile lets each lane store adjacent FP32 outputs together. Flash-Next
keeps scalar stores. Both keep dynamic work distribution.

At 32,768 tokens the FP32 routed output alone still occupies 2 GiB for
Qwen4 or 3.125 GiB for Flash-Next. The change preserves external layouts,
bytes written and per-request workspace. Concurrent requests were not
measured. Keep CPU and PCIe scheduling fixed while comparing GPU kernels.

## Isolated projection · development A/B, RTX 4090 at 450 W

Compare with `a0cfd3f3` in one process using the random real-shape inputs
of `prefill_fused_iq_test`. Reuse the same grouped gate/up output. Include
counter resets and down only. Alternate order and take the median of 18
CUDA event samples per arm after four warmups. Useful FLOPs are
`2 × tokens × top_k × embedding × FF`.

| Model and down | Tokens | µs before → after | Useful TFLOP/s | Time saved |
|---|---:|---:|---:|---:|
| Qwen4 Q4_K | 8,192 | 783.2 → 774.1 | 175.5 → 177.5 | 1.16% |
| Qwen4 Q4_K | 16,384 | 1,446.2 → 1,409.9 | 190.1 → 195.0 | 2.51% |
| Qwen4 Q4_K | 24,576 | 2,232.8 → 2,165.7 | 184.7 → 190.4 | 3.01% |
| Qwen4 Q4_K | 32,767 | 2,965.5 → 2,882.5 | 185.4 → 190.7 | 2.80% |
| Flash-Next IQ4_NL | 8,192 | 1,535.8 → 1,532.8 | 174.8 → 175.1 | 0.20% |
| Flash-Next IQ4_NL | 16,384 | 2,653.2 → 2,642.9 | 202.3 → 203.1 | 0.39% |
| Flash-Next IQ4_NL | 24,576 | 3,998.2 → 3,966.5 | 201.4 → 203.0 | 0.79% |
| Flash-Next IQ4_NL | 32,767 | 5,253.1 → 5,219.8 | 204.4 → 205.7 | 0.63% |
| Flash-Next Q5_0 | 8,192 | 1,597.9 → 1,595.2 | 168.0 → 168.3 | 0.17% |
| Flash-Next Q5_0 | 16,384 | 2,720.2 → 2,683.4 | 197.4 → 200.1 | 1.35% |
| Flash-Next Q5_0 | 24,576 | 4,012.5 → 3,999.2 | 200.7 → 201.4 | 0.33% |
| Flash-Next Q5_0 | 32,767 | 5,286.8 → 5,269.9 | 203.1 → 203.7 | 0.32% |

The compiler used 249 → 252 registers per thread for Q4_K, 221 → 223 for
IQ4_NL and 223 → 225 for Q5_0, with zero local bytes. Shared memory fell
from 86,544 to 86,032 bytes per block for Qwen4 and from 98,832 to 98,320
for Flash-Next. Neither change allows a second block per SM.

### Other experiments

- Four-wide stores gave mixed results. At 4,096 tokens they added 1.7%
  for IQ4_NL and 1.9% for Q5_0. Fixed block assignments added 26.1% for
  Q4_K at 6,144 tokens.
- To estimate the value of changing the output layout, prearrange a
  shuffled buffer in token and pick order outside the timer. Direct loads
  preserved the combined residuals, normalized rows and inverse scales.
  At 32,767 tokens combine and normalization took 4,904 → 4,870 µs on
  Qwen4 and 6,725 → 6,695 µs on Flash-Next. This saves less than 1%
  before accounting for changing the producer.

### Memory traffic

Nsight Compute kernel replay at 32,767 tokens with cache and clock controls
disabled. Sum bytes and average L2 sector hit rates across two launches
for Qwen4 and four for Flash-Next. One complete projection per arm, new
kernel first. Collect counters separately from event timings.

| Down | DRAM read MiB | DRAM written MiB | L2 hit % |
|---|---:|---:|---:|
| Q4_K | 304.4 → 304.1 | 1,983.9 → 1,982.2 | 95.27 → 95.26 |
| Q5_0 | 800.3 → 800.3 | 3,083.1 → 3,193.9 | 93.69 → 93.69 |
| IQ4_NL | 699.9 → 700.3 | 3,083.6 → 3,195.5 | 94.11 → 94.10 |

L2 write sector counts changed by less than 0.01% for all formats.
Flash-Next recorded about 3.6% more DRAM writes during the profiled
launches. The fixed order and cache state limit attribution of writeback
traffic. This experiment shows no bandwidth saving.

## Engine · development A/B, RTX 4090 at 450 W

Run `qwada-bench` in A/B/B/A order with two repetitions per process.
Use the tuned config with exclusive CUDA, RAM n-grams, full pinned expert
mirrors, INT8 KV and a 32,768-token context. Disable adaptive swaps, PCIe
balancing and prefix reuse. Qwen4 used DFlash2 and 10,240 GPU expert
slots. Flash-Next used MTP and 7,233 slots. The first size in each process
includes setup on the first repetition. Rates use median prompt times
across four samples per arm.

| Model | Tokens | Prompt ms | Tokens/s | Rate change |
|---|---:|---:|---:|---:|
| Qwen4 | 2,560 | 231.55 → 232.25 | 11,055.9 → 11,022.6 | −0.30% |
| Qwen4 | 4,096 | 251.60 → 251.65 | 16,279.8 → 16,276.6 | −0.02% |
| Qwen4 | 8,250 | 499.10 → 500.00 | 16,529.8 → 16,500.0 | −0.18% |
| Qwen4 | 16,384 | 984.30 → 984.50 | 16,645.3 → 16,642.0 | −0.02% |
| Qwen4 | 24,576 | 1,490.10 → 1,490.70 | 16,492.9 → 16,486.2 | −0.04% |
| Flash-Next | 8,250 | 1,847.35 → 1,844.10 | 4,465.9 → 4,473.7 | +0.18% |
| Flash-Next | 16,384 | 2,096.90 → 2,090.25 | 7,813.4 → 7,838.3 | +0.32% |
| Flash-Next | 24,576 | 2,877.55 → 2,878.30 | 8,540.6 → 8,538.4 | −0.03% |

There was no clear single-request gain. For Flash-Next at 16,384 tokens
the first repetitions slowed by 0.53% and the second sped up by 0.41%.
No process read expert blobs from disk. Decode is an unchanged control.

| Model | ms/window | Passes/s | Tokens/s |
|---|---:|---:|---:|
| Qwen4 | 5.780 → 5.776 | 173.02 → 173.14 | 450.69 → 451.00 |
| Flash-Next | 19.583 → 19.645 | 51.06 → 50.90 | 99.16 → 98.85 |

## Validation · RTX 4090 at 450 W

Every FP32 output bit matched the previous down kernel for all three
formats at 1,024, 2,048, 4,096, 6,144, 8,192, 16,384, 24,576 and 32,767
tokens. Both maximum absolute and relative errors were zero.

The CPU and MMQ checks passed in `prefill_fused_iq_test --exclusive-cuda --no-timing`. For random aligned IQ4_XS gate/up, the table compares the
full fused layer against dequantized weights with double accumulation.
The row metric divides the largest absolute error in each row by that
row's largest absolute reference value and takes the maximum over rows.

| Down | Max absolute | Worst row | Relative RMS |
|---|---:|---:|---:|
| Q4_K | 20.47 | 3.545% | 1.461% |
| Q5_0 | 32.87 | 2.645% | 1.455% |
| IQ4_NL | 37.88 | 2.556% | 1.474% |

Removing the first token preserved every remaining output bit. With a
49,152-token context, all 1,536 greedy tokens matched across 12 prompts
per model from 4,095 to 32,767 tokens. Both Flash-Next builds went from
7,233 to 7,131 GPU expert slots. Standalone `nvcc --time` took 18.8 s
for sm_89 and 24.3 s for sm_86. Only sm_89 ran on hardware.
