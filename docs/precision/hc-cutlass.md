# Fused hyper-connection projections during prefill

[简体中文](../zh/precision/hc-cutlass.md) · [Quality method](quality.md)

## Selection

CUTLASS builds fuse the down and injection projections and the down
activation by default on eligible chunks. Use `--exp hc_cutlass=0` to opt out.
The engine counts the actual rows in a prompt chunk. The last token
can run in decode.

| Model | Rows | Input width | Down + injection | Tile |
|---|---:|---:|---:|---:|
| Qwen4 | 14,337–32,768 | 8,192 | 256 + 4 | 64 × 88 |
| Flash-Next | 4,096–32,768 | 10,240 | 320 + 4 | 64 × 112 |

Qwen4 retains [tiled normalization](qwen4-35b-a3b.md) on medium
chunks. A pending residual update can still need expert data in the
activation buffer. Both models retain separate products if the injection
matrix needs unpacking or down weights cannot be expanded in one piece.

## Computation

The weight iterator places four injection columns after the down columns.
Each block shares the same input tile across its columns. Three blocks
cover a group of 64 rows. The last block computes both projections.
No weight concatenation, extra per-request allocation or cross-stream
coordination is needed. Compressed down weights expand once via the
existing HC8 path. The [up projection and mix](hc-up-mix.md) and residual updates are independent of this selection.

Each warp handles 16 rows. Qwen4 stages 96 columns in shared memory
and multiplies 88. Five paired loads supply 80 columns and one smaller
load supplies the last eight. Three blocks now compute 264 columns for
260 outputs. Flash-Next uses 112 columns per block throughout.

Both paths multiply BF16 inputs with FP32 accumulation. CUTLASS uses a
fixed reduction order across heights. cuBLAS can partition the dot product
differently, so results can change. The kernel writes FP32 injection and
BF16 `SiLU(down / 4)` directly. At 32,768 rows it avoids a write and read
of 32 MiB on Qwen4 or 40 MiB on Flash-Next each time. Other paths still
need the original scratch allocation.

## Parity · development tests, RTX 4090 at 450 W

`hc_cutlass_parity --exclusive-cuda --bench` exercises BF16 and HC8 down
weights at 255, 256, 8,191, 8,192, 16,384, 16,385, 24,576 and 32,767
rows. Check every output against the existing GPU path and all columns
of four rows per case against CPU double accumulation and unrounded
SiLU. The table reports maximum absolute error and maximum over rows
of the largest error divided by the largest absolute reference in that row.

| Model | Reference | SiLU absolute / relative | Injection absolute / relative |
|---|---|---:|---:|
| Qwen4 | GPU | 0.001953 / 0.746% | 1.741e−5 / 0.00152% |
| Qwen4 | CPU | 0.000485 / 0.313% | 4.888e−6 / 0.00040% |
| Flash-Next | GPU | 0.001953 / 0.775% | 3.243e−5 / 0.00355% |
| Flash-Next | CPU | 0.000952 / 0.361% | 2.331e−5 / 0.00127% |

All 32 cases preserved the guard rows. Dropping the first token kept
both remaining outputs bitwise identical. The tiled HC pair test passed.
The fused output hashes match the 96-column Qwen4 build on both models,
`537a907596722e01` for Qwen4 and `274200132d3cb313` for Flash-Next.
Standalone `nvcc --time` took 16.4 s for sm_89 and 16.6 s for sm_86.
Neither target spilled registers. Only sm_89 ran on hardware.

## Isolated projection pair · development A/B, RTX 4090 at 450 W

The following fusion comparison uses the 96-column Qwen4 tile.
Include HC8 unpack, both products and activation. Alternate order for
18 CUDA event samples per arm after four warmups. Report median time
and useful TFLOP/s from `2 × rows × width × (rank + 4)`. At 8,191 rows
Qwen4 compares against tiled cuBLASLt with inputs already normalized.
This is a kernel test outside the engine's fusion range.

| Model | Rows | µs original → fused | Useful TFLOP/s |
|---|---:|---:|---:|
| Qwen4 | 8,191 | 357.28 → 285.09 | 97.66 → 122.39 |
| Qwen4 | 16,384 | 814.59 → 505.86 | 85.68 → 137.97 |
| Qwen4 | 24,576 | 1,186.30 → 747.01 | 88.25 → 140.15 |
| Qwen4 | 32,767 | 1,549.18 → 981.50 | 90.10 → 142.21 |
| Flash-Next | 8,191 | 565.25 → 368.51 | 96.16 → 147.49 |
| Flash-Next | 16,384 | 1,115.49 → 698.43 | 97.46 → 155.66 |
| Flash-Next | 24,576 | 1,681.78 → 1,030.64 | 96.97 → 158.23 |
| Flash-Next | 32,767 | 2,211.66 → 1,378.30 | 98.31 → 157.75 |

### Memory traffic

Use Nsight Compute application range replay after six warmups, with
cache and clock controls disabled. Average eight consecutive projection
pairs at 32,767 rows over the same buffers. Include unpack, activation
and any library reduction kernels. L2 reads count 32 bytes per read
sector. L2 hit rate covers all sectors.

| Model | DRAM read MiB | DRAM written MiB | L2 read MiB | L2 hit % |
|---|---:|---:|---:|---:|
| Qwen4 | 1,125.4 → 516.4 | 115.1 → 18.6 | 3,696.2 → 3,842.4 | 70.54 → 93.31 |
| Flash-Next | 1,529.2 → 647.9 | 264.8 → 24.6 | 5,699.6 → 5,283.6 | 74.42 → 87.85 |

DRAM reads fell 54% and 58% respectively. Qwen4 requested 4% more
L2 read sectors. These isolated measurements do not account for
competition for L2 from other requests.

## Engine · development A/B, RTX 4090 at 450 W

Compare `hc_cutlass=0` and `hc_cutlass=1` with the 96-column Qwen4
tile. Run `qwada-bench -t conv`
in A/B/B/A order, two repetitions per process, with exclusive CUDA,
RAM n-grams, full pinned expert mirrors, INT8 KV, 32,768 context and
16 workers. Disable adaptive swaps, PCIe balancing and prefix reuse.
Qwen4 used DFlash2 with 10,240 GPU expert slots. Flash-Next used MTP
with 7,233. No process read expert blobs from disk.

Rates use the median of four prompt times per arm. The first 8,250-token
run in each process includes setup. The Qwen4 row at this length is a
control. Every fused time beat every baseline time on both models at
24,576 tokens and above. Concurrent requests have not been measured.

| Model | Tokens | Prompt ms | Tokens/s | Rate change |
|---|---:|---:|---:|---:|
| Qwen4 | 8,250 | 552.55 → 553.30 | 14,930.8 → 14,910.5 | −0.14% |
| Qwen4 | 16,384 | 985.10 → 960.85 | 16,631.8 → 17,051.6 | +2.52% |
| Qwen4 | 24,576 | 1,489.30 → 1,463.50 | 16,501.7 → 16,792.6 | +1.76% |
| Qwen4 | 31,975 | 1,974.85 → 1,938.60 | 16,191.1 → 16,493.9 | +1.87% |
| Flash-Next | 8,250 | 1,842.20 → 1,832.55 | 4,478.3 → 4,501.9 | +0.53% |
| Flash-Next | 16,384 | 2,091.55 → 2,078.95 | 7,833.4 → 7,880.9 | +0.61% |
| Flash-Next | 24,576 | 2,876.00 → 2,824.15 | 8,545.2 → 8,702.1 | +1.84% |
| Flash-Next | 32,000 | 3,756.25 → 3,689.20 | 8,519.1 → 8,674.0 | +1.82% |

Decode is unchanged. All runs generated 969 tokens on Qwen4 and
868 on Flash-Next per repetition.

| Model | ms/window | Passes/s | Tokens/s |
|---|---:|---:|---:|
| Qwen4 | 5.761 → 5.763 | 173.59 → 173.53 | 452.18 → 452.01 |
| Flash-Next | 19.741 → 19.694 | 50.66 → 50.78 | 98.37 → 98.60 |

## Qwen4 tile width · development A/B, RTX 4090 at 450 W

Compare the two fused paths using the same event timing method. The
88-column tile reduced time at all 26 heights tested from 14,337 to
32,768 rows. The median reduction was 4.2%. The 128-row tile was
faster at some heights but lost up to 4.7% at others. All BF16 and
FP32 outputs matched bitwise, including 37 Flash-Next control heights.

| Rows | µs at 96 → 88 columns | Useful TFLOP/s |
|---:|---:|---:|
| 14,337 | 508.42 → 493.36 | 120.12 → 123.79 |
| 16,384 | 518.14 → 510.90 | 134.70 → 136.61 |
| 24,576 | 765.86 → 733.94 | 136.70 → 142.64 |
| 31,975 | 976.61 → 932.35 | 139.47 → 146.09 |
| 32,768 | 979.97 → 936.21 | 142.44 → 149.10 |

Using the same Nsight Compute range at 32,767 rows, L2 reads held at
3,842.4 → 3,842.3 MiB. The L2 hit rate fell from 93.32% to 86.75%.
DRAM reads were 516.3 → 514.1 MiB and writes were 18.6 → 16.2 MiB.
The tile reduces matrix arithmetic by 8.33% while staging the same
number of columns. The K tile changes from 32 to 64 and the pipeline
from four stages to three. Shared memory grows from 40 to 60 KiB per
block, which can limit simultaneous blocks. Concurrent requests remain
untested.

Repeat the engine test above on Qwen4 with fusion enabled in both
builds. The 8,250-token control includes startup. All four prompt
lengths had overlapping timings. The isolated improvement did not
produce a clear single-request throughput gain.

| Tokens | Prompt ms | Tokens/s | Rate change |
|---:|---:|---:|---:|
| 8,250 | 552.00 → 558.30 | 14,945.7 → 14,777.0 | −1.13% |
| 16,384 | 957.10 → 954.80 | 17,118.4 → 17,159.6 | +0.24% |
| 24,576 | 1,452.60 → 1,451.55 | 16,918.6 → 16,930.9 | +0.07% |
| 31,975 | 1,926.85 → 1,926.70 | 16,594.4 → 16,595.7 | +0.01% |

Decode was 5.762 → 5.765 ms/window, 173.56 → 173.47 passes/s
and 452.10 → 451.86 tokens/s, with 969 tokens per repetition.

Greedy decoding matched all 768 tokens per model across 12 prompts
of 64 generated tokens each. Use a 49,152-token context with the same
fixed placement policy. Both Flash-Next builds reduced expert slots
from 7,233 to 7,208 and then 7,131 as KV grew. Qwen4 kept 10,240 slots.
Neither model read expert blobs from disk during inference.

## BF16 comparison · development A/B, RTX 4090 at 450 W

Run `qwada-bench --quality 100 --quality-t 3` against the
[BF16 references](quality.md#the-bf16-reference) with INT8 KV, spec 5,
full pinned mirrors and the same fixed expert placement. The reference
uses 256 prefill rows. A diagnostic build lowered the selection threshold
to 255 so the test could exercise the new kernel. The first layer logged
the requested dispatch in all 100 chunks in each arm. This evaluates
arithmetic with short inputs. Production keeps the existing short path.

Score 25,500 positions per model. Resample whole pairs of chunks 10,000
times for 95% intervals. Agreement is against the BF16 top prediction.

| Model | Metric | Original | Fused | Change [95% interval] |
|---|---|---:|---:|---:|
| Qwen4 | Perplexity | 7.58466 | 7.58374 | −0.012% [−0.327%, +0.320%] |
| Qwen4 | Mean KLD | 0.063657 | 0.063274 | −0.000383 [−0.001438, +0.000657] |
| Qwen4 | Agreement | 89.996% | 89.945% | −0.051 pp [−0.337, +0.227] |
| Flash-Next | Perplexity | 3.22744 | 3.23108 | +0.113% [−0.129%, +0.358%] |
| Flash-Next | Mean KLD | 0.081578 | 0.081710 | +0.000131 [−0.000866, +0.001121] |
| Flash-Next | Agreement | 90.490% | 90.380% | −0.110 pp [−0.302, +0.086] |

All intervals include zero. The Flash-Next point estimates all moved
slightly in the unfavorable direction. The most likely token changed
on 1,458 positions for Qwen4 and 909 for Flash-Next between the two
engine paths. BF16 reference perplexities were 7.52568 and 3.27327.

## Long prompts · development A/B, RTX 4090 at 450 W

For each model, take disjoint passages from WikiText-2 training text
and score the next 96 tokens using three-token decode windows. Use the
same tokens for each pair. A diagnostic build counted the fused calls
in each candidate prompt. Qwen4 used 80 and Flash-Next used 96.
The BF16 bases cover short inputs only. Here perplexity and accuracy
compare predictions with text. Mean KL compares the original engine
distribution with the fused engine distribution. Resample complete
passage pairs 10,000 times for the intervals.

- Qwen4 used five prompts each at 16,384, 24,576 and 31,975 tokens.
  Perplexity was 6.51313 → 6.48992, −0.356% [−0.869%, +0.186%].
  Accuracy was 57.778% → 58.056%, +0.278 pp [−0.347, +0.972].
  Mean KL was 0.010645 nats. Top predictions changed at 69 of 1,440
  positions.
- Flash-Next used three prompts each at 8,250, 16,384, 24,576 and
  31,975 tokens. Perplexity was 5.37167 → 5.33243, −0.731%
  [−1.664%, +0.134%]. Accuracy was 62.674% → 62.413%, −0.260 pp
  [−0.868, +0.347]. Mean KL was 0.006548 nats. Top predictions
  changed at 34 of 1,152 positions.

Neither test establishes equivalence. The default accepts the measured
rounding differences for faster prefill. The long-prompt sample is limited.
