# Hyper-connection up projection and mixing

[简体中文](../zh/precision/hc-up-mix.md) · [Ada precision](ada.md)

## Execution

The prompt path uses `gr_up_mix` from 33 rows when the up weights fit
the BF16 workspace and the buffers meet the alignment requirements.
This kernel is independent of the [CUTLASS down projection](hc-cutlass.md).
Shorter chunks and unsupported layouts use separate projection and mixing.

A warp computes all four streams for 16 tokens and 32 hidden columns.
Reordering weight rows during the shared memory load gives each lane
eight adjacent columns. The BF16 dot products accumulate in FP32 in
increasing K order. Each lane applies the residual scales and norm
weights, then mixes streams in the same order as the separate kernel.

Attention consumes BF16 and FP16 images. The expert half can also store
FP32 rows or pack native INT8 blocks. For packing, four lanes reduce the
maximum absolute value over 32 columns using two shuffles. Each lane
writes eight codes. The first lane writes the scale and clears padding.
This avoids writing mixed values to shared memory and synchronizing
the block twice. The scale and rounding formulas are unchanged.

The vector accesses require 16-byte alignment. The packed output writer
accepts 8-byte alignment. The engine keeps its buffers aligned for the
downstream expert kernels as well. Workspace size is unchanged.

## Parity · development tests, RTX 4090 at 450 W

Run `prefill_hc_up_mix_test --exclusive-cuda`. Both shapes match the
separate BF16 projection and FP32 mix bitwise, including HC8 weights,
the low BF16 part and shifted inputs. Native activation bytes match the
separate quantizer. The output hashes match the previous fused kernel.

| Model | Mixed output at 4,099 rows | Packed output at 27,798 rows |
|---|---|---|
| Qwen4 | `6c7859ff336eae46` | `e9456eb57d092fda` |
| Flash-Next | `bacfc43a39c08f0f` | `8636d69d9aa4f58e` |

Compare 64 rows of the HC8 case with a CPU double-precision reference.
Each entry gives maximum absolute error and that error relative to the
peak reference magnitude.

| Model | FP32 mix | Dequantized native input |
|---|---:|---:|
| Qwen4 | 1.895e−7 / 1.507e−7 | 0.004917 / 0.003911 |
| Flash-Next | 2.559e−7 / 2.015e−7 | 0.004994 / 0.003932 |

Standalone `nvcc --time` for `kernels.cu` took 9.7 s for sm_89 and
8.6 s for sm_86. Neither shape spilled registers on either target.
Only sm_89 ran on hardware.

## Kernel · development A/B, RTX 4090 at 450 W

Include HC8 unpack. Alternate the previous 32 × 16 warp layout and
the 16 × 32 layout on the same inputs. Discard four warmups and take
the median of 18 CUDA event samples per arm. Each sample at these
heights averages two calls. Useful TFLOP/s counts the up product only.

| Model | Rows | Output | µs | TFLOP/s |
|---|---:|---|---:|---:|
| Qwen4 | 8,191 | Attention | 393.95 → 390.40 | 87.2 → 88.0 |
| Qwen4 | 8,191 | Packed FFN | 460.23 → 403.46 | 74.6 → 85.2 |
| Qwen4 | 8,191 | FP32 FFN | 446.38 → 438.50 | 77.0 → 78.3 |
| Qwen4 | 32,767 | Attention | 1,498.29 → 1,442.54 | 91.7 → 95.3 |
| Qwen4 | 32,767 | Packed FFN | 1,578.16 → 1,499.10 | 87.1 → 91.7 |
| Qwen4 | 32,767 | FP32 FFN | 1,595.38 → 1,602.77 | 86.1 → 85.7 |
| Flash-Next | 8,191 | Attention | 512.19 → 477.42 | 104.8 → 112.4 |
| Flash-Next | 8,191 | Packed FFN | 571.17 → 499.43 | 94.0 → 107.5 |
| Flash-Next | 8,191 | FP32 FFN | 554.22 → 534.02 | 96.9 → 100.5 |
| Flash-Next | 32,767 | Attention | 2,013.18 → 1,761.02 | 106.7 → 121.9 |
| Flash-Next | 32,767 | Packed FFN | 2,207.74 → 1,828.56 | 97.3 → 117.4 |
| Flash-Next | 32,767 | FP32 FFN | 2,174.21 → 1,990.07 | 98.8 → 107.9 |

All three output modes matched at 14 heights from 33 to 32,768 rows.
At 33–129 rows timings varied in both directions, with the largest
slowdown at 4.0%. Qwen4's FP32 expert input was nearly flat from
16,384 rows up.

### Memory and synchronization

Profile eight packed calls at 32,767 rows after six warmups with
Nsight Compute application range replay, clock and cache controls off.
Include HC8 unpack. Count 32 bytes per L2 read sector. The barrier
column is the fraction of active warp cycles stalled at barriers.

| Model | DRAM read MiB | DRAM written MiB | L2 read MiB | L2 hit % | Barrier % |
|---|---:|---:|---:|---:|---:|
| Qwen4 | 1,042.7 → 1,042.6 | 334.0 → 334.0 | 3,135.6 → 3,367.9 | 78.39 → 78.30 | 11.66 → 8.72 |
| Flash-Next | 1,303.9 → 1,303.9 | 418.2 → 418.2 | 4,562.0 → 4,827.5 | 80.48 → 80.54 | 11.41 → 9.68 |

The new layout requests more L2 read sectors. It uses the same
48 KiB of shared memory per block. Concurrent requests remain untested.

A second layout gave each lane two groups of four columns spaced 16
apart. This paired adjacent lanes' 16-byte residual reads within a
32-byte sector. L2 reads fell to 3,131.4 MiB on Qwen4 and 4,550.5 MiB
on Flash-Next. At 32,767 rows the packed path took 1,500.15 → 1,530.11 µs
and 1,847.18 → 1,886.69 µs respectively against the new layout in a
separate alternating run. The engine keeps eight adjacent columns per
lane. The lower-traffic variant is a candidate for concurrent workloads.

The standalone test's all-output timing varied on Qwen4. With the low
BF16 part enabled, an alternating check at 27,798 rows measured
1,478.54 → 1,469.41 µs on Qwen4 and 1,956.30 → 1,836.56 µs on
Flash-Next. The layer requests no low part.

## Engine · development A/B, RTX 4090 at 450 W

Run `qwada-bench -t conv` in A/B/B/A order with two repetitions per
process. Use exclusive CUDA, RAM n-grams, full pinned expert mirrors,
INT8 KV, 32,768 context, 16 workers and fixed placement. Disable
adaptive swaps, PCIe balancing and prefix reuse. Qwen4 used DFlash2
with 10,240 expert slots and Flash-Next used MTP with 7,233.
Neither read expert blobs from disk during inference.

Use median prompt time across four runs per build. The first
8,250-token prompt in each process includes setup. Decode generated
969 tokens on Qwen4 and 868 on Flash-Next per repetition.

| Model | Tokens | Prompt ms | Tokens/s | Rate change |
|---|---:|---:|---:|---:|
| Qwen4 | 8,250 | 552.30 → 552.15 | 14,937.5 → 14,941.6 | +0.03% |
| Qwen4 | 16,384 | 955.05 → 951.40 | 17,155.1 → 17,220.9 | +0.38% |
| Qwen4 | 24,576 | 1,451.20 → 1,446.05 | 16,935.0 → 16,995.3 | +0.36% |
| Qwen4 | 31,975 | 1,924.40 → 1,919.35 | 16,615.6 → 16,659.3 | +0.26% |
| Flash-Next | 8,250 | 1,830.35 → 1,843.15 | 4,507.3 → 4,476.0 | −0.69% |
| Flash-Next | 16,384 | 2,080.50 → 2,076.10 | 7,875.0 → 7,891.7 | +0.21% |
| Flash-Next | 24,576 | 2,813.75 → 2,791.00 | 8,734.3 → 8,805.4 | +0.82% |
| Flash-Next | 32,000 | 3,670.30 → 3,650.55 | 8,718.6 → 8,765.8 | +0.54% |

| Model | ms/window | Passes/s | Tokens/s |
|---|---:|---:|---:|
| Qwen4 | 5.766 → 5.759 | 173.44 → 173.64 | 451.18 → 452.30 |
| Flash-Next | 19.522 → 19.569 | 51.23 → 51.10 | 99.47 → 99.23 |

All four new times beat the fastest baseline at 24,576 tokens on
both models and at 32,000 on Flash-Next. Other prompt ranges overlap.
The two warm Flash-Next runs at 8,250 tokens had median prompt times
of 1,758.1 → 1,757.2 ms. Decode code is unchanged.

The greedy comparison uses 12 prompts per model, each with 64 generated
tokens and a 49,152-token context limit. All 768 tokens per model match
the frozen outputs from the previous build. As KV grew, Flash-Next
reduced expert slots from 7,233 to 7,208 and then 7,131 in both runs.
Qwen4 kept all 10,240 slots.
