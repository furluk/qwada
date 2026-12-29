# Shared expert gate and up projections in verification

[简体中文](../zh/precision/shared-gate-up.md) · [Down projection](shared-down.md) · [Routed expert](routed-gate-up.md) · [Ada validation](ada.md)

For eligible windows in exact mode, the verifier projects the shared
expert's gate and up matrices in one grid. The two-row kernel handles five to eight tokens for Qwen4
Q8_0 (2,048 inputs and 512 outputs per matrix) and two to eight tokens for
Flash-Next Q6_K (2,560 inputs and 640 outputs). Shorter multi-token Q8_0
windows keep their existing stream layout. The verifier forks a second stream only
when it will launch an independent up projection. Other shapes, mixed
formats, single-token windows and alternative reductions keep their dispatch.

Each block handles two rows of the same matrix. Four warps read the
Q8_1 activations once for both rows, exchange packed FP32 partial sums
and finish one row per warp using the [shared reduction](shared-down.md).
The grid's second dimension picks the matrix. The paired kernel keeps the
original integer dot products, FP32 accumulation order, and separate
FP32 gate and up outputs. SwiGLU and output quantization are unchanged.
No additional workspace or persistent memory is needed.

## Parity and timing · RTX 4090 at 450 W, development A/B

Run `shared_gate_up_parity --exclusive-cuda --bench`. For each format and
window width, compare two random matrices against independent multi-column
and single-column calls, and a CPU reference using dequantized weights
and a double-precision dot product. Check repeated and distinct tokens,
column order, output guards and the dispatch decision. The maximum relative
CPU error uses a denominator floor of 1e-30.

| Format | Max absolute / relative vs GPU | Max absolute vs CPU | Max relative vs CPU |
|---|---:|---:|---:|
| Q8_0 | 0 | 1.020e-05 | 2.473e-03 |
| Q6_K | 0 | 2.763e-04 | 1.379e-03 |

`dflash2_parity --exclusive-cuda` still matches all seven Q4_K draft hashes.
Compute Sanitizer found no invalid memory accesses, initialization errors,
synchronization errors or races in focused eight-token runs of both
specializations. The retained sm_86 and sm_89 kernels use 48–86 registers per
thread without spills. Only sm_89 ran on hardware. At both model shapes,
`hc_fused_parity --exclusive-cuda --check-only` found no differences
between the shared expert with paired projections and the two-stream path.

The development A/B replays a CUDA graph with 64 separate copies of a weight pair
(Q8_0 uses 136 MiB and Q6_K uses 164.0625 MiB). Compare the old paired launch
and the old independent kernels on two streams with the new pair. The
two-stream case includes a fork and join for each pair. Alternate A/B
and B/A, discard two samples and take the median of 24 samples, then
the median of three runs per layout. The checked-in benchmark times only
the selected paired kernel. Times are µs per pair. Savings
are relative to the path used by the tested verifier at `1ddd2370`,
the paired launch on Qwen4 and two streams on Flash-Next.
The Qwen4 rows for two to four tokens and their counters below show the
experiment only. These widths keep the old pair in the engine.

| Input | Tokens | Old pair | Two streams | New pair | Time saved |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 2 | 3.584 | 4.288 | 3.399 | 5.2% |
| 2,048 | 3 | 3.467 | 4.160 | 3.440 | 0.8% |
| 2,048 | 4 | 3.528 | 3.991 | 3.484 | 1.2% |
| 2,048 | 5 | 3.696 | 4.032 | 3.536 | 4.3% |
| 2,048 | 6 | 3.824 | 4.400 | 3.552 | 7.1% |
| 2,048 | 7 | 3.983 | 4.448 | 3.648 | 8.4% |
| 2,048 | 8 | 4.220 | 4.558 | 3.648 | 13.6% |
| 2,560 | 2 | 4.299 | 4.781 | 4.016 | 16.0% |
| 2,560 | 3 | 4.520 | 4.864 | 4.112 | 15.5% |
| 2,560 | 4 | 4.779 | 5.233 | 4.197 | 19.8% |
| 2,560 | 5 | 5.302 | 5.584 | 4.318 | 22.7% |
| 2,560 | 6 | 5.787 | 5.783 | 4.408 | 23.8% |
| 2,560 | 7 | 5.707 | 6.479 | 4.640 | 28.4% |
| 2,560 | 8 | 6.656 | 6.958 | 4.704 | 32.4% |

Nsight Compute application range replay after a warm sweep, with clock
and cache controls disabled. Each value is the mean per pair over 64
pairs. L2 reads count requested 32-byte sectors. The sweep reuses output
storage, so stores retained in L2 may never reach DRAM.

| Input | Tokens | DRAM reads (KiB) | DRAM writes (KiB) | L2 reads (KiB) | Warp instructions |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 2 | 2,176 → 2,177 | 9 → 8 | 2,760 → 2,763 | 632,832 → 364,544 |
| 2,048 | 3 | 2,178 → 2,176 | 8 → 8 | 3,047 → 3,048 | 798,720 → 453,632 |
| 2,048 | 8 | 2,176 → 2,176 | 8 → 8 | 4,490 → 4,615 | 1,425,408 → 770,048 |
| 2,560 | 2 | 2,626 → 2,627 | 8 → 8 | 4,102 → 3,362 | 1,519,360 → 1,056,000 |
| 2,560 | 3 | 2,626 → 2,630 | 8 → 9 | 4,828 → 3,723 | 1,742,080 → 1,281,280 |
| 2,560 | 8 | 2,626 → 2,625 | 9 → 9 | 8,422 → 5,525 | 3,104,000 → 2,081,280 |

Across the profiled widths, Qwen4 executes 42–46% fewer warp instructions
and Flash-Next executes 26–33% fewer. At eight tokens, Qwen4 reads
more from L2 (+2.8%) and Flash-Next reads less (−34.4%). DRAM reads change by
less than 0.2% in all six comparisons.

## Engine · RTX 4090 at 450 W, development A/B

Use `qwada-bench` on both UD-IQ4_XS models to compare `1ddd2370`
with the paired kernel. Use exclusive CUDA, RAM n-grams, full pinned mirrors,
INT8 KV, 16 workers, seed 47 and a 32,768-token context. Disable suffix
drafting, adaptive swaps and PCIe balancing. Qwen4 has 10,240 GPU expert
slots and Flash-Next 7,233 during decode. Prefill can borrow slots.
No expert blobs were read from disk during inference.

Use A/B/B/A with two repetitions per process and no warmup. Each entry
shows medians of four observations per build, baseline first. For the
baseline, divide the summed verification intervals by the sum of all
three intervals in the draft log. Eligible windows are those where the
new kernel would run. The last two columns show median per-window time.
The final interval includes commit and drafting.

| Model | Fixture | Verification share | Eligible windows | Verify (ms) | Commit and draft (ms) |
|---|---|---:|---:|---:|---:|
| Qwen4 DFlash2 | conv | 87.8% | 26.7% | 4.757 | 0.689 |
| Qwen4 DFlash2 | struct | 90.3% | 98.4% | 6.915 | 0.726 |
| Qwen4 DFlash2 | prose | 87.2% | 11.7% | 4.512 | 0.683 |
| Flash-Next MTP | conv | 97.4% | 64.4% | 16.945 | 0.483 |
| Flash-Next MTP | prose | 97.5% | 62.6% | 17.447 | 0.482 |

DFlash2 uses measured costs when choosing its window lengths. Identical
outputs can therefore have different window counts. For each request, `mix_verify_ms` weights the median verification time at
each width by its fraction of windows. The change column uses tokens/s.

| Model | Fixture | Verification (ms) | Tokens/window | Passes/s | Tokens/s | Change |
|---|---|---:|---:|---:|---:|---:|
| Qwen4 DFlash2 | conv | 5.010 → 5.004 | 2.607 → 2.610 | 174.85 → 175.47 | 454.85 → 456.46 | +0.36% |
| Qwen4 DFlash2 | struct | 6.839 → 6.831 | 7.498 → 7.510 | 131.86 → 132.07 | 989.21 → 992.01 | +0.28% |
| Qwen4 DFlash2 | prose | 4.553 → 4.560 | 1.893 → 1.893 | 190.95 → 190.59 | 359.66 → 359.00 | -0.18% |
| Flash-Next MTP | conv | 18.560 → 18.547 | 1.962 → 1.962 | 50.08 → 50.68 | 97.25 → 98.41 | +1.19% |
| Flash-Next MTP | prose | 19.348 → 19.167 | 1.894 → 1.894 | 49.18 → 49.46 | 92.68 → 93.21 | +0.57% |

Initially using the new Qwen4 kernel at every width increased verification
time by 0.17–0.45% at two to four tokens in conversation and prose, even
though the isolated projection was faster. At eight tokens, verification
time fell by 0.13–0.26% across the three fixtures. The table uses a fresh
Qwen4 comparison with the five-token lower bound. The Flash-Next Q6_K
dispatch is unchanged between these experiments.

Selected widths from the same requests. Window share and verification
time use `window_share_by_t` and `verify_ms_by_t`. Negative time changes
mean faster verification.

| Model | Fixture | Width | Window share (%) | Verification (ms) | Change |
|---|---|---:|---:|---:|---:|
| Qwen4 | conv | 2 | 26.3 → 25.8 | 4.275 → 4.264 | -0.25% |
| Qwen4 | conv | 3 | 22.8 → 23.0 | 4.711 → 4.703 | -0.17% |
| Qwen4 | conv | 4 | 18.3 → 18.3 | 5.085 → 5.071 | -0.29% |
| Qwen4 | struct | 8 | 88.2 → 88.5 | 6.934 → 6.921 | -0.19% |
| Qwen4 | prose | 2 | 37.7 → 37.5 | 4.196 → 4.200 | +0.11% |
| Qwen4 | prose | 3 | 29.8 → 29.8 | 4.593 → 4.601 | +0.17% |
| Qwen4 | prose | 4 | 13.6 → 13.8 | 4.925 → 4.933 | +0.15% |
| Flash-Next | conv | 1 | 35.6 → 35.6 | 11.767 → 11.699 | -0.57% |
| Flash-Next | conv | 2 | 37.6 → 37.6 | 17.496 → 17.233 | -1.50% |
| Flash-Next | conv | 3 | 15.4 → 15.4 | 23.069 → 23.171 | +0.44% |
| Flash-Next | prose | 1 | 37.4 → 37.4 | 12.944 → 12.750 | -1.50% |
| Flash-Next | prose | 2 | 36.2 → 36.2 | 18.295 → 18.151 | -0.78% |
| Flash-Next | prose | 3 | 15.6 → 15.6 | 24.437 → 24.473 | +0.15% |

At eight tokens in structured output, Qwen4 saves 13 µs per verification
window. The change is smaller than the spread between runs. On Flash-Next,
even the unchanged one-token path varies by up to 1.50% between builds.
The isolated projection savings are measurable. These runs do not establish
a consistent throughput gain for a single request.

In the earlier [32K DFlash2 traces](../benchmarks/cutlass-traces.md),
Qwen4's paired gate/up launches overlapped other kernels for their entire 6.24 ms.
On Flash-Next these projections ran for 3.12 ms, including 1.53 ms without
another kernel active. These durations use the union of GPU execution intervals.
Overlap can hide a kernel speedup and the kernels still compete for
resources. Concurrent requests remain untested.

Prefill control with 16,384 new tokens and no prefix reuse.

| Model | Prompt ms | Tokens/s |
|---|---:|---:|
| Qwen4 DFlash2 | 941.60 → 943.80 | 17,400.2 → 17,359.6 |
| Flash-Next MTP | 2,137.55 → 2,131.95 | 7,664.8 → 7,685.0 |

## Greedy identity · RTX 4090 at 450 W

Compare with saved pre-change token IDs at a 49,152-token context limit.
Use Qwen4 DFlash2 and DMTP, and Flash-Next MTP and DFlash2. Each combination
matches on 12 prompts of up to 32,767 tokens with 64 generated tokens each
(3,072 IDs total). The slot counts match the references as the KV cache
grows. Qwen4 retains 10,240 slots. Flash-Next MTP uses 7,233 → 7,208 →
7,131 and DFlash2 uses 7,233 → 7,210 → 7,139. There is no change to
the numerical path and no new BF16 quality measurement.

## Reusing the router read · RTX 4090 at 450 W, development A/B

When native experts run on the resident path with a separate shared
expert stream, the fused hyper-connection read also packs the shared
Q8_1 input and evaluates its scalar sigmoid gate. The final expert
combine multiplies by that gate with a separately rounded FP32 product.
The routed and shared Q8_1 buffers keep their respective quantization
rules. The shared projections still use the paired launch in eligible
multi-token windows, including the generic short Q8_0 pair.

Compared with `ff017e66`, this removes three launches per eligible layer
for windows of two to eight tokens. One-token windows and the
device-planned expert path already support this fusion. The latter
handles Flash-Next in this setup. There is no additional workspace.

Run the following checks at both model geometries.

```
hc_fused_parity --exclusive-cuda --check-only --shape a3b
hc_fused_parity --exclusive-cuda --check-only
dec_moe_parity --combine --bench --exclusive-cuda
```

At widths one through eight, packed bytes and scaled outputs match the
standalone kernels bit for bit. The paired and split projections give
identical unscaled results at widths two through eight. Against the CPU
reference, the combine has maximum absolute / relative error of
5.03e-7 / 8.15e-3 for Qwen4 and 6.16e-7 / 2.21e-4 for Flash-Next.

Nsight Systems, Qwen4 DFlash2. The shared interval starts when the
router read finishes and ends at the last shared projection or scale.
The full interval starts at the router read and ends after the expert
combine. Both include concurrent routed work. Entries are medians in µs
per layer across prompt reads and sampled decode windows.

| Tokens | Shared interval | Full interval |
|---:|---:|---:|
| 1 | 14.34 → 14.34 | 34.75 → 34.82 |
| 2 | 26.98 → 14.56 | 41.98 → 41.79 |
| 3 | 28.13 → 15.14 | 50.37 → 49.92 |
| 4 | 27.46 → 15.01 | 55.39 → 54.96 |
| 5 | 28.91 → 15.10 | 64.98 → 64.46 |
| 6 | 29.34 → 15.34 | 67.63 → 66.85 |
| 7 | 34.64 → 16.02 | 83.98 → 84.19 |
| 8 | 33.44 → 15.55 | 82.37 → 82.91 |

The seven-token sample contained only one window per build.

Qwen4 DFlash2 with all 10,240 expert slots on the GPU. Use the engine
settings above and run `qwada-bench` twice per process without additional
warmup in A/B/B/A order. Values are medians per build.

| Fixture | Window ms | Passes/s | Tokens/s | Change |
|---|---:|---:|---:|---:|
| conv | 5.707 → 5.696 | 175.22 → 175.57 | 455.20 → 456.11 | +0.200% |
| struct | 7.564 → 7.571 | 132.21 → 132.09 | 990.47 → 990.19 | −0.027% |
| prose | 5.246 → 5.236 | 190.64 → 191.00 | 359.21 → 360.37 | +0.324% |

Prefill of 16,384 fresh tokens took 943.95 → 944.90 ms
(17,356.9 → 17,339.4 tokens/s). The shared branch consistently finishes
earlier, but routed work usually determines when the combine can start.
Single-request throughput changed little. Concurrent requests remain untested.

The four greedy comparisons above were repeated against `ff017e66`.
All 3,072 token IDs matched, including the Flash-Next tests with expert
eviction. There is no change to the scoring arithmetic.
