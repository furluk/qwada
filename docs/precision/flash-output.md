# Flash-Next GDN output projection in verification

[简体中文](../zh/precision/flash-output.md) · [Ada validation](ada.md) · [Qwen4 output projection](dense-output.md)

For windows of one to eight tokens, `dense_tc` uses a fixed tile for
the 16-byte aligned Q8_0 projection from 6,144 to 2,560 channels
(`ssm_out.weight`). Other shapes, unaligned weights and bulk prefill
keep their existing dispatch.

Each of 160 blocks handles 16 rows. A three-slot ring streams twelve
chunks of 512 inputs. For each chunk, four warps copy 512 bytes per row
with `cp.async` and the first warp collects the 32-byte tails of all
16 rows. The padded stride stays at 560 bytes. Each lane reads one Q8_1
activation scale and shares it by warp shuffle. The kernel stores pairs
of FP32 partial sums together. Integer dot products, scale application,
chunk order and the four-warp FP32 reduction order stay the same.

## Kernel checks · development A/B, RTX 4090 at 450 W

Compare `2ce89f8b` with the fixed tile. Run
`dense_tc_parity --exclusive-cuda --flash-out --bench` for the streaming
case and add `--bench-warm` for repeated weights. The random inputs at
all eight widths and with reversed columns match the eight-column
result bit for bit. Two overlapping 2,559-row views force generic
dispatch on the same weights. Maximum absolute and relative differences
are zero. The eight-column hash matches the baseline (`b2e63d1d7d1cb36d`).
Against the scalar CPU reference with double accumulation, maximum
absolute error is 8.592432e−5 and maximum per-element relative error is
1.180546e−3 (denominator floor 1e−30).

At byte offsets 4, 8 and 12, the full Flash-Next matrix also matches
the aligned output at every width. Qwen4 uses a different FP32 reduction
order for those offsets. Its streaming hash (`87ecb7d880a07819`) and
aligned hash (`451c8546d17c855a`) each match the corresponding baseline.

The full suite passed 34 single shapes and 16 pairs. Two standalone
IQ3_S shapes exceeded the one-wave limit and were skipped. Compute
Sanitizer memcheck and synccheck passed on this shape. Racecheck found
no hazards in the first eight specialized launches. Both sm_89 and
sm_86 compiled. Only sm_89 ran on hardware.

Graphs use the verification shared-memory preference. Each process
reports the median of seven replays after one warmup. The table gives
medians over two A/B/B/A rounds. The warm graph reuses one weight
matrix 16 times. The streaming graph visits 25 distinct matrices.

| Tokens | Warm µs | Change | Streaming µs | Change |
|---:|---:|---:|---:|---:|
| 1 | 12.535 → 8.890 | −29.08% | 18.140 → 17.670 | −2.59% |
| 2 | 12.760 → 9.185 | −28.02% | 18.150 → 17.730 | −2.31% |
| 3 | 13.280 → 9.435 | −28.95% | 18.150 → 17.715 | −2.40% |
| 4 | 14.070 → 10.075 | −28.39% | 18.210 → 17.735 | −2.61% |
| 5 | 14.750 → 10.370 | −29.69% | 18.490 → 17.670 | −4.43% |
| 6 | 15.295 → 10.580 | −30.83% | 18.530 → 17.670 | −4.64% |
| 7 | 15.800 → 10.690 | −32.34% | 18.585 → 17.710 | −4.71% |
| 8 | 16.470 → 10.880 | −33.94% | 18.695 → 17.740 | −5.11% |

Registers per thread fall from 72 to 60 without spills. Dynamic shared
memory stays at 28,928 bytes per block. Persistent VRAM is unchanged.
Nsight Compute measured one cold launch per entry with clocks unlocked.

| Tokens | Warp instructions | L2 read sectors | DRAM bytes read | Barrier stalls |
|---:|---:|---:|---:|---:|
| 1 | 3,622,400 → 1,697,600 | 817,985 → 814,078 | 16,738,176 → 16,726,912 | 9.19% → 5.08% |
| 2 | 3,622,400 → 1,697,600 | 845,620 → 841,728 | 16,745,088 → 16,733,824 | 7.44% → 5.80% |
| 8 | 3,621,760 → 1,696,960 | 1,011,520 → 1,007,704 | 16,788,608 → 16,775,296 | 8.40% → 4.30% |

## Engine checks · development A/B, RTX 4090 at 450 W

Use exclusive CUDA, RAM n-grams, a full pinned expert mirror, INT8 KV
and 16 workers. Disable adaptive swaps, PCIe balancing, suffix drafting
and prompt reuse. With a context limit of 49,152, both builds emitted
identical greedy token IDs for 12 prompts of 64 generated tokens per
model. Flash-Next MTP accepted 334 of 392 draft tokens as the expert
cache shrank from 7,233 to 7,131 slots. Qwen4 DFlash2 accepted 416 of
853 with 10,240 slots.

Nsight Systems recorded 324 Flash-Next MTP windows across 16 greedy
and sampled requests. All 339 output IDs matched. Exclude the first
two windows. The first GDN layer lacks the weight prefetch available
to the other 35. The table reports median time per projection.

| Tokens | Windows | First layer µs | Later layers µs | Later change |
|---:|---:|---:|---:|---:|
| 1 | 214 | 18.816 → 18.272 | 11.712 → 8.480 | −27.60% |
| 2 | 54 | 18.720 → 18.176 | 12.512 → 8.928 | −28.64% |
| 3 | 13 | 18.688 → 18.176 | 12.896 → 9.216 | −28.54% |
| 8 | 41 | 20.000 → 19.423 | 14.528 → 10.432 | −28.19% |

Across all 36 layers, the mean sum of projection durations per window
fell from 450.7 to 331.7 µs (−26.4%). Other work can overlap these
kernels, so the savings in wall time can be smaller.

Run `qwada-bench` with Flash-Next MTP, seed 47, a 32,768-token limit
and 7,233 resident experts. The table gives medians of two repetitions
per process in A/B/B/A order, four samples per build.

| Fixture | Verification ms | Window ms | Passes/s | Tokens/s | Throughput change |
|---|---:|---:|---:|---:|---:|
| conv | 18.313 → 18.291 | 19.534 → 19.431 | 51.20 → 51.47 | 99.42 → 99.94 | +0.53% |
| prose | 18.946 → 18.957 | 19.883 → 19.972 | 50.30 → 50.07 | 94.79 → 94.37 | −0.45% |

Each fixture had the same draft acceptance counts, window counts and
expert hits in all runs. Throughput ranges overlap on both fixtures.
The 16,384-token prefill control measured 7,704.5 → 7,683.8 tokens/s.
These runs establish a faster projection with no clear change in
single-request throughput.
