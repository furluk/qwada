# QSA query and gate projections in decode

[简体中文](../zh/precision/qsa-decode.md) · [Prompt projection](qsa-projection.md)

The two halves write disjoint 256-row slices of each attention head.
Only the merge needs the gate. On the split path, each block stages
two weight tiles and reuses its Q8_1 input fragments across tiles.
The register cache covers Qwen4 Q8_0 (2,048 × 8,192) and Flash-Next
Q6_K (2,560 × 12,288). Other shapes and formats load fragments per tile.

Qwen4 pads each 2,176-byte row by 32 bytes in shared memory. The
stride keeps source and destination aligned to the same sector
boundary while spreading reads across banks. Both tiles together
use 1,024 extra bytes per block. The copy loop stays compact and
each warp processes exactly two chunks. Global weights and persistent
allocations stay the same. The 32 Qwen4 Q8_0 gate blocks handle
eight tiles each.
Flash-Next retains the default share. Only single-token Qwen4 launches
the gate ahead of query postprocessing.

Both halves store pairs of FP32 partial sums. The next tile's copy
barrier protects the previous sums until all readers finish. Integer
dots, scale products, reduction order and output placement are unchanged.

## Parity

Run `qsa_mid_parity --exclusive-cuda` for all seven formats at both
shapes. Add `--qproj` for the two pack projections alone. Separate
checks cover concurrent halves, untouched rows, unused columns and
all eight token positions at widths 1–8. The GPU reference is
`dense_tc`. The CPU reference accumulates dequantized products in
double precision. Frozen hashes cover all eight single-token results.

Both projections matched the GPU reference bit for bit, with zero
absolute and relative error. Both builds gave the same errors against
the CPU. Relative error here divides the largest absolute difference
by the largest absolute CPU result.

| Model | Hash | Max absolute | Relative |
|---|---|---:|---:|
| Qwen4 | `4d8e19546e8d860a` | 2.593870e−5 | 1.124674e−7 |
| Flash-Next | `4babe354bc5b9608` | 5.666290e−4 | 9.522818e−8 |

Compute Sanitizer reported no memory or synchronization errors on the
two pack shapes and no races on the eight-token query and gate launches.
Both `sm_89` and `sm_86` compiled with 64 registers for Qwen4, 97 for
Flash-Next and no spills. Runtime checks cover `sm_89` only.

## Kernel timings

All measurements are development A/Bs against `640f1540` on an
RTX 4090 at 450 W. Run `qsa_mid_parity --exclusive-cuda --qproj --bench`.
Each graph cycles through 14 independent weights for Qwen4 or 10 for
Flash-Next. After 20 warm-ups, take the median of 40 replays, then
the median per width across four runs per build (ABBA, BAAB).
The 1–8 rows average those times with equal weight. Bandwidth counts
packed weights for one half.

| Model | Half | Width | µs/call | GB/s | Time change |
|---|---|---:|---:|---:|---:|
| Qwen4 | Query | 1 | 13.196 → 11.045 | 675.4 → 807.0 | -16.3% |
| Qwen4 | Query | 8 | 14.226 → 12.492 | 626.5 → 713.5 | -12.2% |
| Qwen4 | Query | 1–8 | 13.692 → 11.507 | 651.0 → 774.5 | -16.0% |
| Qwen4 | Gate | 1 | 13.239 → 11.294 | 673.2 → 789.1 | -14.7% |
| Qwen4 | Gate | 8 | 19.346 → 11.511 | 460.7 → 774.3 | -40.5% |
| Qwen4 | Gate | 1–8 | 16.939 → 11.469 | 526.2 → 777.2 | -32.3% |
| Flash-Next | Query | 1 | 15.664 → 15.604 | 823.7 → 826.9 | -0.4% |
| Flash-Next | Query | 8 | 17.818 → 16.459 | 724.1 → 783.9 | -7.6% |
| Flash-Next | Query | 1–8 | 16.383 → 15.912 | 787.6 → 810.9 | -2.9% |
| Flash-Next | Gate | 1 | 16.792 → 16.477 | 768.4 → 783.0 | -1.9% |
| Flash-Next | Gate | 8 | 20.315 → 16.555 | 635.1 → 779.4 | -18.5% |
| Flash-Next | Gate | 1–8 | 17.912 → 16.507 | 720.3 → 781.6 | -7.8% |

A separate ABBA comparing the two register-cached Qwen4 versions
at 450 W averaged 11.816 → 11.431 µs for query and 11.782 → 11.409 µs
for gate across widths 1–8.

## Qwen4 L2 reads

Nsight Compute with cold caches, RTX 4090 at 450 W. Counts below sum
32-byte L2 read sectors for the query and gate launches. The original
kernel used packed shared rows. The first register-cached version
shifted odd shared rows by 16 bytes relative to their global sources.
Aligning those rows removed 278,528 extra sectors per call across
the two copies at width 8 (texture client). Keeping the copy loop
rolled and specializing the two chunk pairs also reduced code traffic.

| Width | Original | 16-byte pad | 32-byte pad, compact | Change vs original |
|---:|---:|---:|---:|---:|
| 1 | 580,100 | 862,103 | 578,236 | −0.32% |
| 2 | 591,664 | 873,561 | 589,762 | −0.32% |
| 3 | 604,321 | 885,083 | 601,271 | −0.50% |
| 4 | 617,009 | 896,669 | 612,807 | −0.68% |
| 5 | 629,697 | 908,135 | 624,314 | −0.85% |
| 6 | 642,369 | 919,649 | 635,908 | −1.01% |
| 7 | 655,345 | 931,171 | 647,390 | −1.21% |
| 8 | 674,996 | 942,698 | 658,895 | −2.39% |

The tradeoff is two-way shared load conflicts instead of none.
The count fell from 917,504 per half originally to 131,072.
These isolated counters measure traffic. Concurrent requests and
L2 capacity pressure under concurrent loads remain untested.

| Model, width 8 | Warp instructions | L2 read sectors | DRAM bytes read |
|---|---:|---:|---:|
| Qwen4 | 2,263,936 → 2,111,232 | 674,996 → 658,895 | 17,888,256 → 17,889,536 |
| Flash-Next | 6,123,584 → 5,347,104 | 1,118,785 → 952,129 | 25,881,344 → 25,904,896 |

## Attention overlap

Nsight Systems, RTX 4090 at 450 W. Each build ran 16 short requests
per model, including greedy and seeded sampling. The interval starts
at the end of the preceding hyper-connection kernel and ends when
the attention merge finishes. The gate delay is the time the gate
runs past the attention chunks, or zero when it finishes first.
These are medians across the captured layers. Individual durations
overlap and cannot be added.

| Model | Width | Query µs | Gate µs | Gate delay µs | Interval µs |
|---|---|---:|---:|---:|---:|
| Qwen4 DFlash2 | 1 | 15.760 → 12.896 | 15.200 → 11.840 | 0 → 0 | 34.623 → 34.096 |
| Qwen4 DFlash2 | 8 | 22.512 → 17.439 | 19.712 → 11.424 | 5.632 → 0 | 50.815 → 41.695 |
| Qwen4 DFlash2 | All | 15.840 → 12.767 | 17.375 → 11.744 | 3.776 → 0 | 39.456 → 36.544 |
| Flash-Next MTP | 1 | 9.216 → 7.840 | 14.112 → 11.776 | 2.880 → 0.832 | 29.407 → 25.664 |
| Flash-Next MTP | 8 | 11.999 → 15.312 | 17.152 → 12.160 | 4.032 → 0 | 44.464 → 39.536 |
| Flash-Next MTP | All | 9.376 → 8.479 | 14.144 → 11.808 | 2.848 → 0.800 | 29.791 → 26.271 |

Qwen4 had 2,770 → 2,760 intervals and Flash-Next 3,888 per build.
All 707 output tokens matched. For Qwen4, 16-byte padding gave a
37.375 µs interval. Using L1 for alternate rows brought L2 reads
back down but took 37.855 µs. With 32-byte padding the interval
was 36.639 µs before shortening the kernel and 36.544 µs after.

Flash-Next's eight-token query took longer under overlap, but its
gate finished earlier and the merge completed sooner. The Flash-Next
engine results use the build before the Qwen4 alignment change.
Disassembly confirmed identical Flash-Next projection instructions.

## Engine checks

Development A/B, RTX 4090 at 450 W. Both builds used
`--exclusive-cuda`, `--ple-io ram`, `--expert-mirror full`, INT8 KV
and 16 workers. Adaptive swaps, PCIe balancing, suffix drafting and
conversation caching were off. Each build started with 10,240 GPU
expert slots on Qwen4 and 7,233 on Flash-Next.

With a 49,152-token limit, Qwen4 plain decode and Flash-Next MTP
each generated 64 greedy tokens on 12 prompts through 32,767 tokens.
All 1,536 token IDs matched. Flash-Next moved to 7,208 and then
7,131 GPU slots in both builds. Qwen4 retained all slots. Neither
model read expert blobs from disk during inference.

`qwada-bench` used a 32,768-token limit, seed 47 and two repetitions
per process in ABBA order. Each value is the median of four samples
per build. A pass is one decode window, which can emit several tokens.

| Model | Workload | Verify ms | ms/window | Tokens/window | Passes/s | Tokens/s | Rate change |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen4 DFlash2 | conv | 4.963 → 4.915 | 5.679 → 5.615 | 2.610 → 2.610 | 176.10 → 178.11 | 458.72 → 464.17 | +1.187% |
| Qwen4 DFlash2 | struct | 6.744 → 6.720 | 7.490 → 7.461 | 7.498 → 7.502 | 133.52 → 134.03 | 1,002.32 → 1,006.01 | +0.368% |
| Qwen4 DFlash2 | prose | 4.506 → 4.482 | 5.190 → 5.174 | 1.896 → 1.898 | 192.69 → 193.27 | 363.58 → 364.66 | +0.298% |
| Flash-Next MTP | conv | 19.020 → 18.689 | 20.633 → 20.032 | 1.962 → 1.962 | 48.48 → 49.92 | 94.14 → 96.94 | +2.977% |
| Flash-Next MTP | prose | 20.322 → 19.330 | 21.653 → 20.415 | 1.894 → 1.894 | 46.28 → 48.98 | 87.22 → 92.32 | +5.849% |

The same runs included a 16,384-token prefill with no prefix reuse.

| Model | Prefill ms | Tokens/s |
|---|---:|---:|
| Qwen4 DFlash2 | 949.55 → 950.30 | 17,254.5 → 17,240.9 |
| Flash-Next MTP | 2,135.75 → 2,131.15 | 7,671.3 → 7,687.9 |

Qwen4's verification times improved slightly. The conversation
throughput ranges separated in this sample. The ranges for structured
output and prose overlap, and draft lengths vary. Flash-Next's
first baseline process was slower than its last. Comparing the last
two processes alone gives +1.72% on conversation and +0.24% on prose
at 450 W. The full-sample throughput gains are less certain than the
kernel timings. The prefill path is unchanged.
