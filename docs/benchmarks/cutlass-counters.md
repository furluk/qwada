# CUTLASS audit · hardware counters

[简体中文](../zh/benchmarks/cutlass-counters.md) · [Ranking](cutlass-audit.md) · [Timelines](cutlass-traces.md)

## Samples · RTX 4090 at 450 W

One launch per row from Nsight Compute 2026.2.1. Q means Qwen4, F means Flash-Next.
Grid dimensions omit trailing ones. DRAM traffic is decimal MB read / written.
The six percentage columns show L2 sector hit rate, tensor active cycles
relative to elapsed peak, achieved warp occupancy and three warp stall ratios
(long scoreboard, barrier, math pipe throttle). The stall ratios use active
warps as the denominator. They cannot be summed as elapsed time.

| Operation | Grid | µs | MB R / W | L2 % | Tensor % | Occ % | Long % | Barrier % | Math % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q HC down | 2 × 512 × 3 | 901.8 | 608 / 87 | 82.1 | 46.2 | 16.4 | 8.3 | 9.5 | 52.8 |
| Q HC up/mix | 64 × 256 | 1,417.8 | 1,095 / 258 | 77.6 | 28.5 | 31.8 | 41.7 | 7.4 | 20.5 |
| F HC up/mix | 80 × 256 | 1,903.7 | 1,363 / 324 | 79.9 | 33.7 | 32.0 | 36.3 | 10.3 | 22.4 |
| Q HC write/norm | 131,068 | 2,880.4 | 1,337 / 1,611 | 67.7 | 0 | 93.3 | 86.4 | 11.6 | 0.0 |
| Q GDN gate | 32 × 512 | 3,264.7 | 151 / 504 | 99.4 | 48.6 | 16.5 | 8.8 | 0.5 | 74.2 |
| F GDN gate | 48 × 512 | 6,158.7 | 169 / 771 | 99.7 | 49.0 | 16.6 | 7.8 | 0.5 | 75.4 |
| Q QKV + conv | 16 × 128 | 429.2 | 42 / 67 | 98.7 | 47.4 | 16.1 | 2.8 | 3.7 | 70.7 |
| F QKV + conv | 16 × 160 | 665.4 | 63 / 82 | 98.8 | 48.1 | 16.2 | 1.9 | 3.0 | 73.9 |
| Q shared GEMM | 4 × 256 | 420.5 | 134 / 38 | 94.1 | 48.3 | 15.9 | 1.3 | 5.4 | 62.2 |
| Q SwiGLU | 65,534 | 177.1 | 134 / 51 | 20.1 | 0 | 83.3 | 93.4 | 0 | 0.1 |
| F shared GEMM* | 10 × 256 | 676.3 | 168 / 57 | 93.6 | 47.6 | 16.3 | 3.0 | 4.9 | 61.3 |
| F SwiGLU* | 81,918 | 214.2 | 168 / 56 | 20.1 | 0 | 83.0 | 93.5 | 0 | 0.1 |
| F Q norm + RoPE* | 786,408 | 1,521.4 | 805 / 772 | 50.1 | 0 | 82.0 | 65.5 | 14.5 | 0.2 |
| Q v2 GU | 128 | 1,962.1 | 315 / 96 | 96.3 | 36.7 | 16.7 | 8.3 | 3.5 | 13.4 |
| F v2 GU | 128 | 2,230.0 | 347 / 89 | 94.5 | 35.4 | 16.7 | 4.8 | 3.1 | 16.2 |
| F native 23 | 128 | 4,778.8 | 457 / 99 | 96.8 | 19.9 | 33.3 | 12.4 | 13.4 | 11.3 |
| Q MoE combine | 32,767 | 4,901.3 | 3,491 / 1,613 | 43.5 | 0 | 57.4 | 37.4 | 47.5 | 0.6 |
| F MoE combine | 32,767 | 6,730.6 | 5,036 / 2,017 | 40.0 | 0 | 61.2 | 38.8 | 35.4 | 0.3 |
| Q INT8 attention | 32,767 × 2 | 15,711.4 | 1,634 / 307 | 97.7 | 20.3 | 16.6 | 36.2 | 2.6 | 10.7 |
| F INT8 attention | 32,767 × 2 | 19,117.8 | 2,175 / 439 | 97.0 | 33.5 | 16.6 | 13.3 | 1.5 | 38.2 |
| Q late listing | 9 × 479 | 766.3 | 128 / 238 | 94.3 | 27.7 | 32.8 | 11.6 | 17.0 | 30.3 |
| Q DMTP FC | 2,048 | 33.1 | 11.9 / 0 | 91.0 | 0 | 34.9 | 32.5 | 6.8 | 2.8 |
| Q DMTP KV | 256 | 6.9 | 1.2 / 0.01 | 72.8 | 0 | 16.4 | 21.2 | 2.0 | 1.0 |
| Q decode HC | 128 | 10.0 | 4.6 / 0 | 48.4 | 1.9 | 15.6 | 12.5 | 19.8 | 4.3 |
| Q decode TC pair | 128 | 21.5 | 17.3 / 0.02 | 4.5 | 2.7 | 16.6 | 8.2 | 8.3 | 2.3 |
| Q decode TC one | 128 | 12.4 | 8.9 / 0.21 | 37.5 | 1.5 | 49.5 | 10.2 | 9.9 | 2.3 |

The starred rows are indicative only. The first five rows of this additional
Flash replay reported long scoreboard ratios above 100% and were discarded.
The three shown here match the grids of independent Systems launches
at 659.6, 219.9 and 1,615.7 µs. Repeat the counters before choosing a tile.

## Interpretation · RTX 4090 at 450 W

- High L2 hit rates coexist with substantial reads and writes. The GDN gate
  and fused QKV samples show frequent math pipe stalls. A different tile
  alone would have to beat an already active tensor pipeline.
- Q shared activation read about 134 MB with frequent long scoreboard waits.
  Measure whether paired output fusion removes those reads. Expert combine
  moved 5.10 / 7.05 GB with appreciable barrier stalls. Test layout and
  reduction costs before tuning the preceding product in isolation.
- Q late listing wrote about 238 MB despite a 94% L2 hit rate. Measure
  candidate density and full fallback rates before trying sparse stores.
- Q one-row paired TC read about 805 GB/s with little tensor activity.
  Preserving compressed weights and reducing bytes per token are priorities.
  The two DMTP samples used no tensor cycles. Batching offers a way to
  amortize their weight reads and launch overhead.

## Collection limits

Use `--cache-control none --clock-control none`. Caches and clocks vary,
and replay changes scheduling. Application replay used relaxed matching
and the first match per launch configuration. A sector hit rate covers
multiple transaction types. DRAM writes can be deferred. Use [serving
measurements](cutlass-measurements.md) for throughput.

- For 32K prefill, standalone MTP application replay with one output token
  used 4,670 / 6,130 expert slots. These runs differ from serving in placement
  and CPU participation. Q HC down, up/mix and gate instead came from a
  DFlash2 server kernel replay. The Q decode samples used an 8K DFlash2 prompt.
- Both of those Q DFlash2 kernel replays are partial. The watchdog interrupted
  later launches. Only completed counter rows are included. An additional
  Flash decode replay stalled during CPU/GPU coordination and was stopped.
  Use the Systems traces for Flash decode. No timing from a failed launch
  is included.
- DMTP used the first two matching 8K prompt launches. Long Q MTP used
  standalone kernel replay at 1,040,384 tokens, skipping 35,600 first scores
  and recording the next sample and listing pair. Its grid differs from the
  late DFlash2 timeline example.
- Excluded the entire vision counter replay. Warm-up reported an impossible
  133.56% L2 sector hit rate. The vision ranking uses the independent
  Nsight Systems traces and untraced encoder runs.
