# CUTLASS audit · GPU timelines

[简体中文](../zh/benchmarks/cutlass-traces.md) · [Ranking](cutlass-audit.md) · [Baselines](cutlass-measurements.md) · [Kernel map](cutlass-coverage.md)

All times and counts below are development observations on an RTX 4090 at 450 W.
Q denotes Qwen4 and F denotes Flash-Next. Each Nsight Systems run used CUDA graph node
tracing, verbose cuBLAS tracing and `--decode-timing`. A fresh engine read 8,192 then
32,768 tokens, generating 32 greedy tokens each. The last prompt row enters verification.
Flash MTP encoded images first and had 7,569 initial expert slots versus 7,587 in the
untraced text runs. The traces explain where time went. Use the separate baselines for rates.

## Prefill · RTX 4090 at 450 W

From target embedding up to the first one-row decode embedding, including drafter preparation.
Times in ms. The first two columns after mode describe 8K. The rest describe 32K.
GPU is the union of kernel intervals. H2D is the union of host-to-device copy intervals.
Exposed is H2D outside that kernel union. Concurrent copies can still contend for bandwidth.
The remaining gaps include host work, synchronization, other transfer kinds and tracing.
Library time groups the observed GEMM, GEMV and reduction symbols by call sequence.

| Mode | 8K span | 8K exposed | 32K span | Launches | GPU | Library | H2D GB | H2D ms | Exposed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q plain | 899.7 | 0.0 | 1,935.6 | 6,478 | 1,849.9 | 511.0 | 3.36 | 132.9 | 49.5 |
| Q MTP | 959.9 | 0.1 | 2,031.2 | 6,548 | 1,872.5 | 512.5 | 6.53 | 258.7 | 127.6 |
| Q DFlash2 | 948.1 | 0.0 | 2,006.8 | 6,482 | 1,849.3 | 509.9 | 6.53 | 257.5 | 129.6 |
| Q DMTP | 1,117.0 | 0.1 | 2,644.4 | 63,898 | 2,135.4 | 512.3 | 6.92 | 274.2 | 136.9 |
| F plain | 2,055.6 | 954.1 | 3,935.2 | 8,444 | 3,604.2 | 1,061.6 | 55.93 | 2,171.9 | 317.6 |
| F MTP | 1,889.2 | 839.4 | 3,934.7 | 8,489 | 3,636.0 | 1,065.2 | 56.89 | 2,211.4 | 283.4 |
| F DFlash2 | 2,121.2 | 982.2 | 3,985.7 | 11,011 | 3,622.2 | 1,064.1 | 56.85 | 2,206.6 | 327.2 |

Flash MTP spent 245.5 ms of the 283.4 ms exposed at the end of the MTP prompt work.
Its main 32,767-row region overlapped all but 25.6 ms of 1,953.6 ms of H2D.
A shorter product can expose a previously hidden transfer. Measure that change per layer.

### Library attribution · RTX 4090 at 450 W

Representative 32,767-row main chunk, summed launch ms. Match projections by shape,
weight unpack, neighboring kernels and layer order. The small MTP tail is separate.
Both traces used the fused QKV path, outside the library subtotal.

| Operation | Q plain | F MTP |
|---|---:|---:|
| HC ↓ + injection | 117.6 | 209.0 |
| GDN gate / out | 100.1 / 98.8 | 227.7 / 223.4 |
| GDN α + β | 8.7 | 14.0 |
| QSA Q / K+V / out | 65.9 / 8.3 / 32.6 | 147.6 / 12.7 / 75.4 |
| QSA index | 5.9 | 9.0 |
| Router + scalar gate | 13.1 | 33.8 |
| Shared gate+up / down | 33.5 / 18.4 | 64.9 / 33.7 |
| PLE | 8.2 | 12.6 |

Q plain also spent 296.4 ms in routed v2 kernels, 207.6 in fused QKV, 186.6 in
expert combine/normalization and 156.9 in INT8 attention. Flash MTP spent 507.6 ms in
v2, 347.4 in native expert kernels, 387.1 in fused QKV and 317.7 in combine/normalization.

A separate Q DFlash2 `qwada-bench -t struct -p 8192,32768` trace produced 8,363,
16,384 and 16,949 prefill rows. The outer two sizes used cuBLAS for QKV (51.1 and
105.4 ms respectively, excluding convolution). The middle size used fused QKV
(103.6 ms including the tile convolution). Different row counts and attention depths
preclude treating these as paired speed measurements.

### DMTP prompt append · RTX 4090 at 450 W

After the target mix, 32,767 rows took 4,096 batches of up to eight in
`DFlash2::State::append`. Each batch quantized features, projected 10,240 → 2,048,
normalized and requantized, then produced five 2,048 → 1,024 KV products and five
position-dependent KV updates. The last batch took the short-row dispatch.
The contiguous 57,344 launches spanned 598.1 ms with 261.9 ms spent inside kernels.
The difference includes launch gaps amplified by tracing. Keep the native MTP work
that follows separate. The final layer retains the full prefix, the others wrap at 2,048.

## Long context · RTX 4090 at 450 W

Q DFlash2 with live reuse, one 1,040,384-token prompt after 8K. Compare medians in ms
of seven complete 32,000-row chunks at each end. Omit the first 16,384 rows and final
31,995 rows. Chunk span runs from embedding to last kernel before the next embedding.
Per-column medians need not sum. The first-score increase accounts for about 83% of
the difference in median spans.

| Region | Early | Late |
|---|---:|---:|
| Chunk span | 1,981.3 | 2,751.5 |
| Kernel union | 1,964.7 | 2,721.9 |
| cuBLAS family | 506.9 | 518.0 |
| First score | 88.8 | 728.9 |
| Rescore | 31.2 | 74.9 |
| Other two-pass work | 76.7 | 130.8 |
| INT8 attention | 158.6 | 167.1 |
| Expert v2 | 290.9 | 297.3 |
| Fused QKV + GDN scan core | 263.3 | 268.1 |
| HC up/mix + write/norm + MoE combine/norm | 425.5 | 425.9 |

The large request launched 40,990 first-pass scores taking 13.51 s in total.
The passes for candidate rescoring, band selection, cutoff and list top-k took
1.68, 1.30, 0.95 and 0.82 s respectively. A late first-pass grid of 9 × 508 blocks
averaged 671 µs over 80 launches, with 256 threads, 120 registers per thread and
42,880 shared bytes per block. The kernel already stages keys and issues FP16 MMA
with FP32 accumulation. Its candidate bounds protect a higher precision rescore.

## Decode · RTX 4090 at 450 W

From first decode embedding through the last kernel for 32 generated tokens after 32K.
Times in ms. CPU is the engine's host CPU-expert component per window. The named kernel
totals can overlap. GU is fused routed gate/up plus activation. Flash combine includes
waiting for CPU results, and lazy commit runs alongside other work. Neither entire
duration is available for a matrix replacement. No cuBLAS launches appeared in these intervals.

| Mode | Windows | Launches | Span | GPU | Exposed H2D | CPU/window | Largest summed kernel times |
|---|---:|---:|---:|---:|---:|---:|---|
| Q plain | 32 | 19,486 | 160.3 | 133.0 | 0.0 | 0.00 | HC 27.6, small Q8 24.3, paired TC 19.6 |
| Q MTP | 20 | 15,147 | 128.9 | 103.9 | 0.0 | 0.00 | HC 20.6, MMVQ 18.8, GU 16.0 |
| Q DFlash2 | 14 | 10,992 | 105.0 | 84.9 | 0.1 | 0.00 | MMVQ 18.7, GU 15.6, HC 14.8 |
| Q DMTP | 21 | 16,552 | 136.4 | 111.1 | 0.0 | 0.00 | MMVQ 27.1, HC 20.2, GU 17.6 |
| F plain | 32 | 26,398 | 388.7 | 303.1 | 21.2 | 3.34 | combine 106.7, lazy commit 98.7, HC 39.9 |
| F MTP | 24 | 21,317 | 355.4 | 280.8 | 21.9 | 5.15 | combine 118.3, lazy commit 89.0, HC 31.7 |
| F DFlash2 | 19 | 17,763 | 314.0 | 259.6 | 16.2 | 6.11 | combine 106.8, lazy commit 79.6, MMVQ 33.6 |

### Speculative work · RTX 4090 at 450 W

Engine timing within the same 32K traces, in ms per verification window.
Verify includes host dependencies. Draft is the engine's proposal stage.
The last two columns sum GPU ms over all 32 output tokens, grouping
`native_mmvq_multi_kernel` by the NCOLS template argument across both stages.
The width limit was eight. Most of the cost came from widths two to four.

| Mode | Verify | Draft | All MMVQ multi | Width 2–4 |
|---|---:|---:|---:|---:|
| Q MTP | 5.74 | 0.75 | 18.81 | 17.52 |
| Q DFlash2 | 6.48 | 1.07 | 18.73 | 12.22 |
| Q DMTP | 5.70 | 0.82 | 27.09 | 26.77 |
| F MTP | 13.55 | 0.84 | 15.51 | 12.87 |
| F DFlash2 | 14.62 | 1.83 | 33.64 | 24.28 |

In the separate Q DFlash2 trace after 1,040,384 tokens, 256 outputs took
120 windows. Verify and draft averaged 12.89 and 1.20 ms per window.
Over the 1,692.4 ms GPU timeline span, blob fetch took 255.5 ms, register-based
block scoring 178.4, flag waits 134.6, HC 109.8 and multi-row MMVQ 107.0.
Of the last figure, widths two to four took 80.4 ms. The decode scorer
shares FP32 keys among a few queries. Benchmark it independently of the
two-pass prompt scorer. These totals overlap and tracing affects scheduling.

## Vision · RTX 4090 at 450 W

Use the in-engine dynamic encoder. Repeat a 448 × 448 and 1,792 × 1,792 RGB PNG pair
three times, with the same horizontal byte ramp on every scanline. The 196 and 3,136
merged rows correspond to 784 and 12,544 patches. On a separate traced third pair,
Q and F spent 0.9 ms each in attention for the smaller image. On the larger image
attention took 164.4 of 259.9 ms of kernel activity on Q and 163.8 of 259.2 ms on F.
The small-image library GEMMs occupied about 6 ms of roughly 7 ms on each.
Both sizes used 27 attention launches with 140 registers per thread and
33,792 shared bytes per block. The grids grew from 13 × 16 to 196 × 16.
For large images, bias plus residual, bias plus GELU and the QKV epilogue
took about 8.7, 8.3 and 7.4 ms each per image on both models.
Encoder times exclude image decoding, staging weights and refilling expert slots.
