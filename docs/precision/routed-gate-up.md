# Routed expert gate and up projections

[简体中文](../zh/precision/routed-gate-up.md) · [Shared expert](shared-gate-up.md) · [Flash-Next IQ3_XXS](flash-iq3.md) · [Flash-Next IQ4_XS](flash-iq4.md) · [Ada validation](ada.md)

The fused IQ4_XS kernel handles Qwen4's 2,048 inputs and 512 units per
expert. Each lane computes two partial dots per projected row. The kernel chooses
the load strategy per expert, so the same grid can handle both cases.

- For one entry the warp applies each gate and up weight pair directly.
- For several entries the block copies up to eight Q8_1 input rows to
  shared memory while loading weights. The warps reuse those inputs and
  keep weights in registers across entries.

The fast path requires tightly packed weight rows and a 16-byte aligned
activation pointer. Other alignments, shapes and formats keep their
existing dispatch. Flash-Next's deployed pack uses `dm_glue_gu_kernel` instead. The specialization adds
18 KiB of shared memory per block, with no change to persistent VRAM
or the expert slot count. Weight formats, dot order, warp reduction,
SwiGLU and Q8_1 output rounding are unchanged.

## Kernel measurements

Development A/B on an RTX 4090 at 450 W. Run
`native_grouped_parity --exclusive-cuda --iq4-gs --bench`.
Half of each token's experts recur across the window. The other routes
are unique. A CUDA graph streams 48 independent weight sets with the
engine's shared memory preference. Each cell averages two run medians
in A/B/B/A order, with 20 warm-ups and 40 timed graphs per run.
Times cover the fused gate, up and packed SwiGLU output per layer.
Bandwidth counts 1,114,112 bytes of weights per expert on the fast path.

| Tokens | Experts | Generic (µs) | Specialized (µs) | GB/s |
|---:|---:|---:|---:|---:|
| 1 | 8 | 11.358 | 10.794 | 825.7 |
| 2 | 12 | 16.617 | 15.241 | 877.2 |
| 3 | 16 | 20.264 | 20.210 | 882.0 |
| 4 | 20 | 24.288 | 24.000 | 928.4 |
| 5 | 24 | 28.395 | 28.181 | 948.8 |
| 6 | 28 | 33.992 | 31.859 | 979.2 |
| 7 | 32 | 38.635 | 36.203 | 984.8 |
| 8 | 36 | 42.718 | 40.864 | 981.5 |

For the unchanged 2,560 × 640 control, times varied by up to 0.45%.
The three-token difference is within that range.

In a separate cold Nsight Compute capture at eight tokens, warp
instructions fell from 13.60 to 12.05 million and DRAM throughput rose
from 80.84% to 86.41% of peak. DRAM reads stayed near 40.2 MB. The
trade-off is extra L2 traffic (1.42 to 1.61 million read sectors) and
more barrier stalls (5.70% to 12.03%). The kernel uses 88 registers
per thread without spills in both sm_89 and sm_86 builds. Only sm_89
was run. The `nvcc --time` phase totals for `iq_kernels.cu` were
133.33 s (sm_89) and 131.73 s (sm_86) during a parallel build.

## Parity

The packed bytes matched the generic and unfused paths, including the
checksums from `64d809b9` for both shapes (`49c37855648a4a70` for
Qwen4 and `30a6a4226f3a87d9` for the Flash-Next shape). Maximum
absolute error and maximum absolute error divided by the largest
reference magnitude were zero against both the GPU reference and a
double-precision CPU calculation after Q8_1 packing and unpacking.
The test also rotates token positions at widths one through eight and
checks mixed group sizes, the one-entry tail of a nine-entry group,
nonzero offsets and multiple grid strides. The complete grouped suite
passed. Compute Sanitizer's memory, synchronization and race checks
reported no errors.

## Qwen4 engine measurements

Development runs on an RTX 4090 at 450 W with `--exclusive-cuda`,
`--ple-io ram`, INT8 KV, the full pinned mirror and 10,240 fixed GPU
expert slots. Adaptive swaps, PCIe balancing and suffix drafting were
off. The A/B reference was `64d809b9`.

The register budget matters because the routed expert runs alongside
the shared expert. An unrestricted variant used 128 registers per
thread. At one token its median kernel time fell from 12.29 to
11.39 µs, but the time from the preceding hyper-connection's end
through the end of the expert merge rose from 22.18 to 23.58 µs. Plain
conversation decode fell from 257.67 to 254.59 tokens/s. The
specialized kernel keeps just one pair of rows live in the multi-entry
loop and caps registers at 88 per thread.

A fresh Nsight Systems comparison with DFlash2 measured the routed
kernel and the full interval from the end of the preceding
hyper-connection through the expert merge. This includes the shared
expert on the parallel stream. Each time is a median in µs.

| Tokens | Calls | Generic kernel | Specialized kernel | Generic interval | Specialized interval |
|---:|---:|---:|---:|---:|---:|
| 1 | 1,520 → 1,560 | 12.288 | 11.968 | 22.160 | 21.968 |
| 2 | 3,480 → 3,480 | 16.416 | 16.096 | 28.992 | 28.960 |
| 3 | 2,760 → 2,720 | 20.544 | 20.192 | 35.359 | 34.784 |
| 4 | 1,200 → 1,240 | 23.456 | 23.392 | 39.968 | 40.224 |
| 5 | 360 → 360 | 29.840 | 28.303 | 47.520 | 47.312 |
| 6 | 120 → 80 | 33.263 | 32.751 | 52.607 | 54.559 |
| 7 | 0 → 40 | — | 35.343 | — | 59.135 |
| 8 | 1,680 → 1,680 | 38.864 | 37.599 | 63.567 | 62.431 |

Weighting both sets of medians by the baseline call counts gives
21.644 → 21.159 µs for the kernel and 36.901 → 36.592 µs for the
interval. This excludes width seven, which did not occur in the
baseline. Widths four and six lost time across the two streams despite
a faster routed kernel. Only two or three windows contributed at width
six. Both builds generated the same 368 tokens across ten short greedy
requests and six seeded requests.

With DFlash2 and DMTP separately, twelve greedy prompts of 14,337 to
32,767 tokens each produced the same 64 output tokens as the baseline.
All 1,536 generated tokens matched. The context cap was 49,152 for
these checks.

## Throughput

Development `qwada-bench` on the RTX 4090 at 450 W, with a 32,768-token
context cap, seed 47 and two repetitions per process. Each comparison
uses four samples per build in A/B/B/A process order. Each column
reports its own median, baseline → specialization. A pass verifies one
window and can emit multiple tokens with drafting.

| Workload | Verify ms | ms/window | Tokens/window | Passes/s | Tokens/s | Rate change |
|---|---:|---:|---:|---:|---:|---:|
| Plain conversation | 3.852 → 3.833 | 3.890 → 3.871 | 1 → 1 | 257.10 → 258.33 | 257.10 → 258.33 | +0.48% |
| DFlash2 conversation | 4.955 → 4.958 | 5.651 → 5.658 | 2.610 → 2.617 | 176.95 → 176.75 | 460.92 → 461.65 | +0.16% |
| DFlash2 structured | 6.764 → 6.740 | 7.500 → 7.473 | 7.498 → 7.502 | 133.33 → 133.81 | 998.97 → 1,003.09 | +0.41% |
| DFlash2 prose | 4.521 → 4.505 | 5.202 → 5.186 | 1.896 → 1.896 | 192.25 → 192.82 | 362.73 → 363.87 | +0.32% |

These are small differences. The plain samples ranged from 256.48 to
257.86 tokens/s on the baseline and 257.64 to 258.43 tokens/s with the
specialization. In conversation with drafting, more tokens per window
offset a slight drop in passes/s. Structured output and prose completed
more passes/s. Fresh 16,384-token DFlash2 prefill took 948.40 → 949.15 ms
(17,275.4 → 17,261.8 tokens/s), a −0.08% throughput change.
