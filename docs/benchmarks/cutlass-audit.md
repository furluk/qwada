# CUTLASS audit · where to start

[简体中文](../zh/benchmarks/cutlass-audit.md) · [Serving rates](cutlass-measurements.md) · [GPU timelines](cutlass-traces.md) · [Counters](cutlass-counters.md) · [Kernel map](cutlass-coverage.md)

## Decision · RTX 4090 at 450 W

Start with **shared-expert gate/up plus SwiGLU** for a small, testable CUTLASS
prototype on both packs. For **Qwen4 near 1M**, prioritize the first QSA scoring
pass even if that work stays in custom CUDA. For **Flash-Next at 8K**, address
expert transfer overlap first. Keep the current dispatches until paired tests
demonstrate a benefit.

In the 32K traces, library kernels occupied about 26% of the Qwen4 plain prefill
span and 27% of Flash-Next MTP. Cutting all of that time by 10% with perfect
exposure would remove about 2.6–2.7% of the span. Decode used custom kernels
throughout the measured intervals. Epilogues that remove intermediate buffers
and launches offer a reason to try CUTLASS beyond changing the GEMM implementation.

These are development measurements at `f5a671a0`. No kernel, configuration,
precision or default changed. No speedup or quality result is claimed.

## Experiment order · RTX 4090 at 450 W

Q means Qwen4 and F means Flash-Next. Unless specified, the reference is one
32,767-row target chunk, Q plain / F MTP. Cost is summed GPU ms for the stated
region. The next column shows **ms saved if that region took 10% less time**
and every saved cycle reached the critical path. It is a sensitivity calculation.
Rows can overlap and the totals cannot be added. Risk covers implementation
and numerical validation. Confidence refers to the bottleneck attribution.

| Rank | Region and scope | Cost (ms) | 10% (ms) | Risk / confidence |
|---|---|---:|---:|---|
| 1 | Shared gate/up + activation | 40.5 / 75.2 | 4.1 / 7.5 | Low / high |
| 2 | QSA first-pass listing, Q DFlash2 entire 1,040,384-token prompt | 12,678 | 1,268 | High / high |
| 3 | DMTP prompt append, Q only | 261.9 | 26.2 | Medium / high |
| 4 | GDN gate + output norm | 125.4 / 275.3 | 12.5 / 27.5 | High / high |
| 5 | Routed v2 + native products | 296.4 / 855.0 | 29.6 / 85.5 | High / medium |
| 6 | HC down + injection | 117.6 / 209.0 | 11.8 / 20.9 | Medium / medium |
| 7 | QSA Q + normalization and rotation | 76.1 / 166.7 | 7.6 / 16.7 | Medium / high |
| 8 | Decode MMVQ, DFlash2 after 32K, 32 output tokens | 18.7 / 33.6 | 1.9 / 3.4 | High / medium |
| 9 | Vision attention, one 1,792 × 1,792 image | 164.4 / 163.8 | 16.4 / 16.4 | High / high |

The order favors a low-risk shared first test, then large workload-specific
costs. Move vision up for image-heavy use and skip rank 3 outside DMTP.

### 1. Shared expert

Use a paired FP16 GEMM tile with FP32 accumulators, then apply the exact
`swiglu_pair_kernel` expression `hf_sat(g / (1.0f + __expf(-g)) * u)`.
Keep the scalar gate and down projection unchanged. Compare with two library
GEMMs plus activation, including weight unpack, any interleaving and tails.
Reuse scratch in matched column slices if both weights do not fit.

The two FP32 outputs occupy about 128 / 160 MiB per layer, each pair larger
than the 72 MiB L2. Removing one write and read of each avoids up to
`16 × rows × FFN width × layers` logical bytes, about 10 / 15 GiB per chunk.
Actual DRAM savings depend on cache reuse. Check spills from keeping both
accumulators live. If the extra registers erase the gain, try smaller tiles.

### 2. Long Qwen4

In DFlash2 the first score grew from 88.8 to 728.9 ms between equal-sized
early and late chunks. This explains about 83% of the 770.2 ms increase.
The library subtotal grew by 11.1 ms. The listing specialization alone took
20,100 launches and 12.68 s of a roughly 78 s prompt. The existing
`tp_score1_kernel` already uses FP16 MMA and FP32 accumulation.

First count overflow, invalid bounds and fallback rows. Test retaining each
candidate's score next to its block ID in scratch instead of writing every
dense score. Preserve the sample, bounds, causal tail and tie order. Rerun
the dense path for every row needing omitted scores, including disabled lists,
overflow and full rescoring. Test each capacity boundary. Compare selected
IDs with the 3×TF32 reference using `--exp qsa_two_pass_check=1`.

Then compare custom and CUTLASS inner loops with the same selection logic.
Keep the four heads fused. A packed FP16 copy of 260,096 keys of width 128
would occupy 63.5 MiB before query and output traffic. Try subtiles and keep
the original FP32 keys for rescoring. Avoid a persistent cache reservation.

### 3–7. Prompt work

- **DMTP** issued 57,344 launches in 4,096 groups over 598.1 traced ms.
  Batch the feature product and five KV projections in 128 or 256 rows.
  Compare native Q4_K × Q8_1 MMQ first, then a tiled CUTLASS implementation
  preserving block sums and scale corrections. Bound the staging area.
  Validate wrap at 2,048 in the first four layers, the final full prefix,
  rejected drafts, capture and resume. Keep tests within 262,144 tokens.
- **GDN** has a large, math-heavy gate product. Try consuming gate tiles
  beside the scan and normalizing full 128-element heads. Respect the
  current QKV scratch lifetime, state order and history. Separately test
  fused QKV on the 8,363 and 16,949 row fallbacks against cuBLAS at identical sizes.
- **Experts** need format-specific grouping and a row-count crossover.
  Compare against the quantized paths with packing and scatter included.
  Test a down-output layout that simplifies the existing combine and norm.
  Keep the mixed Flash formats compressed and measure barriers separately.
  See the [routed expert L2 prefetch measurements](expert-prefetch.md).
- **HC** can share input tiles for down and injection. Compare against Lt
  where active. Preserve HC8 unpacking, four stream scales, the current
  fused up/mix and residual write. Check strides and partial tiles.
- **QSA** can consume the Q projection in complete 256-element heads,
  splitting, normalizing and rotating in one epilogue. Check KV positions,
  INT8 scales and selection. Defer small K/V, index, router, PLE and scalar
  products until a neighboring fusion can absorb them.

### 8–9. Decode and vision

Keep one-row GEMV and paired dense TC as controls. Profile 2–8 row
verification separately, including native MTP, DFlash2 and DMTP proposals,
target MMVQ, Q6_K head and rollback. Test reuse of packed weights across rows
before expanding weights to FP16. Measure accepted tokens per window, passes/s
and tokens/s. Flash combine waits on CPU experts and lazy commits overlap.
A shorter GPU kernel may improve capacity under concurrency even if one
slot stays flat. That remains untested.

For large images compare tiled QK and PV with online softmax against the
custom encoder. Preserve the 72-wide head and its 80-wide padded layout.
Check small images separately, where the library products dominate.

## Placement and validation · RTX 4090 at 450 W

- Flash MTP exposed 839.4 ms of H2D over 1,889.2 ms at 8K. At 32K it exposed
  283.4 ms, including 245.5 ms at the tail. Test earlier refill and measure
  overlap again after every faster product. Keep the full pinned mirror.
- Qwen4 DFlash2 fell from 10,240 slots at 32K to 4,609 near 1M. At the latter
  depth it reached 217.4 tok/s versus MTP's 197.9 and plain's 148.9.
  At 524,288 MTP led 294.9 to 276.5. Keep both modes in the comparison.
  Charge workspace against expert residency, KV growth and per-slot buffers.
- Give each candidate a CPU reference, current-kernel parity test and
  microbenchmark on random data and real shapes. Include odd tails, graph
  replay and all fallbacks. Track DRAM, L2, tensor activity, stalls, register
  use, workspace and end-to-end time. Alternate builds ABBA in one session
  with identical placement, then repeat with fresh adaptive placement.
- Require greedy identity for neutral changes. For altered reductions or
  rounding run the [BF16 decode gate](../precision/quality.md) with
  `qwada-bench --quality`, reporting PPL, mean KLD and top-1 against the
  previous build. Start with 20 chunks and use 100 for substantial changes.
  Update both precision pages. Validate sm_86 independently before enabling it.
