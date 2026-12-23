# CUTLASS audit · kernel map

[简体中文](../zh/benchmarks/cutlass-coverage.md) · [Ranking](cutlass-audit.md) · [Measurements](cutlass-measurements.md)

## Scope

Static inventory at `f5a671a0` across both packs. Counting CUDA entry-point declarations in
`src` and `include`, including shared bodies in `.inc` files, gives 389 occurrences and
379 distinct unqualified names. Names can coincide across namespaces. One template can
instantiate many shapes. Neither count is the number of compiled kernels or of executed launches.
The groups below also cover device functions incorporated in larger kernels.

After excluding startup and encoder warm-up, the timelines matched 158 of those
names (147 on Qwen4, 130 on Flash-Next, 119 shared) and 19 library names. Five
observed source names have multiple declarations. Use the full signature and grid
to disambiguate them. The other 221 source names have no measured timing here.

| Dimension | Qwen4 | Flash-Next |
|---|---:|---:|
| Hidden H / four streams S | 2,048 / 8,192 | 2,560 / 10,240 |
| GDN layers / QSA layers | 30 / 10 | 36 / 12 |
| QKV convolution C / value V | 8,192 / 4,096 | 10,240 / 6,144 |
| GDN value heads A / QSA query heads | 32 / 16 | 48 / 24 |
| HC rank R / FFN width F | 256 / 512 | 320 / 640 |
| Expert count E / picks P | 256 / 8 | 512 / 10 |

## All direct library paths

There are two text and two vision `cublasGemmEx` call sites and one explicit
`cublasLtMatmul` call site. A CUDA symbol containing “cutlass” can also be an internal
library implementation. Attribute it using the host call and adjacent kernels.

For the text path, a row of width K times transposed weights [N,K] produces N FP32
values. M is the current token batch, which can be smaller than the chunk. Unless noted,
the input and weight leading dimensions are K and the output stride is N. Native weights
unpack to FP16 in scratch. BF16 products can unpack HC8 first. Both accumulate in FP32.
Output-row slices preserve the parent stride when scratch cannot hold the whole weight.
The table uses K → N.

| Operation | Current dispatch | Experiment or constraint |
|---|---|---|
| HC down and injection | BF16 S → R and S → 4. Qwen4 can issue both through Lt in 4,096-row tiles at M = 6,143–14,336 | Share input tiles. Preserve four independent stream scales and handle the last tile |
| HC up and final mix | BF16 R → S followed by mix on fallback. Custom up/mix from 33 rows when weights fit | Keep the fused output packing. Compare traffic with an epilogue that also consumes the residual |
| GDN alpha and beta | Two BF16 H → A products, output stride 2A | Pair small outputs and gate math. Check split-K reduction order |
| GDN QKV | FP16 H → C with convolution and SiLU. Custom CUTLASS on eligible rows | Check unaligned tails, scratch reuse and history across chunks |
| GDN gate and output | FP16 H → V and V → H | Feed z directly to output normalization or consume output during HC writeback |
| QSA indexer | BF16 H → 128 and H → 512 | Pair projections. Index selection depends on rounding |
| QSA K and V | Separate FP16 H → 512 products | Group with K normalization, rotation and KV write. Preserve INT8 scales |
| QSA Q and output | FP16 H → 2V and V → H | Fold Q split, normalization and rotation into tiles covering complete 256-element heads |
| Current and look-ahead router | BF16 H → E | Preserve top-P ordering. Include speculative routing misses in the cost |
| Shared expert | BF16 H → 1. Two FP16 H → F, SwiGLU, then F → H | Compute matching gate/up tiles together and store the rounded FP16 activation. Keep the scalar gate separate |
| PLE | Native FP16 or BF16 H → S key, BF16 H → H value, bounded row batches | Share unpacked rows only when input types agree. Include RMS, gating and history |
| Routed expert fallback | Per-expert FP16 H → 2F, SwiGLU, F → H | Compare against resident and streamed quantized paths including unpack and gather costs |
| Native MTP prompt | BF16 HC, Q8 projections use MMQ where supported and FP16 GEMM otherwise | Measure feature and embedding projections and K/V separately |
| DMTP features | Final HC down and mix, layer taps, sidecar projection | Include feature-buffer lifetime and the reduction in available expert slots |
| Vision | FP32 768 → 1,152 patch. BF16 QKV, output, MLP 1,152 ↔ 4,304 and merged projector | Include full 16-pixel patch grid, then a quarter as many merged rows. Compare bias, GELU and residual epilogues |

The large GDN path accepts 16,385–32,768 rows when the count is divisible by 256 or
one less. Short Qwen4 chunks need 4,095–16,384 rows and `(M-1)%256 >= 192`.
Flash-Next needs 8,191–16,384 rows and either at least 12,287 or `(M-1)%2048 >= 1920`.
These are eligibility tests. Scratch, build and projection requirements still apply.
The [parity sweep](context-residency.md#fused-gdn-prefill--rtx-4090-at-450-w) covers the
large grid. It gives no guarantee for intermediate lengths.

## Custom CUDA and fusion boundaries

| Family | Current work | CUTLASS relevance |
|---|---|---|
| Dense TC, GEMV, native MMVQ, BF16 multi-row | One token or a small verify window, paired and single products, quantized activations | Compare a narrow tile only after accounting for packing and inactive lanes |
| IQ and grouped expert kernels | Gate/up, activation, down, routing and scatter. Qwen4 uses IQ4_XS/Q4_K. Flash mixes IQ2_S, IQ3_XXS and IQ4_XS with Q2_0, IQ4_NL and Q5_0 | Group by format and routed rows. Preserve integer block sums, per-block scales and nonlinear lookup tables |
| Prompt MMQ, fused IQ, resident and streamed MoE | Quantize, gather, sort, packed products, split work and fix-ups | Keep compressed weights. Charge group setup, staging and output reduction |
| Decode MoE scheduling, CPU and peer tiers | Route plan, mapped reads, wait/signal, expert exchange and host work | Measure overlap. A faster product cannot remove a host dependency |
| HC8, fused HC, GR norm and post-ops | Four-stream reduction, low-rank projections, residual and packing | Test fusion against the existing fused implementation. Include reductions and writes |
| GDN scan, recurrent and verify commit | State update, segmented or pipelined commit, convolution and normalization | Separate GEMMs from ordered state updates. Rejected speculative rows must leave state intact |
| QSA index and attention | Block scores, top-k, prompt and decode attention, segmented reductions, sparse gathers | Test dense subtiles only. Include KV unpack, sparse selection and online softmax |
| KV, RoPE, PLE and embedding | Cache append, quantization, angles, history, n-gram gathering and post-ops | Fusion neighbors. Keep position, storage format and alignment semantics |
| Native MTP, DFlash2 and DMTP | Draft steps, projection and convolution, context capture, attention, Q4_K and BF16 products, shortlist | Separate proposal costs from target verification. Report accepted rows per window and context storage |
| Logit head, proxy and sampler | Q6_K target on both packs, alternative Q5_K/Q8 heads, candidate scoring, row selection and sampling | Test reuse across rows. Include shortlist misses and full-head fallbacks |
| Verification and graph helpers | Rollback, commit, capture, row maps, staging, cvec, copies, fences and progress | Account for serialized work and graph launch count. No independent GEMM |
| Vision custom stages | Patch finishing, position tables, norms, attention, merge and bias operations | Compare head padding and memory traffic, including the attention join |

Single-GPU IQ4_XS measurements cannot establish performance for peer execution,
other pack formats, alternate KV types, every experimental dispatch or Ampere.
CPU-only work and pure copies are counted as dependencies. The audit does not evaluate
FP8, SSD n-grams, concurrent serving or extended DMTP contexts.
