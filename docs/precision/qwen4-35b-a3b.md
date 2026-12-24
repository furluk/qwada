# Qwen4-35B-A3B precision

[简体中文](../zh/precision/qwen4-35b-a3b.md)

Where Qwen4-35B-A3B rounds. Method and reference: [quality](quality.md). Guide: [Qwen4-35B-A3B](../models/qwen4-35b-a3b.md).

It runs Flash-Next's kernels at its own widths: each stage rounds as on [Flash-Next](qwen38-flash-next.md#where-each-stage-rounds),
and this page names what differs. The measurements below come from Qwen4's bring-up in Adamant on an RTX 4090 at 450 W. Geometry: 2048 hidden, 4 hyper-connection streams,
40 layers (30 GDN, 10 QSA), 256 experts, top-8.

## Quality

Against [the BF16 reference](quality.md#the-bf16-reference): 100 chunks, T 3, int8 KV, resident experts, through the decode
path. Base PPL 7.5257 on the scored rows.

| The same UD-IQ4_XS weights | PPL | Mean KLD | Same top-1 |
|---|---|---|---|
| llama.cpp (`llama-perplexity --kl-divergence`) | 7.5792 | 0.0666 | 89.84% |
| Adamant pack | 7.5865 | 0.0637 | 89.91% |

Long-context quality beyond the prompt checks below remains unmeasured.

## Prompt experts

The [compact scratch layout](qwen38-flash-next.md#prefill-scratch) also applies to native
IQ4_XS/Q4_K experts. Resident MMQ reuses the down output space for gate and up projections.
The early fused path shares the routing table storage and quantized hidden buffer with MMQ.
The [grouped weight buffers](../benchmarks/progressive-refill.md#smaller-expert-loans) reuse dense projection scratch.
Use `--exp prefill_compact=0` to opt out.

In a development A/B of hidden buffer sharing on an RTX 4090 at 450 W with CUTLASS, DFlash2, a full pinned mirror
and RAM n-grams, all 10,240 experts stayed resident. A 6,145-token prompt saved 93 MiB.
Across 32 pairs at 2,048–16,384 tokens, prefill measured 16,632.9 → 16,626.0 tok/s.
Decode measured 5.522 → 5.547 ms/window and 181.11 → 180.28 passes/s. All 384 greedy
tokens matched. Each group of four pairs used one warm-up followed by ABBA/BAAB,
with adaptive swaps and suffix drafting off.

Reusing down output space saved another 25 MiB at 6,145 tokens. In a development A/B
on the RTX 4090 at 450 W with the same settings, all experts remained resident. Across
20 pairs at 2,048–16,384 tokens, prefill measured 16,857.0 → 16,863.7 tok/s. Decode
measured 5.486 → 5.519 ms/window and 182.27 → 181.20 passes/s. All 240 greedy tokens matched.

From 6,144 tokens per chunk the routed experts run on the fused int8 kernels (v2) instead of MMQ: int8 activations and H per
32 values, as on [Flash-Next](qwen38-flash-next.md#where-each-stage-rounds). Q4_K's mins add one term per 32 values: the min
times d_x and the sum of H's codes there. Against an FP64 reference, `prefill_fused_iq_test` gives the same relative RMS error
as MMQ, 1.442e-2; fused and MMQ outputs differ by 3.4e-4. Rounding can change greedy output.

Shorter chunks use MMQ by default. The tuned example enables `--exp qwen4_early_fusion=1` for Qwen4 only.
This starts fusion at 2,048 tokens **per prefill chunk** on one GPU with the full 256-expert, top-8 geometry and
native formats supported by both paths at every layer. The scratch layout and staging capacity stay unchanged.
Remove the model's `exp` entry or set `qwen4_early_fusion=0` to restore the default threshold.

Development comparison on an RTX 4090 at 450 W, UD-IQ4_XS, int8 KV, 10,240 fixed expert slots and RAM n-grams.
Each cell shows default / early fusion. The same 20 WikiText-2 passages of 4,096 tokens were scored against BF16
after each prefix through teacher-forced decode windows of three tokens. The scored suffixes overlap.

| Prefill tokens | Scored rows | PPL | Mean KLD | Same top-1 as BF16 |
|---|---|---|---|---|
| 2,048 | 40,940 | 6.1307 / 6.1310 | 0.04278 / 0.04291 | 91.71% / 91.60% |
| 3,072 | 20,460 | 5.9463 / 5.9551 | 0.04107 / 0.04150 | 92.06% / 91.90% |
| 3,840 | 5,100 | 5.6837 / 5.6906 | 0.03506 / 0.03417 | 92.24% / 92.51% |

For prefill chunks below 2,048 tokens, QwAda groups routed rows on the GPU by default when the full
expert cache is resident on one GPU and the layer uses IQ4_XS gate/up and Q4_K down weights. MMQ then processes
the layer in one launch per product. Use `--exp qwen4_resident_mmq=0` to restore host grouping.
With partial residency, short MMQ chunks can [read staged weights directly](../benchmarks/selective-prefill.md#short-mmq-chunks)
without changing grouping, weight bytes or reduction order.

Each tile now accumulates the whole dot product. The host path can split a reduction across blocks in a partially
filled batch of experts. This changes FP32 rounding and can change greedy output. On an RTX 4090 at 450 W,
`qwada-bench --quality 100` with 10,240 fixed slots, INT8 KV, RAM n-grams and 256 prefill tokens per WikiText-2
chunk gave PPL 7.58655 / 7.58466, mean KL divergence 0.0636605 / 0.0636573 and BF16 top-1 agreement
89.91% / 90.00% (off / on). The two paths chose different top tokens on 1,400 of 25,500 teacher-forced rows.

When the prompt fits in one chunk below 2,048 tokens, all layers use resident MMQ and the KV cache is on
the GPU, QwAda runs the first two layers directly and captures each subsequent pair in a single-use CUDA graph.
This changes launch scheduling only. Use `--exp qwen4_prefill_graph=0` to keep GPU grouping and launch layers directly.

By default, chunks of 6,143–14,336 rows run the hyper-connection down and injection projections
together in blocks of 4,096 rows. Use `--exp qwen4_hc_tiles=0` to disable tiling for both
normalization and projections. The last prompt token can be handled by
decode. The down weights unpack once per layer half. Both products use BF16 inputs and FP32
accumulation. cuBLASLt selects algorithms for the full chunk to preserve the reduction order.
When a residual update can fuse with the next normalization, each tile performs that update
immediately before its projections. The expert combine keeps the original indices into the full
expert output. It stores the down result separately until all expert rows have been read.
If tiling fails, the engine completes any pending residual updates once and projects the full
normalized input. Eligible larger chunks use [fused CUTLASS projections](hc-cutlass.md) by default in CUTLASS builds.

On an RTX 4090 at 450 W, `prefill_hc_pair_test` matched the original FP32 outputs bit for bit with
both BF16 and compressed down weights. Tiling just the projections matched 28 paired Qwen4 DFlash2
continuations at 6,144–13,520 input tokens. Adding tiled normalization matched all 48 warmed pairs
at 6,144–14,336 tokens. A separate build matched all 384 greedy tokens across 24 prompts.
Forcing fallback partway through tiling also matched all 192 tokens across 12 prompts.
Library choices can differ across devices and CUDA versions.
The usual 256-token quality prefill falls outside this range.

With cuBLAS, Qwen4 projects GDN queries, keys and values in batches of 768 rows immediately
before the convolution on eligible chunks. Use `--exp qwen4_gdn_tiles=0` to disable batching.
The gate projection runs first. QKV weights
unpack once to FP16 and each product accumulates in FP32. The last batch absorbs any short
tail. Batch boundaries preserve the 16-token recurrence grid and state order.

Batching only applies to chunks of 4,095–16,384 rows ending within the last 64 rows
of a 256-row block, including the block boundary. Elsewhere cuBLAS can select a different
reduction. An unrestricted prototype changed the state at 4,609 rows. On an RTX 4090 at
450 W with CUDA 13.3, `gdn_chunk_parity_a3b` matched the scan output, state and convolution
history bit for bit at all eight tested eligible lengths. The warmed DFlash2 comparison
matched all 28 continuations. The final build matched all 224 greedy tokens on 14 prompts.
Check parity again on other devices and library versions.

The [CUTLASS build](../benchmarks/full-mirror.md#cutlass-gdn-prefill) fuses QKV, four-tap convolution and SiLU
for 4,095–32,768 rows in batches of 1,024. The [full height](../benchmarks/gdn-reductions.md) selects one FP32
sum or two alternating sums matching cuBLAS. Pairing 32-channel panels preserves the order of both sums.
Each tile saves three trailing rows to finish tile boundaries and update history. FP16 inputs, recurrence and
scratch allocation stay unchanged. Use `--exp qwen4_cutlass=0` for cuBLAS with the batching rules above.
The [fused gate](../benchmarks/gdn-gate.md) selects its reduction independently and keeps cuBLAS
at 4,097–4,224 and 4,353–4,416 rows.

On an RTX 4090 at 450 W with CUDA 13.3 and CUTLASS 4.9.0, `gdn_chunk_parity_a3b`
matched the reference output, state and history bitwise at all 37 tested heights.
Maximum absolute and relative convolution errors against sampled CPU double results
were 1.03e-6 and 1.68e-5 for one sum and 5.67e-7 and 7.33e-5 for two sums.

With [partial GPU caching](../benchmarks/full-mirror.md), using spare VRAM by default changes which
experts need staging. On an RTX 4090 at 450 W with 4,500 fixed slots, full pinned mirror, INT8 KV and
RAM n-grams, `qwada-bench --quality 20` (T 3) produced identical scores on all 5,100 rows with the
option off and on. PPL was 7.42894, mean KL divergence 0.0624616 and BF16 top-1 agreement 89.75%.
Plain greedy decode matched all 600 tokens over 25 requests through 8K. A separate DFlash2 test
including million-token context matched 17 of 25 continuations. See [target verification](#target-verification)
for a controlled replay. The short quality test does not establish long-context quality.

Reusing predicted expert slots changes the staging footprint. With the same 4,500-slot setup
on the RTX 4090 at 450 W, all 5,100 BF16 comparison rows matched the separate buffers exactly.
Plain greedy decode matched all 600 tokens. The [elastic KV replay](../benchmarks/full-mirror.md)
also checks live DFlash2 continuations after a million-token prompt.

## QSA prefill scratch

CUTLASS builds can [fuse query projection, normalization and rotation](qsa-projection.md) in either layout.
With the compact layout, QSA projects the full queries after block selection. The indexer
and full queries share storage within each prefill instance. Selection scores reuse the
completed KV and indexer appends. The fallback attention kernel releases its scratch before
the output gate runs. Selection, projection batch sizes and arithmetic stay unchanged at a
fixed chunk length. Use `--exp prefill_compact=0` to disable the compact layout.

In a development A/B on an RTX 4090 at 450 W with CUTLASS, DFlash2, RAM n-grams and a full
pinned mirror, QSA reuse saved 202.1 MiB at 4,096 tokens and 132.6 MiB at 8,192. With all
10,240 experts resident, 20 pairs at 2,048–16,384 tokens measured 16,847.2 → 16,871.9
prefill tok/s. Decode measured 5.502 ms/window in both runs and 181.77 → 181.74 passes/s.
All 240 greedy tokens matched. The forced attention fallback and a 36,864-token prompt
also matched in separate checks.

On the same RTX 4090 at 450 W, restoring a 1,023,483-token checkpoint left 4,615–4,630
GPU expert slots for follow-ups. Four alternating pairs each at 512, 2,048, 4,096, 6,145
and 8,192 new tokens measured 7,550.0 → 7,655.3 prefill tok/s, faster in 19 of 20 pairs.
At 4,096 new tokens, the loan shrank from 443 to 319 slots. All 240 greedy tokens matched.
Decode took 12.766 → 12.864 ms/window (78.33 → 77.74 passes/s) over 113 → 114 windows.
Each reply was limited to 12 tokens. Adaptive swaps and suffix drafting were off.

## The UD-IQ4_XS pack

| Tensor | Format |
|---|---|
| Routed experts | IQ4_XS gate and up, Q4_K down, the GGUF's blocks byte for byte |
| Shared expert, QSA projections, GDN out | Q8_0 |
| GDN qkv and gate | Q5_K, split from the GGUF's merged `attn_qkv_gate` |
| Router, shared expert's gate | BF16: the GGUF's F32 values, each exactly a BF16 value |
| Indexer, PLE key and value | BF16 as stored |
| Hyper-connection matrices, GDN alpha and beta | BF16: the checkpoint's originals (`--form-source`), taken where the GGUF's Q8_0 and Q6_K values agree with them |
| Token embedding, output head | Q5_K, Q6_K |
| N-gram table | IQ4_NL, as shipped |

Without `--form-source` the converter refuses the GGUF's quantized hyper-connection and GDN alpha and beta tensors unless
`--compat-bf16` is given; that converts their quantized values instead.

## Heads

- **Verify head.** The [Q6_K head](q6k-head.md) scores every row exactly for each required pick. The 2-bit copy used to screen Flash-Next's Q6_K head is built for 2560-wide rows only,
  so the approximate tail ([Flash-Next](qwen38-flash-next.md#two-stage-verify-head)) does not apply.
- **MTP head:** the draft vocabulary's rows of the main head. Its 40,282 base rows are screened by a 2-bit copy, as Flash-Next's
  draft head: every row is scored from the copy, the rows within 5 of the best approximate score (at most 64) are rescored
  exactly, and the exact best is the draft. Its probability keeps the copy's approximate terms for the other rows, so it can
  differ from the exact head's by a few percent and change where the chain stops. For 32 windows after a token only the added
  rows hold, all 106,056 rows are scored exactly. Drafts only propose ([target verification](#target-verification)); greedy
  output on the bench fixtures is unchanged.

## Target verification

The target verifier decides which proposals to keep. Greedy output matched `--spec 0` on the bring-up prompts. In FP16 KV
replays with the UD-IQ4_XS pack, both MTP and DFlash2 matched one-token decode on the structured and 16K fixtures, while the
conversation and prose fixtures diverged. Different verification widths can change target rounding.
The DFlash2 serving policy can use one-token verification during rejection streaks. Each retained row still updates the draft
KV so recovery probes use the current context. With INT8 target KV, the greedy conversation fixture can diverge when changes to
the policy or the draft weights alter verification widths.

The [window rule](../models/qwen4-35b-a3b.md#drafting) for DFlash2 and DMTP estimates cost and throughput over the same
recent windows. It limits the acceptance threshold so a slow window cannot exclude even the most confident proposals.
This changes the widths the target sees. Verification, acceptance and target arithmetic are unchanged.

On an RTX 4090 at 450 W with UD-IQ4_XS, INT8 KV and all experts on the GPU, the 20-chunk BF16 comparison at width 3
matched two replays of recorded DFlash2 widths (1,967 and 1,503 windows). All 5,100 scored rows were byte-identical,
with PPL 7.44132, mean KLD 0.063115 and 89.86% top-1 agreement. The replays force the reference tokens and isolate
window width. They do not exercise changes in expert placement during generation.

With 4,500 fixed slots, a full mirror and adaptive swaps and PCIe balancing disabled, the host splits
distinct cache misses across the whole verification window. Changing its width can move an expert
between CPU and GPU for the same token. The two paths round differently.

Development replay on an RTX 4090 at 450 W with INT8 KV and DFlash2, including a 1,023,483-token prefix:

- Replaying the widths recorded with spare VRAM off after enabling it matched all 600 greedy tokens,
  their target logit hashes and 1,832 draft proposals and confidences. Only widths were replayed.
- With live timing, 10 of 25 requests changed widths. Nine first changed logits at the first different
  width. Three later changed tokens. The proposals still matched at the first width change in all ten.
- With spare VRAM enabled, compare width 1 against up to 4 after the first window on 12 fresh prompts
  (257–8,192 tokens). Mixed routing changed logit hashes on all 12 and greedy tokens on seven.
  Assigning all misses to the CPU or all to the GPU matched 288 of 288 logit hashes across widths
  within each routing mode. These controls isolate routing and do not measure throughput.

With [early ring refill](../benchmarks/progressive-refill.md#early-ring-refill) on an RTX 4090 at 450 W,
eight pairs of 192-token replies extended a 1,023,483-token checkpoint. Replaying the first request's
verification widths on the second matched all 1,536 greedy tokens and target logit hashes across both orders.

DFlash2 captures the attention hyper-connection's mixed rows at the inputs to layers 20, 24, 28, 32 and 36 (zero-based).
The drafter keeps its intermediate rows and KV in BF16. At load time it packs the FFN gate, up and down weights from the BF16
checkpoint into Q4_K before sizing the GPU expert cache. These projections use Q8_1 inputs, FP32 accumulation and BF16 output.
At each draft position it re-ranks the 16 highest-scoring candidates among the target head rows it scores
([drafting](../models/qwen4-35b-a3b.md#drafting)); each row's logit has the whole head's bits. Every proposal must match the target
verifier's pick. Committing a window adds only the retained rows to the draft KV, and restoring a target snapshot rebuilds
draft context from subsequent target rows.
The draft window is replayed from one captured CUDA graph per draft count. Each graph runs the anchor and the requested
proposal rows. Causal attention and convolutions give the same prefix as the full block. The position and anchor are device
scalars, and sliding attention uses a fixed tile count. The graph sorts the scored logits in parallel to get the top 16,
breaking ties by the lower row; the base rows come first, in token-ID order.
The BF16 draft projections run on tensor cores with BF16 inputs and FP32 sums. Each block takes eight output channels and its
eight warps split the inputs. The warps' sums are added in warp order and rounded once to BF16, so the reduction order differs
from a library GEMM. A row's outputs do not depend on the other rows. Longer prompt projections tile the rows into groups of up
to eight. Against the previous warp-per-channel kernel, at most 14 of the 4,096 to 20,480 outputs at each drafter shape differ
(`dflash2_parity`). The [quality gate](quality.md#the-gate) does not use the drafter's output. On the RTX 4090 at 450 W, greedy
DFlash2 and DMTP output on the bench fixtures did not change.

With UD-IQ4_XS weights and INT8 target KV, the 100-chunk teacher-forced decode gate against the BF16 reference produced identical
per-row results with MTP, BF16 DFlash2 and Q4_K FFN DFlash2 on an RTX 4090 at 450 W. PPL was 7.59926 (BF16 reference 7.52568),
mean KLD was 0.064408 and top-1 agreement was 89.92%. The greedy conversation fixture first diverged from BF16 DFlash2 at
token 212 with the same INT8 target KV.

The [optional DFlash2 modes](../models/qwen4-35b-a3b.md#drafting) also allow BF16 FFN weights or packing more matrices.
In mode 3 each 256-element selector entry occupies one 144-byte Q4_K block. The selector unpacks only the predecessor
and candidate entries it needs. This saves 174.3 MiB across the two codebooks compared with BF16.

## DMTP

DMTP uses the first native MTP proposal and its head input. A rank-256 linear residual conditions the second draft input row.
The [MTP probability threshold](../models/qwen4-35b-a3b.md#drafting) can skip the parallel draft. Retained target rows still update
the prefix. Verification widths and expert placement can change. Target verification and acceptance rules stay the same.
The draft attends over all eight query rows. The first four layers use a 2,048-token left window and the last reads the whole
committed prefix. The text path uses the first 64 dimensions of each 256-dimensional Q/K head for NeoX rotary encoding.
The target feature taps use the attention mixes at layers 1, 11, 21 and 31 (zero-based) and the final head mix.
[Full prefill chunks](../benchmarks/dmtp-prefill.md) retain all five BF16 taps. Chunk boundaries can change rounding.
Within each chunk, exact Q4_K projections batch up to 256 tokens in groups of eight, preserving the Q8_1 blocks and
FP32 reduction order. Local layers skip whole groups that the same append would overwrite. The last layer keeps every row.

Growing KV and scratch preserves the prefix and recaptures draft graphs. If the query block exceeds the
[draft position limit](../models/qwen4-35b-a3b.md#drafting), the target verifies proposals from native MTP alone.

The target feature, attention, convolution-coefficient and FFN projections use Q4_K weights, Q8_1 inputs, FP32 accumulation
and BF16 output. The residual conditioner, selector and hyper-connection projections retain BF16 weights. The hyper-connections
use QwAda's FP32 activation path. K and V are BF16. Packed draft weights occupy about 433 MiB, down from about 684 MiB in BF16,
before KV, scratch buffers and native MTP state.

Both conditioner projections use the BF16 kernel directly. The teacher-forced gate bypasses drafting, so also check
`qwada-bench -t struct --logs run --spec 8 --suffix-draft 0` with the DMTP checkpoint and a fresh prompt. In `run/draft.log`,
skip the first window, which can include prompt rows. Look for a later `W` line with at least 2 in the third field
(accepted drafts), confirming acceptance beyond native MTP. On the RTX 4090 at 450 W with UD-IQ4_XS, INT8 KV
and all experts on the GPU, the structured fixture averaged 7.6 committed tokens per window.

On the RTX 4090 at 450 W, with UD-IQ4_XS weights and INT8 target KV, DMTP matched DFlash2 byte for byte across the 100-chunk
teacher-forced gate. PPL was 7.59926 (BF16 reference 7.52568), mean KLD was 0.064408 and top-1 agreement was 89.92%.

## Draft kernels

DFlash2 and DMTP stage shared keys and values for a pair of query rows and use BF16 tensor cores with FP32 accumulation.
Softmax uses FP32, with each probability split into two BF16 terms for the value product. Tile results merge in FP32
and round to BF16. The tile layout and reduction order can change draft logits.

Q4_K projections convert BF16 inputs directly to Q8_1 and round their outputs to BF16 in the projection kernel.
The fused SwiGLU conversion keeps the BF16 rounding before quantization. DMTP shares the quantized activations across
its query/key/value and attention-gate projections, and across the five sets of context key and value projections.

The [Q4_K draft projections](draft-projections.md) share Q8_1 inputs and scaled activation sums across output rows.
This includes partial windows for the DMTP feature and context KV projections. A 512-input row fits in one warp.
The kernels preserve the FP32 reduction order and match the generic projection's BF16 output bit for bit.

For six and seven columns the Q6_K draft vocabulary head uses one warp per mapped row. Each column matches the generic
mapped-row kernel bit for bit, including negative infinity for unused rows.

With UD-IQ4_XS weights and INT8 target KV on the RTX 4090 at 450 W, both optimized drafters matched their previous
per-row results across the 100-chunk teacher-forced gate. PPL was 7.59926 (BF16 reference 7.52568), mean KLD was
0.064408 and top-1 agreement was 89.92%.
