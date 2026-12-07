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

Prefill and long-context checks are open.

## Prompt experts

From 6,144 tokens per chunk the routed experts run on the fused int8 kernels (v2) instead of MMQ: int8 activations and H per
32 values, as on [Flash-Next](qwen38-flash-next.md#where-each-stage-rounds). Q4_K's mins add one term per 32 values: the min
times d_x and the sum of H's codes there. Against an FP64 reference, `prefill_fused_iq_test` gives the same relative RMS error
as MMQ, 1.442e-2; fused and MMQ outputs differ by 3.4e-4. Shorter chunks keep MMQ. Greedy output on the bench fixtures is
unchanged; on a 16K and a 40K read it changes from the fifth token, coherent both ways. BF16 quality comparison is pending.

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

- **Verify head:** exact. The 2-bit copy that screens Flash-Next's Q6_K head is built for 2560-wide rows only, so the approximate
  tail ([Flash-Next](qwen38-flash-next.md#two-stage-verify-head)) does not apply.
- **MTP head:** the draft vocabulary's rows of the main head, scored exactly, again without the 2-bit copy.

## Target verification

The target verifier decides which proposals to keep. Greedy output matched `--spec 0` on the bring-up prompts. In FP16 KV
replays with the UD-IQ4_XS pack, both MTP and DFlash2 matched one-token decode on the structured and 16K fixtures, while the
conversation and prose fixtures diverged. Different verification widths can change target rounding.

The DFlash2 serving policy can use one-token verification during rejection streaks. Each retained row still updates the draft
KV so recovery probes use the current context. With INT8 target KV, the greedy conversation fixture can diverge when changes to
the policy alters verification widths.

DFlash2 captures the attention hyper-connection's mixed rows at the inputs to layers 20, 24, 28, 32 and 36 (zero-based).
The drafter uses BF16 weights, intermediate rows and KV, with FP32 accumulation. It re-ranks the target head's 16 highest-scoring
candidates at each draft position. Every proposal must match the target verifier's pick. Committing a window adds only the
retained rows to the draft KV, and restoring a target snapshot rebuilds draft context from subsequent target rows.
The whole draft window is replayed from one captured CUDA graph per draft count: the position and anchor are device scalars
and the sliding attention uses a fixed tile count, so launching the graph does not change any arithmetic.
The draft projections use a warp-per-output-channel kernel that accumulates in FP32 and rounds once to BF16, so its
reduction order differs from a library GEMM.

With UD-IQ4_XS weights and INT8 target KV, the 100-chunk teacher-forced decode gate against the BF16 reference produced identical
per-row results with MTP and DFlash2 on an RTX 4090 at 450 W. PPL was 7.59926 (BF16 reference 7.52568), mean KLD was 0.064408
and top-1 agreement was 89.92%.
