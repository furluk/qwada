# Draft blocks over several requests

[简体中文](../zh/precision/shared-drafts.md) · [Qwen4](qwen4-35b-a3b.md) · [Flash-Next](qwen38-flash-next.md)

With [`--parallel`](../running.md#concurrent-requests---parallel-n), one captured graph drafts for up to eight slots. A device
table gives every block its own context, position, anchor and draft vocabulary. A lone request runs the same kernels with one block.

## Arithmetic

| Step | Weights | Activations | Sum | Output |
|---|---|---|---|---|
| FFN, and all DMTP block projections | Q4_K, decoded to BF16 | BF16 | FP32 | BF16 |
| Draft vocabulary head | Q6_K, decoded to BF16 | BF16 | FP32 | FP32 |
| DMTP hyper-connection read | BF16 | BF16 after an FP32 norm | FP32 | BF16, the residual stays FP32 |
| Context rows of a shared window | Q4_K or BF16 | BF16 | FP32 | BF16 |

A block of the projection kernel decodes 16 matrix rows once and multiplies them by up to 32 draft rows on tensor cores. Warps split
the matrix row, and their sums are added in warp order. A warp loads its next weights while it computes the current ones. Every slot
scores the same base and added head rows in one launch, and its own context rows in another.

The activations are not quantized to Q8_1. Head logits therefore differ from the target head's in their last bits, which can change
the drafts but not the reply: the target verifies every draft. A row's result does not depend on the number of rows or blocks in the
graph.

Context rows of a lone request and of prompts keep the [Q8_1 projections](draft-projections.md).

## Native MTP drafts

One round drafts for every slot of a window. With native MTP alone it proposes up to seven tokens per slot. With DMTP it proposes the
first one, which starts the slot's block. The round needs INT8 K/V.

1. The first graph computes the draft K/V of every row the window kept and appends each row to its own slot's store.
2. The second graph holds one row per slot, and each step drafts one token for all of them. The next step runs while at least one slot
   wants another draft. A slot that is done keeps its row but writes no K/V, and its further tokens are ignored.

Weights, activations and K/V have the formats of a lone request. The 2-bit copy of the draft head is read once for up to four slots.
Each slot's near-best rows are then scored exactly, as for one slot.

## Checks

`dflash2_batch_parity` compares the projections, the head and the connection read with a double-precision CPU reference on the
models' geometries, and with themselves at fewer rows. Every kernel that takes several blocks must match one block at a time, bit for
bit. `q5k_head_parity`, `q6k_head_parity` and `q80_proxy_parity` check the same for the native MTP pick with up to 16 slots.
`draft_top1_parity` compares the end of a shared step, including the decision to go on, with the host's rule.

| Kernel | Normalized RMS error against the CPU |
|---|---:|
| Q4_K projections | 0.0023–0.0024 |
| Q4_K gate and up with SwiGLU | 0.0028–0.0029 |
| Q6_K head | 0.0017 |
| Hyper-connection read | 0.0022–0.0023 |
| Its injection | 0.0012–0.0018 |

## Timings · RTX 4090 at 450 W, development A/B

The draft head over 40,794 rows, with the weights read from DRAM. Medians of 25 calls. The baseline is the previous seven-column Q8_1
kernel, launched once per slot.

| Width | Draft rows | µs per launch |
|---:|---:|---:|
| 2,048 | 7, baseline | 80.9 |
| 2,048 | 7 | 79.9 |
| 2,048 | 16 | 90.1 |
| 2,048 | 28 | 101.4 |
| 2,560 | 7, baseline | 98.4 |
| 2,560 | 7 | 99.3 |
| 2,560 | 16 | 110.6 |

Qwen4-35B-A3B UD-IQ4_XS on Windows with all experts on the GPU, `--ple-io ram` and `--parallel 4`, against `14bfaf2b`. Tokens per second
of all four requests together, 300 tokens each. Means of three rounds for DFlash2 (two for its baseline) and two for DMTP.

| Drafter | Code | JSON | Prose |
|---|---:|---:|---:|
| DFlash2 | 1,002 → 1,052 | 963 → 1,004 | 766 → 835 |
| DMTP | 845 → 959 | 869 → 974 | 636 → 766 |

Native MTP rounds against `60f50b58`, which drafted one slot after another. The same setup, with Flash-Next UD-IQ4_XS using resident
experts. Tokens per second of all requests together, medians of four runs.

| Model, drafter, slots | Code | JSON | Prose |
|---|---:|---:|---:|
| Qwen4, native MTP, 2 | 688 → 711 | | 577 → 607 |
| Qwen4, native MTP, 4 | 880 → 963 | 1,047 → 1,216 | 698 → 743 |
| Qwen4, DMTP, 4 | 969 → 1,004 | 1,264 → 1,301 | 750 → 783 |
| Flash-Next, native MTP, 4 | 162 → 170 | | 144 → 148 |

The pick for four slots takes 35 µs instead of 87 µs at width 2,048, and 38 µs instead of 122 µs at 2,560 (Q6_K, warm).

Acceptance rates stayed within the spread between runs. Lone requests and Flash-Next with two slots did not change beyond it. All 768
greedy tokens on Qwen4 and all 192 on Flash-Next matched the baseline. With native MTP rounds and fixed expert placement, all 1,200
tokens of eight Flash-Next requests matched too.
