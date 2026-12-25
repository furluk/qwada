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

## Native MTP drafts for DMTP

Each DMTP block starts from its slot's native MTP step. These steps share one working K/V, so they run one after another. The engine
queues all of them before it waits for the first. One launch swaps a slot's K/V pages and stages its inputs. The step's kernels and
arithmetic are the same as for a lone request.

## Checks

`dflash2_batch_parity` compares the projections, the head and the connection read with a double-precision CPU reference on the
models' geometries, and with themselves at fewer rows. Every kernel that takes several blocks must match one block at a time, bit for
bit.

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

Acceptance rates stayed within the spread between runs. Lone requests and Flash-Next with two slots did not change beyond it. All 768
greedy tokens on Qwen4 and all 192 on Flash-Next matched the baseline.
