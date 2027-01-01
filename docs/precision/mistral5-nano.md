# Mistral 5 Nano precision

[简体中文](../zh/precision/mistral5-nano.md)

Where Mistral 5 Nano rounds. Method: [quality](quality.md). Guide: [Mistral 5 Nano](../models/mistral5-nano.md).

The release has no BF16 copy of its routed experts: they were trained and published in MXFP4, and the pack holds those bits.

## Where each stage rounds

| Part | Weights | Computed as |
| --- | --- | --- |
| Routed experts | MXFP4 (E2M1 codes, a power-of-two scale per 32 values) | the codes as exact int8 values against q8_1 activations, on the GPU's int8 tensor cores or in the CPU pool |
| DeltaProduct, attention, shared-expert and dense MLP projections, output head | MXFP8 (E4M3 codes, a power-of-two scale per 32 values) | q8_1 activations |
| Routers, latent projections, decay and beta projections, indexer keys, embedding | BF16 | FP32 activations |
| Residual streams, norms, convolutions, DeltaProduct state | FP32 | FP32 |
| Attention cache | FP8 (E4M3, a power-of-two scale per 128 values); `--kv int8`: int8 with an absmax/127 scale | FP32 softmax |
| Indexer scores | FP8 keys and queries | FP16 tensor-core products, which hold every E4M3 value exactly |
| Image encoder | BF16 | BF16 activations, FP32 sums and residual; FP16 queries, keys, values and attention weights |

q8_1 activations are int8 codes with one scale per 32 values, made once per product from FP32 rows.

- **Placement:** the GPU and the CPU sum an expert's product in a different order, so a greedy reply can depend on which experts have a
  copy in VRAM. The copies change while the engine runs, so a repeated greedy request can differ. The engine flag `--diag-tier-frozen`
  keeps the starting ones, except those a growing conversation takes the VRAM of.
- **Output matrices on the CPU:** the CPU adds up each block of 32 hidden values as an exact integer, then the blocks in FP32, in eight
  parts. When only an expert's input matrix is in VRAM, the CPU gets the
  GPU's rounded hidden values as they are.
- **Cells in RAM:** `--kv-resident` moves attention rows byte for byte, and the same kernels read them from either place. It changes a
  result only as any change of the copies does.
- **Window width:** at a fixed placement a row's result does not depend on the rows beside it. Windows of 1, 4 and 16 rows gave the same
  greedy tokens over a 128-token reply.
- **Prompts:** up to 32 new tokens run as decode windows of 16 rows. Longer ones take the prompt path, which rounds differently:
  - The MXFP8 products take their weights widened to BF16, which is exact, and BF16 activations, with FP32 sums.
  - The BF16 matrices take each FP32 activation as the sum of two BF16 values.
  - The routed experts round as in decode. Reads of up to 8,192 tokens leave some to the CPU, and which ones depends on measured speeds,
    so a repeated read can differ in its last bits.
  - The DeltaProduct sums a row's products with the state together before its steps. The state stays FP32.
  - A row can differ in its last bits with the prompt's split into chunks, and between builds with and without CUTLASS: both decide
    in which order the sums are added up.
- **Images:** the encoder's rows were compared with a float32 computation of the same tower on the CPU, for three generated pictures of
  256 to 1,705 cells. The cosine averages 0.990 to 0.996 over a picture. The relative error is 0.07 to 0.11, and that of the median row
  0.007 to 0.014. Some rows of blank areas are unstable: they change with the last bits of the input, and make up most of the error. The
  float32 tower with its activations rounded to BF16 is as far away: 0.07 to 0.13, and 0.007 to 0.013.

## Quality against the reference

The reference is Basalt's: the release in Mistral's vLLM fork with BF16 activations and KV cache, 417 conversations with their
thinking, top-256 log-probabilities a row
([jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2), `mistral5-nano-preview/`).

Scored through the decode path by [`qwada-bench --quality`](quality.md#against-whole-conversations), 16 rows a window, on an RTX 4090
at 450 W. The errors are a bootstrap over conversations.

| | Conversations | Rows | KLD mean | Same top-1 | PPL ratio |
| --- | --- | --- | --- | --- | --- |
| QwAda, `--kv fp8` | all 417 | 491,059 | 0.0059 ± 0.0002 | 97.34 ± 0.06% | 1.0052 ± 0.0002 |
| Basalt's published figures (RTX 5090) | all 417 | – | 0.0060 ± 0.0002 | 97.32% | 1.0053 |
| QwAda, `--kv fp8` | 110 | 136,323 | 0.0059 ± 0.0003 | 97.33 ± 0.10% | 1.0054 ± 0.0004 |
| QwAda, `--kv int8` | the same 110 | 136,323 | 0.0053 ± 0.0003 | 97.42 ± 0.10% | 1.0049 ± 0.0004 |

On the same rows `--kv int8` is closer to the reference than `fp8`: KLD lower by 0.0005 ± 0.0001.

Every row computed by the prompt path instead scores the same within the error: 0.0062 against 0.0064 over 35 conversations.

Reading the first 60% of a conversation on the prompt path and decoding the rest scores as decoding all of it: KLD 0.0065 against 0.0065
over 6,068 rows of 7 conversations.

## Prompt format

The template's token ids were compared with the reference's: all 417 conversations match up to the end of the first user turn.
