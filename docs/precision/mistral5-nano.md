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
| Image encoder | BF16 | BF16 activations, FP32 sums and residual |

q8_1 activations are int8 codes with one scale per 32 values, made once per product from FP32 rows.

- **Placement:** the GPU and the CPU sum an expert's product in a different order, so a greedy reply can depend on which experts have a
  copy in VRAM. The copies change while the engine runs, so a repeated greedy request can differ. The engine flag `--diag-tier-frozen`
  keeps the starting ones, except those a growing conversation takes the VRAM of.
- **Cells in RAM:** `--kv-resident` moves attention rows byte for byte, and the same kernels read them from either place. It changes a
  result only as any change of the copies does.
- **Window width:** at a fixed placement a row's result does not depend on the rows beside it. Windows of 1, 4 and 16 rows gave the same
  greedy tokens over a 128-token reply.
- **Prompts:** up to 32 new tokens run as decode windows of 16 rows. Longer ones take the prompt path, which rounds differently:
  - The MXFP8 products take their weights widened to BF16, which is exact, and BF16 activations, with FP32 sums.
  - The BF16 matrices take each FP32 activation as the sum of two BF16 values.
  - The routed experts round as in decode. Reads of up to 4,096 tokens leave some to the CPU, and which ones depends on measured speeds,
    so a repeated read can differ in its last bits.
  - The DeltaProduct sums a row's products with the state together before its steps. The state stays FP32.
  - A row can differ in its last bits with the prompt's split into chunks.
- **Images:** the encoder's rows were compared with a float32 computation of the same tower on the CPU, for four generated pictures of
  48 to 726 rows. The cosine averages 0.984 to 0.999 over a picture, and the relative error is 0.03 to 0.20. Some rows of blank areas are
  unstable: they change with the last bits of the input, in the float32 tower with rounded activations as well. Such a row accounts for
  the largest error; without the flip that picture's error is 0.03.

## Quality against the reference

The reference is Basalt's: the release in Mistral's vLLM fork with BF16 activations and KV cache, 417 conversations with their
thinking, top-256 log-probabilities a row
([jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2), `mistral5-nano-preview/`).

Scored on 35 of its conversations in random order, 100,651 tokens with 47,031 assistant rows, through the decode path with `--kv fp8`
on an RTX 4090 at 450 W. The error is a bootstrap over conversations.

| | KLD mean | Same top-1 | PPL ratio |
| --- | --- | --- | --- |
| QwAda, 35 conversations, decode path | 0.0064 ± 0.0006 | 97.16% | 1.0055 |
| QwAda, the same 35, every row computed by the prompt path | 0.0062 ± 0.0006 | 97.19% | 1.0048 |
| Basalt's published figures, all 417 (RTX 5090) | 0.0060 ± 0.0002 | 97.32% | 1.0053 |

Reading the first 60% of a conversation on the prompt path and decoding the rest scores as decoding all of it: KLD 0.0065 against 0.0065
over 6,068 rows of 7 conversations.

The conversation kinds differ in KLD, so the sample's mix matters: Basalt's figures per kind predict about 0.006 for it.
`--kv int8` is not scored. `qwada-bench --quality` does not read this reference; the scores came from a separate program that runs
the same session and computes the same metrics.

## Prompt format

The template's token ids were compared with the reference's: all 417 conversations match up to the end of the first user turn.
