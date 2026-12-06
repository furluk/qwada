# Qwen4-35B-A3B

[简体中文](../zh/models/qwen4-35b-a3b.md)

Runs with the same command as any model: `qwada serve PACK`. What it supports: [models](index.md). Rounding:
[precision](../precision/qwen4-35b-a3b.md).

The architecture is Flash-Next's (`qwen4exp`) at 2048 wide, with 40 layers and 256 experts per layer, top-8. The
[Flash-Next guide](qwen38-flash-next.md) applies to it; this page names what differs.

## Pack

The Quick Start builds the benchmark pack locally from Unsloth's UD-IQ4_XS GGUF and vision projector, plus the checkpoint's BF16
originals and drafter. The pack is about 31.5 GiB, including 16.3 GiB of routed experts and a 10.7 GiB n-gram table. [Build the model pack](../model-file.md#qwen4-35b-a3b-pack)

## Memory

As the KV cache grows, elastic KV can borrow expert slots and the adaptive cache prioritizes the most-routed experts.
The number of experts that fit on the GPU depends on the pack, context and available VRAM.
The n-gram table can be read from disk or preloaded into RAM with `--ple-io ram`.

## Chat format

Prompts come from Qwen's own chat encoder (`serve/models/qwen4_encoding.py`), chosen when the pack's template writes thinking off
as `<think></think>`. `--chat-template` renders a Jinja template instead. Reasoning effort and the thinking switch:
[sampling](../configuration/sampling.md#thinking).

## Drafting

The drafter comes from the checkpoint: its experts as Q2_0, its draft head over a draft vocabulary of 106,056 tokens. Output is
exactly plain decoding's. `--spec` and `--draft-threshold-scale` work as for Flash-Next.

## Images

QwAda has not implemented video input for Qwen4-35B-A3B.

The encoder is Flash-Next's with a 2048-wide output, and both models' image processors are the same. An image takes 64 to 4096
image tokens by default; `--vision-max-tokens` raises the limit (the processor's own is 16,384).
