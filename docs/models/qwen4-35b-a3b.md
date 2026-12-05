# Qwen4-35B-A3B

[简体中文](../zh/models/qwen4-35b-a3b.md)

Runs with the same command as any model: `basalt serve PACK`. What it supports: [models](index.md). Rounding:
[precision](../precision/qwen4-35b-a3b.md).

The architecture is Flash-Next's (`qwen4exp`) at 2048 wide, with 40 layers and 256 experts per layer, top-8. The
[Flash-Next guide](qwen38-flash-next.md) applies to it; this page names what differs.

## Pack

No pack is published. One is built from Unsloth's UD-IQ4_XS GGUF, its vision projector, the checkpoint's BF16 originals and its
drafter: [model file](../model-file.md#qwen4-35b-a3b-pack). The pack is 31.5 GiB, of which the routed experts are 16.3 GiB and the
n-gram table 10.7 GiB.

## Memory

On a 24 GB card the expert cache holds every routed expert until a long context's KV takes part of it (elastic KV); the adaptive tier
then moves the most-routed experts back in. The n-gram table is read from the file or from RAM (`--ple-io`), as for Flash-Next.

## Chat format

Prompts come from Qwen's own chat encoder (`serve/models/qwen4_encoding.py`), chosen when the pack's template writes thinking off
as `<think></think>`. `--chat-template` renders a Jinja template instead. Reasoning effort and the thinking switch:
[sampling](../configuration/sampling.md#thinking).

## Drafting

The drafter comes from the checkpoint: its experts as Q2_0, its draft head over a draft vocabulary of 106,056 tokens. Output is
exactly plain decoding's. `--spec` and `--draft-threshold-scale` work as for Flash-Next.

## Images

The encoder is Flash-Next's with a 2048-wide output, and both models' image processors are the same. An image takes 64 to 4096
image tokens by default; `--vision-max-tokens` raises the limit (the processor's own is 16,384).
