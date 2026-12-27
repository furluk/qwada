# Mistral 5 Nano

[简体中文](../zh/models/mistral5-nano.md)

Mistral's [NemoChonk Nano 95B-A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) runs with the same command
as any model: `qwada serve PACK`. What it supports: [models](index.md). Rounding: [precision](../precision/mistral5-nano.md).

## Pack

The engine reads Basalt's pack as published, 55.15 GiB: [jesdga/Mistral-5-Nano-Basalt](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt).
QwAda has no converter for this model.

```sh
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
```

The weights are under Mistral's modified MIT license. Read the checkpoint's `LICENSE.md` for its commercial terms.

## Architecture

The architecture id is `mistral5`; the code is in `src/models/mistral5`, adapted from Basalt.

- **Residual:** three streams, 3,072 wide. Each sublayer reads a normed mix of them and writes its update back.
- **Sublayers:** 72, of which 32 DeltaProduct mixers, 8 sparse attention layers, 28 expert layers and 4 dense MLPs.
- **DeltaProduct:** linear attention with three Householder steps a token. Its state does not grow with the context.
- **Sparse attention:** an indexer scores every earlier position and the attention reads the best 2,048.
- **Experts:** 512 a layer, top-10, without a gate matrix, in a latent of 768 values.
- **Drafter:** the release's MTP block, up to three chained drafts.

## Memory

- **System RAM:** all experts stay in page-locked RAM, 46.2 GiB with the drafter's. The start is refused when that much is not free
  above `--ram-reserve-mib`.
- **VRAM:** 4.3 GiB of dense weights and the conversation, then copies of the most-routed experts in what is left.
  `--expert-cache N` sets their number, and `--vram-reserve-mib` leaves more or less free. The copies are chosen at the start and stay.
  The CPU computes the experts without a copy.
- **Context:** 528 bytes of attention cache and 132 bytes of indexer keys a position in each attention layer. `--kv` takes `fp8`
  (default) or `int8`, the same size.

## Prompts

- **From 192 new tokens** a prompt is read on the GPU alone, in chunks of up to 4,096 tokens and passes of up to eight chunks. Each
  pass copies the experts without a VRAM copy over PCIe once, about 32 GiB, so every read of up to about 8,000 tokens takes the time of
  that copy.
- **Shorter ones** run as decode windows, with the CPU's experts.
- **VRAM:** a long read borrows 2.5 to 5 GiB from the experts' VRAM copies and fills them again before the reply. With too few copies to
  borrow from (`--expert-cache`), every prompt runs as decode windows.

## Chat format

The server writes Mistral's v15 instruct format itself (`serve/models/mistral5.py`); the pack has no chat template.

- **Thinking:** the model always begins with a `[THINK]` block. Reasoning effort is `low`, `high` (default) or `max`; `medium` means
  `high`, and `none` means `low`. Reasoning sent back as `reasoning_content` stays in the prompt.
- **Tools:** calls are `[TOOL_CALLS]name[ARGS]{json}`, several to a reply. A forced `tool_choice` opens the call once the thinking is over.
- **Structured output:** a `json_schema` response format is also stated in the prompt's settings.

## Not implemented

- Images and a second GPU.
- With `--parallel`, a request that repeats or edits an earlier conversation reads it again when another slot holds it.
