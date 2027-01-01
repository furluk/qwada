# Qwen3.8-Flash-Next

[简体中文](../zh/models/qwen38-flash-next.md)

Runs with the same command as any model: `qwada serve PACK`. What it supports: [models](index.md). Rounding and quality:
[precision](../precision/qwen38-flash-next.md).

## Pack

The QwAda benchmarks use `Qwen3.8-FN-UD-IQ4_XS.basalt`. The [upstream pack repository](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) also provides packs with these `Qwen3.8-FN-` suffixes.

- `NVFP4-DQ6_K` and `NVFP4-DQ8` use NVIDIA's NVFP4 experts with Q6_K and Q8_0 dense projections, respectively.
  Upstream measured lower KLD and slower decode for DQ8. [Precision measurements](../precision/qwen38-flash-next.md#6-bit-dense-projections)
- `UD-IQ1_S`, `UD-IQ1_M`, `UD-IQ2_XS`, `UD-IQ3_XXS`, `UD-IQ4_XS`, `UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL` and `Q8_0`: Unsloth's GGUF types.
- Unsloth's `UD-IQ1_S` GGUF converts as shipped (70.4 GB). One of its layers has IQ2_S gate and IQ2_XXS up rows; every layer runs
  the same fast kernels as the other UD packs.

Sizes are on the card. The layout, and how to build a pack: [model file](../model-file.md).

## Memory

- **Context:** `--max-context`, default 8,192. The KV cache grows with it. `--kv fp16` (default), `int8` (half the VRAM), `q4_0`
  and `k8v4` trade precision for VRAM ([precision](../precision/qwen38-flash-next.md#measured-costs)).
- **Experts:** the main card's cache holds the most routed ones, system RAM the rest, and an adaptive tier moves them as the
  conversation changes ([adaptive tier](../configuration/adaptive.md)).
- **RAM:** before the RAM copy, the checkpoint blocks of every slot are allocated and the RAM of the page-locked prompt buffers
  is held: the PLE rows at the largest chunk, a layer split's hand-offs, the prompt split's weights, hand-offs and staging, and
  the buffer each turn's checkpoint is copied through. Each buffer takes its held RAM when it is made; what none takes goes
  back before the top-up. The copy then leaves `--ram-reserve-mib` free beside the driver's page tracking
  (`RAM floor X GiB of N GiB free` when experts stay on the SSD).
- **Cards:** every card after the main one is an expert tier, up to three. Matched cards may split the layers instead
  ([GPUs](../configuration/gpus.md)).
- **Elastic KV:** with `--max-context` above 32,768 (and not with `--vram-elastic` or a layer split), each session
  backs its first 32,768 cells at start. More cells come from the expert cache when a request needs them, and go back when it does
  not. The experts they displace keep a RAM copy: the lent slots' own, or one copied from the file beside the prompt read. An idle
  conversation's KV moves to RAM after 15 s. The startup line `elastic KV: ...` shows the figures. With `--kv-resident N` a
  session's K/V stops taking VRAM at N cells and the rest is read from RAM; the index keys still grow with the conversation.
  `--kv-resident auto` moves N with the load: 20,480 cells for each working conversation, and more while the experts leave
  VRAM free. When VRAM gets short, the largest K/V shrinks first, without a copy. All of the K/V is also kept in pinned RAM.
  An idle conversation then needs only a copy of its index keys to give back its VRAM: 1.6 GiB of RAM for 1M tokens on Qwen4.
  It keeps its slot, and without that much RAM above `--conversation-cache-min-free-mib` it stays in VRAM.
  With `--kv-ram-mib N` that RAM is N MiB for all slots together: a conversation takes some only when its K/V no longer fits
  in VRAM (one copy at the link's speed), idle ones leave it first, and one it has no room for stays whole in VRAM.

## Long prompts

- `--prefill auto` reads up to 16,384 tokens per chunk (32,768 for NVFP4). In a chunk under 6,144 tokens on one card the CPU
  computes up to 0.6 of the experts that stream, those with the fewest rows (`--prefill-cpu-share`); longer chunks stream them all.
- A fresh part of 32 tokens or fewer goes through decode windows (`--short-read`).
- With several cards, a long prompt can be read as a pipeline over them ([GPUs](../configuration/gpus.md#long-prompts-across-the-cards)).
- Prompts beside decoding slots: [running](../running.md#prompts-beside-decoding-slots).

## Drafting

On when the pack has the MTP drafter. `--spec N` sets the window (default 8: the last accepted token plus up to 7 drafts).
`--spec 0` turns it off. `--suffix-draft` (default 3) also fills a window from an earlier repeat in the context. Output is exactly
plain decoding's ([precision](../precision/qwen38-flash-next.md#drafting-does-not-change-output)). Structured output drafts best
and prose least. `--draft-threshold-scale` (default 1.75) sets how sure the drafts must be: higher drafts less, which pays when the
CPU reads experts from slow RAM. `qwada-probe` measures other values ([probe](../probe.md#suggested-values)).

To try DFlash2, put `config.json` and `model.safetensors` from [IncoAI’s Flash-Next drafter](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) in the same directory. It uses one target stage and serves [parallel slots](#parallel-slots).

```sh
qwada serve PACK --dflash2 /path/to/checkpoint --spec 8 --exp dflash_quant=1
```

Use `--exp dflash_quant=N` to choose which draft weights the loader packs into Q4_K. The same BF16 checkpoint works for every setting.

| N | Q4_K weights |
| --- | --- |
| 0 | None |
| 1 (default) | FFN gate, up and down |
| 2 | Mode 1 plus the context projection, Q/K/V, attention output and convolution coefficient projections |
| 3 | Mode 2 plus both candidate selector codebooks |

All modes keep the draft KV and selector hidden projection in BF16. The target verifies every proposal. This option leaves DMTP unchanged.

## Parallel slots

`--parallel N` (1 to 8) serves N requests at once ([running](../running.md#concurrent-requests---parallel-n)).

## Lossy flags

Off by default. `--relaxed-drafting`, `--route-prior` and `--route-tail-skip` each change output, and each is named in one start
warning. What they do and what they cost: [precision](../precision/qwen38-flash-next.md#relaxed-drafting).

## Limits

- **Two-card idle sleep** can drop the second card's experts until restart (seen at context 8,192 without elastic KV, not at 64K or
  262,144).
