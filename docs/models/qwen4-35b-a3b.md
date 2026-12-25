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

The bundled MTP drafter comes from the checkpoint. Its experts use Q2_0, and its draft head covers 106,056 tokens.
`--spec` and `--draft-threshold-scale` work as for Flash-Next.

To use DFlash2, download `config.json` and `model.safetensors` from the RadixArk checkpoint into one directory and pass it to the server. [RadixArk Qwen4-35B-A3B-DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

```sh
qwada serve PACK --dflash2 /path/to/checkpoint
```

Use `--exp dflash_quant=N` to choose which draft weights the loader packs into Q4_K. The same BF16 checkpoint works for every setting.

| N | Q4_K weights |
| --- | --- |
| 0 | None |
| 1 (default) | FFN gate, up and down |
| 2 | Mode 1 plus the context projection, Q/K/V, attention output and convolution coefficient projections |
| 3 | Mode 2 plus both candidate selector codebooks |

All modes keep the draft KV and selector hidden projection in BF16. The target verifies every proposal. This option leaves DMTP unchanged.

DFlash2 uses one target stage and serves [parallel slots](../running.md#concurrent-requests---parallel-n). `--spec` sets the verification-width cap from 2 to 8, defaulting to 8.
Each draft proposes its whole block, up to the cap and the remaining reply and context. Each proposal carries a confidence:
its share of the selector's candidate scores. DFlash2 and DMTP learn acceptance rates by confidence and verify a prefix
while its joint acceptance probability meets the threshold. Recent windows supply both the committed tokens per millisecond
and the added milliseconds per verified token. Their product sets the threshold, capped at 0.7 so a slow wide window
cannot suppress all drafting. The threshold is 0.3 when recent widths vary too little to estimate the cost or the estimate
is nonpositive. After five drafted windows in a row whose first proposal missed, drafting alternates with single-token decode
until a drafted window lands. The target verifies every retained proposal. Width can affect [rounding](../precision/qwen4-35b-a3b.md).
The draft has a 2,048-token BF16 KV window and uses the target's embedding. Of the target's output head it scores only the MTP
draft vocabulary's 40,282 base rows, its 65,774 added rows during the 32 windows after one of their tokens, and up to 512 rows for
the request's tokens outside that vocabulary: the latest 384 of the prompt's, then the reply's as they appear. With the n-gram
table on disk, the next verification waits for the proposals' rows; `--ple-io ram` avoids that wait. The target keeps its
configured `--kv` format.

To try DMTP for text, download its `config.json` and `model.safetensors` into a separate directory and pass that directory to
`--dflash2`. Use a target pack containing native MTP. MTP proposes the first token, and the DMTP checkpoint proposes up to six
more in parallel. [Piggy12 Qwen4-35B-A3B DMTP](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp)

```sh
qwada serve PACK --dflash2 /path/to/dmtp-checkpoint
```

DMTP serves [parallel slots](../running.md#concurrent-requests---parallel-n) too. Each slot keeps its own text prefix, 4 KiB of VRAM a
token, and a slot whose prefix does not fit falls back to native MTP alone. DMTP quantizes its large projections to Q4_K when it loads and scores the same head rows as DFlash2. The window rule
rates MTP's proposal by its probability, with acceptance rates learned apart from the block's.

To try skipping DMTP's parallel proposals when the first proposal looks unlikely, set `--exp dmtp_min_prob=0.9`.
Below that native MTP probability the window keeps only the native proposal available for verification.
The default is 0 (disabled). This can save draft time on prose at the cost of missing some longer accepted prefixes.

The target's `--max-context` can exceed the DMTP position limit. All eight query rows must fit within both the checkpoint's
`max_position_embeddings` and the engine's supported 262,144 positions. Beyond that point, after a restore without the
full prefix, or for requests with images, the engine uses one native MTP proposal per window. With CUDA virtual memory
management, full-attention KV and scratch buffers grow on demand and release unused pages for shorter requests.
To preserve the full text prefix across conversation switches, enable [`--exp dmtp_cache=1`](../running.md).

## Images

QwAda has not implemented video input for Qwen4-35B-A3B.

The encoder is Flash-Next's with a 2048-wide output, and both models' image processors are the same. An image takes 64 to 4096
image tokens by default; `--vision-max-tokens` raises the limit (the processor's own is 16,384).
