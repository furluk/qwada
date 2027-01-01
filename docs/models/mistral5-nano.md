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
- **Drafter:** the release's MTP block, up to three chained drafts. It chooses among the 65,536 lowest token ids and the latest 4,096
  others that conversations used. The model checks every draft over the whole vocabulary.

## Memory

- **System RAM:** all experts stay in page-locked RAM, 46.2 GiB with the drafter's. The start is refused when that much is not free
  above `--ram-reserve-mib`.
- **Output matrices by columns:** the load turns the experts' output matrices from rows into columns. Most hidden values are zero, so the
  CPU reads only the columns it needs. The GPU's kernels read the same bytes.
- **Input matrices in units of 32 rows:** the load puts a unit's scales first, then its codes, so the GPU's kernels copy them in aligned
  pieces. The CPU reads the same bytes.
- **VRAM:** 4.3 GiB of dense weights and the conversation, then copies of the most-routed experts in what is left.
  `--expert-cache N` limits them to the size of N experts, and `--vram-reserve-mib` leaves more or less free. The CPU computes the experts
  without a copy.
- **Two copies an expert:** its input and output matrices are copied separately. The CPU computes an output matrix quickly, as it
  reads few of the columns, so VRAM goes first to the input matrices of more experts. The GPU computes those and hands the hidden values
  to the CPU for the rest.
- **The copies follow the conversation:** a read of up to 8,192 tokens leaves the experts it copied in where unused ones were, and up to
  32 matrices are exchanged beside each decode window. An expert's worth is its recent use, with the shipped ranking as a start. The
  drafter's experts always stay.
- **Context:** up to 1,048,576 tokens. A position takes 6.4 KiB over all layers: 5.1 KiB of attention rows and 1.3 KiB of indexer keys.
  `--kv` takes `fp8` (default) or `int8`, the same size.
- **Elastic K/V:** a conversation takes VRAM as it grows, 4,096 positions at a time, from the least used experts' copies. They get it
  back beside the next windows once a shorter conversation has the slot, or before a read that needs it for longer passes.
- **Rows in RAM:** with `--kv-resident auto`, a conversation in use keeps the attention rows of its newest 131,072 positions in VRAM.
  Older rows move to pinned RAM. So do all rows of a conversation of 16,384 positions or more once the others have run 1,024 windows
  without it. The GPU reads the few rows it picks from there, and the result is the same. The indexer keys of a conversation in use stay in VRAM.
- **Many long conversations:** when VRAM runs short, a prompt's older rows go straight to the pinned RAM. A conversation then needs VRAM
  only for its keys, 1.3 GiB for 1,048,576 positions, and few experts keep a VRAM copy.
- **How much of each:** `--kv-resident N` keeps N positions instead. `--kv-ram-mib` limits the pinned RAM. Without it, there is room for
  every slot's whole context, 5.1 GiB for 1,048,576 positions.
- **Long reads:** a read of at least one token for every 50 whose rows wait in RAM first brings those rows back to VRAM, as
  far as there is room. The rows of conversations that are not replying move to RAM first when the read would otherwise have to run
  in shorter passes, and for a read of more than one pass their indexer keys too. The keys come back with the conversation's next
  message. When a reply beside a long read ends, the read takes the VRAM it held and goes on in longer passes.

## Prompts

- **Up to 32 new tokens** run as decode windows, with the CPU's experts.
- **From 33 to 8,192** they are read in one chunk. Each layer copies in only the experts the prompt chose, and the CPU computes the ones
  few tokens chose in the meantime. While the GPU works out what a layer chose, the likeliest experts are already on their way.
- **Longer ones** are read on the GPU alone, in passes of up to 32,768 tokens. Each pass copies every expert without a VRAM copy over
  PCIe once, about 32 GiB, so the time of that copy is the least such a read takes. A pass runs in chunks of up to 8,192 tokens, or
  16,384 when the read takes several passes.
- **Parts:** a prompt with pictures or earlier turns is read in parts, each by its own length.
- **VRAM:** a read in chunks borrows from the experts' VRAM copies, up to 6 GiB, or 7.5 GiB when it takes several passes. They are
  filled again during the reply. With too few copies to borrow from (`--expert-cache`), every prompt runs as decode windows.

## Several requests

With `--parallel`, the replies in progress share their decode windows, up to 16 rows each. Every request gets one row, and drafts take
further rows while their chance of being accepted is worth the time a row adds, measured as the server runs. A row's result does not
depend on the rows beside it.

Prompts that wait at the same time are read together, up to 8,192 new tokens in all ([order](../running.md#prompts-that-wait-together),
[rounding](../precision/joint-reads.md)). Longer ones, and those with pictures, are read one at a time.

The replies in progress go on during a read. A read of more than 8,192 tokens has a GPU stream of its own, and
their windows run beside it. A shorter one stops between two layers for one of their windows, after about four window lengths of reading.
The read takes longer for it, and the replies are slower, because they share the GPU and the CPU computes the experts whose VRAM the read
borrows. A shorter prompt that arrives meanwhile goes first at the end of the current pass, at most 32,768 tokens
([order](../running.md#prompts-beside-decoding-slots)).

`--max-context` is divided among the slots. `--slot-full-context` gives each one all of it; an unused context takes no VRAM.

When neither VRAM nor the pinned RAM has room for a prompt, idle conversations leave their slots for the conversation cache, the longest
idle first. If that is not enough, the request waits for another to end, or is refused when none is running. A reply that finds no more
room ends with `length`.

A request that repeats, continues or edits a conversation held by another slot copies the common part within VRAM and reads the rest.
An edited one continues from the last checkpoint before the edit (`--prompt-cache`). A read of more than 4,096 tokens leaves
checkpoints on its way: about 1,000 tokens before its end, and in longer texts about 34,000 before it and near the middle.

## Images

`--vision dynamic` runs the release's image encoder inside the engine. The other `--vision` modes are refused.

- **Size:** a picture keeps its aspect ratio and is scaled down to at most 1,540 pixels a side. It takes a token for each cell of
  28 x 28 pixels and one for each line of cells: 204 for 448 x 336 pixels, 3,080 at most. `--vision-max-tokens` lowers the limit.
- **Memory:** the encoder's weights take 3.1 GiB of page-locked RAM. While it runs, it borrows up to 0.85 GiB of VRAM from the experts'
  copies, which are filled again afterwards.
- **Time:** every picture streams the weights over PCIe once, which sets the least time it takes. Replies in progress go on
  between the encoder's layers, slower than alone, and between the layers of the read of its rows.
- **Transparent pictures** are read on a white background.

## Chat format

The server writes Mistral's v15 instruct format itself (`serve/models/mistral5.py`); the pack has no chat template.

- **Thinking:** the model always begins with a `[THINK]` block. Reasoning effort is `low`, `high` (default) or `max`; `medium` means
  `high`, and `none` means `low`. Reasoning sent back as `reasoning_content` stays in the prompt.
- **Tools:** calls are `[TOOL_CALLS]name[ARGS]{json}`, several to a reply. A forced `tool_choice` opens the call once the thinking is over.
- **Structured output:** a `json_schema` response format is also stated in the prompt's settings.

## Not implemented

- A second GPU.
