# GPUs

[简体中文](../zh/configuration/gpus.md)

Use `gpu` in a model entry or in the config's shared `engine` section. The command-line `--gpu` uses the same values in the server,
`qwada`, `qwada-bench`, and `qwada-probe`.

| Value | Cards used | Main card |
| --- | --- | --- |
| not set | GPU 0 alone; one warning at start names the other visible cards | GPU 0 |
| `"0,1"`, `"1,0"`, ... | exactly these, in this order | the first one listed |
| `"auto"` | every visible Ada (sm_89) or Ampere (sm_86) card; any other card is skipped with one line naming it | the one with the most memory bandwidth, then the most VRAM |

Cards are numbered as `nvidia-smi` numbers them. When `CUDA_VISIBLE_DEVICES` is set, the numbers count within its list
(`CUDA_VISIBLE_DEVICES=1,0` makes `gpu 0` the card `nvidia-smi` calls 1), and its numbers are read as `nvidia-smi`'s
too. A number past the visible cards, a card listed twice or a card that is neither Ada (sm_89) nor Ampere (sm_86) stops the start with an error.

With expert tiers, the main card holds the dense weights, KV cache, drafter, and its own expert cache. Startup logs name each card
and its role.

- **Expert tier.** Each card after the main one holds experts the main card does not, computes their rows in every
  decode window and follows the conversation like the main card's cache does. The experts are dealt out hottest first,
  each to the tier with the least work so far for its memory bandwidth, until every tier is full. On two cards a second
  card at least as fast as the main one also takes a share of the hottest experts, so both compute routed experts in
  every layer; a slower second card takes the experts after the main card's. Every tier computes its experts with the
  main card's kernels, so where an expert sits does not change its rows. The second card also
  computes its experts' share of each prompt chunk: of any chunk when it is as fast as the main card, of chunks up to
  2,559 rows when it is slower (a slower card costs a longer chunk more than the experts it saves the main card's link).
  When its memory is faster than the main card's it takes a share of each GDN mixer and of the head (one start line
  each; see [the GDN split](../precision/qwen38-flash-next.md#gdn-split-across-two-cards)).
- **Idle.** The engine runs up to three expert tiers: a fifth card and later ones stay idle.

The maintainer's current QwAda inference tests use one RTX 4090. Multi-GPU paths and the estimates below come from the upstream
implementation. Reports from Ada or Ampere users with several cards are welcome. [Community runs](../community.md)

## What several cards do together

With two or more cards the engine prices three mechanisms at start, as milliseconds per decode window, from the cards'
memory bandwidth, their VRAM and the model's size, and prints one line, for example
`multi-gpu: 2 cards unlike; ms per window: expert tier 7.9, layer split 13.5, tensor parallel 9.0
(not built); picked expert tier`. The line appears for every multi-card setting, alike cards or not. With one card (unset, or one number)
there is no choice: nothing is priced and no other card is used or even visible to the process.

- **Expert tier**: the main card runs every layer and the other cards hold and compute experts (above).
- **Layer split**: each card runs a block of layers, one after another. The cut is searched at start, before any weight
  is placed, and every card holds only the dense weights of its own layers, so its VRAM goes to experts as in the tier.
  Every card plans its layers' experts on its own device, as a single card does, and the window is handed to the next
  card once, which costs a fixed part of a window. The drafter stays on the first card and reads the last card's rows
  of each window; the last card holds the head. The experts no card holds are read from one pinned RAM copy that all
  stages share (the resident RAM mode, as in the tier), and each card's adaptive swaps stay within its own layers.
- **Layer split of alike cards, overlapped windows**: with two cards, a server and the drafter, one conversation at a
  time, the split also overlaps consecutive windows. The first card starts window K+1 from the
  guess that K is accepted whole while the second card still verifies K. A guess that holds sends K+1 on at once; one that fails
  puts the first card's state back and runs the window again, so the text is the same either way. The price of the split does not
  count the overlap. The engine log prints `pipelined windows: N launched, M held` per request.
- **Tensor parallel**: every layer is split across the cards. It is priced and not built: the dense part is a third of
  a window's bytes, so splitting it saves about 2 ms between two cards and the exchanges between the cards (host-staged,
  about 5.4 us per 10 KiB) cost about as much; the expert tier already shares the experts.

Only cards that match (memory bandwidth and VRAM within 10%) may pick a mechanism other than the expert tier, and only
when it prices at least 5% below it. Unlike cards always use the expert tier. The engine uses these estimates to choose a layout.
Benchmark the chosen layout on your hardware to measure throughput.

## Long prompts across the cards

In the expert tier, a long fresh part of a prompt is read as a pipeline over the main card and the tier cards while no other
conversation decodes (with `--parallel`, while every other slot is idle). The main card reads the first layers of each chunk and
hands it on; each tier card reads the next block of layers while the cards before it read the next chunks. The main card reads the
last chunk's later layers itself.

- **Memory:** a tier card's weights (from a pinned RAM copy made at start), prompt state and buffers go into its tier's last slots
  for the read, so outside a prompt the tiers hold what they held and decode does not change. A prompt too long for the lent slots
  is read on the main card.
- **Choice:** the engine prices the main card alone against every number of stages and set of cuts, from each card's memory
  bandwidth, the probed link rates and the experts each card holds, and splits only when that is at least 5% cheaper. Tier cards
  join in order of memory bandwidth, the fastest reading the last layers. The start and request lines begin with `prompt split:`
  and print the prices, and say why a part stays on the main card.
- **Stays on the main card:** a part of one chunk (up to 32,768 tokens); with a slower tier card, a chunk short enough to be read
  routed-only; with matched cards, a chunk under 4,096 tokens; a prompt that arrives while other slots decode.
- **Three or more cards:** it runs when they all match (memory bandwidth and VRAM within 10%). On unlike cards it is off, and the
  start line prints what it would cost.
- **Every expert format** is priced from the pack's own expert bytes per layer. A tier card whose lent slots cannot hold the main
  card's chunk (the prompt buffers of the GGUF expert formats are larger than NVFP4's) reads shorter chunks, and the start prints
  `prompt split: chunks of at most N tokens fit the tier cards' slots`.
- **Off with** `--peer-exclusive`, without the RAM copy of the experts, with a control vector, when RAM or a tier's slots are short,
  when the context is too short for a split to pay (the start line says so), or when a tier card keeps under 256 MiB free beside
  its stage (`peer-reserve-mib` sets the room).
- **A shorter request** that arrives during a read gets its turn at the end of the main card's current chunk.

## Two 16 GB cards

For a two-card setup with 16 GB per card, `gpu "0,1"` gives the engine both cards. When the engine chooses expert tiers, each card
holds experts in its remaining VRAM, and the second card can compute its experts' share of a prompt. The engine sizes the second card's tier to leave
room for the buffers of that share (about 200 MiB, the size is computed, not a setting) and `peer-reserve-mib` more
(default 600 MiB; at least 128) for everything else the card needs after its experts are in. If the start prints
`prefill peer: the peer's buffers do not fit`, raise `peer-reserve-mib` (the card shows a display or another program using
its VRAM) and the second card's experts shrink by the same amount. The start line `peer GPU 1: N experts` says how many
it holds.
