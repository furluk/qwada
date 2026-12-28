# Prompts read together

[简体中文](../zh/precision/joint-reads.md) · [Flash-Next](qwen38-flash-next.md) · [Mistral 5](mistral5-nano.md) · [Prompt path in the running guide](../running.md#prompts-that-wait-together)

With [`--parallel`](../running.md#concurrent-requests---parallel-n), prompts that wait at the same time can be read as one chunk. The
chunk holds one prompt's new tokens after the other's.

## What is shared

| Step | Joint read |
|---|---|
| Projections, routing, experts, hyper-connections or residual streams | One launch over all rows. No row reads another row |
| Gated DeltaNet or DeltaProduct convolution and recurrence | One launch per prompt, on its own state |
| Rotary positions, K/V append, block selection, attention | One launch per prompt, on its own positions, KV and index |
| N-gram rows and their history (Qwen) | From each prompt's own last two tokens |
| Draft K/V and drafter context | Written to each prompt's own store |

The kernels, weight formats, activation types and K/V formats are those of a single read. No kernel is specific to joint reads.

## Rounding

Reply tokens can differ from a separate read, as with any change of chunk size. The row count selects the matrix kernel and its
reduction order. It also decides which experts run on the CPU, whose sums round differently from the GPU's. A prompt that is read alone
takes the same path as before.

On the Qwen models a joint read, and a prompt of up to 16,384 tokens read beside decoding slots, ends at the last turn boundary, where the
checkpoint for the next turn is taken. The few tokens after it, the header of the reply, are read as in the next section.

## Short messages beside decoding slots

A part of up to `short-read` new tokens is read as rows of the decoding slots' windows, with the decode kernels, in any slot. The state it
leaves is bitwise that of a read in windows of its own, whatever else the window holds, while every expert is computed on the GPU. When no slot is decoding, a
request that enters a slot other than 0 reads such a part with the prompt kernels, which round differently.

## Replies in progress while a longer prompt is read

A longer prompt stops between two layers for windows of the decoding slots. The state the read leaves is bitwise the same with and without
them. If the last decoding slot finishes meanwhile, the prompt's final tokens are read with the prompt kernels, as a short message is when
no slot is decoding. Where the prompt has borrowed expert places in VRAM, these windows compute the experts on the CPU, whose sums round
differently from the GPU's. A reply in progress can therefore continue with other tokens than without the prompt.

The replies were fed back to an idle engine, greedy, which chose each next token from all the tokens before it (up to 60 per reply in
progress, 12 per reply to a joining message of 30 to 700 tokens):

| Tokens chosen again | Replies in progress, waiting | with windows between layers | Joining replies, waiting | with windows between layers |
|---|---:|---:|---:|---:|
| Flash-Next | 97.6 % | 97.7 % | 98.4 % | 98.4 % |
| Qwen4 | 98.7 % | 98.7 % | 92.6 % | 92.3 % |

## Check

Flash-Next, greedy, fixed expert placement. The same prompts were read separately, jointly, and separately in two parts. The two-part
read shows the effect of an ordinary chunk change.

| Compared with separate reads | First token equal | Whole reply equal |
|---|---:|---:|
| 32 prompts of 50 to 470 tokens, joint | 31 | 20 |
| The same, in two parts | 31 | 11 |
| 32 follow-ups in conversations of 3,000 to 15,000 tokens, up to four at once, joint | 32 | 21 |
| The same, in two parts | 30 | 13 |

Replies have 32 tokens for the prompts and 24 for the follow-ups. In each group of four the first request starts at once and is read
alone, so the joint rows include prompts that took the usual path. This check compares replies; it is not a PPL/KLD measurement.

On Mistral 5, 72 replies of up to 600 tokens in the same groups, half of them to follow-up messages, were compared with separate reads: 61
were the same throughout. The drafts' acceptance was 78 % after joint reads and 77 % after separate ones.

## Timings · RTX 4090 at 450 W, development A/B

Four prompts sent at once to Flash-Next with 4 slots, 40 tokens each, mean of four rounds. The first prompt is read alone, the other three
together.

| Tokens per prompt | Last first token, separate | joint | All replies done, separate | joint |
|---:|---:|---:|---:|---:|
| 120 | 1,906 ms | 1,349 ms | 3,555 ms | 3,023 ms |
| 230 | 2,409 ms | 1,693 ms | 3,919 ms | 3,421 ms |
| 470 | 2,998 ms | 2,121 ms | 4,535 ms | 3,750 ms |

The same on Mistral 5 with replies of up to 150 tokens, mean of three rounds:

| Tokens per prompt | Mean first token, separate | joint | Last first token, separate | joint |
|---:|---:|---:|---:|---:|
| 200 | 1,240 ms | 1,110 ms | 1,920 ms | 1,320 ms |
| 520 | 1,570 ms | 1,280 ms | 2,570 ms | 1,520 ms |
| 1,700 | 2,170 ms | 1,810 ms | 3,530 ms | 2,170 ms |

The second prompt in line waits for the others' tokens as well, so its own first token comes later. The mean over the four is 7–9 %
lower on Flash-Next and 10–18 % lower on Mistral 5. Qwen4 with every expert in VRAM has no copies to share: the total did not change and the mean rose, so it reads prompts one by one.

Long contexts can push Qwen4's experts out of VRAM. With 220,000 tokens in each of 4 slots, 47 to 63 % of them stay. Joint reads were
then forced on for four follow-ups at once, mean of three rounds:

| New tokens per prompt | Mean first token, separate | joint | Last first token, separate | joint |
|---:|---:|---:|---:|---:|
| 120 | 510 ms | 669 ms | 811 ms | 868 ms |
| 470 | 730 ms | 762 ms | 1,142 ms | 945 ms |

The mean does not improve, so the rule goes by the cache's size at start-up.
