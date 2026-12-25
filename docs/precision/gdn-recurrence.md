# GDN verification recurrence

[简体中文](../zh/precision/gdn-recurrence.md) · [Ada validation](ada.md) · [GDN commit](gdn-commit.md)

Each of a value head’s four column groups can run in its own block.
`rec_quad_kernel<T>` specializes the exact window length, 1–8 tokens.
Only the reduction trees round up to a power of two. The recurrence
skips the unused dot product for the token beyond the window. The
gate weights start copying before the state and convolution loads.

Each state cell stays in a register for the window. The column-group
kernel uses `__ldcs` for multi-token specializations. Only the warp
computing V loads its convolution weights and history in this case.
The one-token specialization and the one-block-per-head path keep
ordinary state reads and uniform convolution loads. The separate
split path dispatches by maximum width, so even a one-token window
can use the two-token specialization.

For Flash-Next windows up to four tokens, the split kernel loads
four of each lane's ten activation pairs before staging the state and
the rest afterward. Each pair feeds both gates. Wider windows and
Qwen4 load all pairs together after the state. The first timing
interval includes any early loads.

Each warp reads its own initial key rows after a warp barrier. A
block barrier still precedes the cross-warp reduction. After writing
the raw columns, the group synchronizes and its leader increments
the head counter with a device-wide acquire-release atomic. The last
arrival acquires all four groups’ writes. A block vote passes the
result to all threads before normalization. Counters return to zero.
Overlapping invocations need separate counters and output storage.

A batch window gives every slot and value head its own four blocks and
counter. The launch is compiled for the longest segment, and each block
uses the reduction tree for its own segment's length, so a slot's result
does not depend on the other slots.

Projection formats, state precision, FP32 accumulation order, gated
RMS normalization and Q8_1 packing stay the same.

## Parity

Development A/B against `b5ad5813` on an RTX 4090 at 450 W.
`dec_gdn_parity --exclusive-cuda` matched the stage kernels bit for
bit across modes, including the in-place state and segmented tests.
With `--rec-only`, all 18 output hashes matched the previous kernels
linked to the same test object. The CPU reference uses the stage
kernels’ gate values. The table gives maxima of
`abs(actual - ref) / (1 + abs(ref))` across all elements and windows.

| Model | Convolution | Output | State | 8-token hash | 1-token hash with state |
|---|---:|---:|---:|---|---|
| Qwen4 | 1.5e-7 | 8.8e-7 | 1.2e-7 | `44f64435dedf2b91` | `fb16473426a5b006` |
| Flash-Next | 1.6e-7 | 2.1e-6 | 1.1e-7 | `e8d0cc65a46e8ef7` | `9518ffa73f04ac73` |

For batch windows, `dec_gdn_parity` compares 24 mixes of one to eight
slots with one to eight rows each, bit for bit, with single-sequence
windows. Development microbenchmark of the recurrence per layer in µs,
one block per head → one block per column group, on an RTX 4090 at 450 W:

| Slots × rows | Qwen4 | Flash-Next |
|---|---:|---:|
| 8 × 1 | 24.1 → 20.8 | 43.9 → 35.4 |
| 1 × 8 | 23.9 → 17.3 | 19.6 → 13.0 |

Compute Sanitizer reported no errors in memcheck or synccheck on
`--rec-only` and no racecheck hazards on the two eight-token launches.
The specializations compiled without register spills for sm_89 and
sm_86. Only sm_89 ran. The `nvcc --time` totals for `dec_gdn_rec.cu`
were 33.37 s and 32.95 s respectively.

An additional single-GPU `gdn_head_split_parity` run with an
exclusive CUDA claim failed the existing maximum-error ratio check
on five of 60 cases in **both** builds. It compares a split output
projection with the unsplit projection against the CPU. These were
Q4_K/IQ4_XS/Q5_K at eight tokens with shares 6/8 and 7/8, and
Q5_K/Q4_K/IQ4_XS at one token with shares 2/8, 4/8 and 7/8.
All 60 paired hashes of full, split and peer outputs and packed
activations matched between builds. No tolerance was changed.
A physical second GPU was not tested.

## Layer timings

Development RTX 4090 at 450 W. `dec_gdn_parity --exclusive-cuda --bench-rec`
times CUDA graphs with distinct state and gate weights for 30 Qwen4
or 36 Flash-Next layers. Each graph runs three warm-ups and 100
timed repetitions. Values are medians across two A/B/B/A sequences,
in µs per layer. The regular test repeats the graph. A second
development run writes 128 MiB to a separate buffer before each
timed graph to displace cached state. Only the graph is timed.
An asterisk marks in-place state updates. Flash-Next uses the
one-block-per-head kernel at one token on this GPU.

| Tokens | Qwen4 repeated | Qwen4 displaced | Flash-Next repeated | Flash-Next displaced |
|---:|---:|---:|---:|---:|
| 1 | 4.636 → 4.636 (+0.00%) | 6.739 → 6.739 (+0.00%) | 7.543 → 7.543 (-0.01%) | 8.817 → 8.820 (+0.04%) |
| 2 | 5.063 → 4.915 (-2.93%) | 7.078 → 6.461 (-8.72%) | 7.564 → 6.692 (-11.53%) | 8.771 → 7.790 (-11.18%) |
| 3 | 5.902 → 5.736 (-2.80%) | 7.590 → 7.085 (-6.65%) | 8.915 → 7.439 (-16.56%) | 9.756 → 8.463 (-13.25%) |
| 4 | 6.660 → 6.475 (-2.78%) | 8.333 → 7.814 (-6.23%) | 9.837 → 8.396 (-14.65%) | 10.717 → 9.396 (-12.32%) |
| 5 | 7.655 → 7.521 (-1.76%) | 9.297 → 8.825 (-5.08%) | 11.268 → 10.493 (-6.88%) | 12.108 → 11.429 (-5.61%) |
| 6 | 8.220 → 8.009 (-2.56%) | 9.793 → 9.317 (-4.87%) | 12.027 → 11.143 (-7.35%) | 12.718 → 12.091 (-4.93%) |
| 7 | 8.658 → 8.422 (-2.73%) | 10.294 → 9.763 (-5.16%) | 12.665 → 11.989 (-5.33%) | 13.551 → 12.965 (-4.32%) |
| 8 | 9.343 → 9.113 (-2.45%) | 10.968 → 10.414 (-5.06%) | 13.447 → 12.803 (-4.79%) | 14.354 → 13.781 (-3.99%) |
| 1\* | 6.353 → 6.351 (-0.03%) | 7.670 → 7.675 (+0.07%) | 10.316 → 10.323 (+0.07%) | 10.445 → 10.447 (+0.01%) |

## Memory traffic

Development RTX 4090 at 450 W. Nsight Compute replayed the
`rec_quad_kernel` launches in `--rec-only` with cold caches.
Values are medians of five profiles per build and width.
L1 counts global load sectors and L2 counts read sectors, both
32 bytes each. Instructions count warp instructions.

| Model | Tokens | Registers/thread | Instructions | L1 loads | L2 reads | DRAM bytes read |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 | 1 | 150 → 150 | 399,072 → 399,072 | 324,608 → 324,608 | 179,649 → 179,649 | 2,675,072 → 2,675,072 |
| Qwen4 | 2 | 154 → 154 | 619,392 → 619,392 | 395,776 → 357,376 | 221,127 → 221,130 | 2,741,376 → 2,741,376 |
| Qwen4 | 3 | 152 → 154 | 839,424 → 838,400 | 466,944 → 428,544 | 261,208 → 261,213 | 2,803,584 → 2,803,584 |
| Qwen4 | 4 | 152 → 152 | 1,047,456 → 1,050,016 | 538,112 → 499,712 | 300,586 → 300,674 | 2,863,744 → 2,864,000 |
| Qwen4 | 5 | 155 → 155 | 1,276,416 → 1,277,952 | 609,280 → 570,880 | 341,633 → 341,632 | 2,928,640 → 2,928,768 |
| Qwen4 | 6 | 155 → 155 | 1,481,024 → 1,482,560 | 680,448 → 642,048 | 381,444 → 381,444 | 2,990,208 → 2,990,208 |
| Qwen4 | 7 | 160 → 160 | 1,686,560 → 1,688,096 | 751,616 → 713,216 | 421,342 → 421,429 | 3,051,904 → 3,052,160 |
| Qwen4 | 8 | 162 → 162 | 1,888,672 → 1,890,208 | 822,784 → 784,384 | 461,156 → 461,163 | 3,113,344 → 3,113,344 |
| Qwen4 | 1\* | 150 → 150 | 439,008 → 439,008 | 324,608 → 324,608 | 179,651 → 179,653 | 2,675,072 → 2,675,072 |
| Flash-Next | 2 | 162 → 164 | 993,792 → 1,008,576 | 655,104 → 597,504 | 322,049 → 308,595 | 4,116,352 → 4,116,608 |
| Flash-Next | 3 | 162 → 166 | 1,337,728 → 1,348,480 | 786,432 → 728,832 | 396,239 → 370,156 | 4,197,120 → 4,197,120 |
| Flash-Next | 4 | 162 → 162 | 1,662,992 → 1,654,736 | 917,760 → 860,160 | 445,657 → 411,777 | 4,275,200 → 4,275,200 |
| Flash-Next | 5 | 168 → 168 | 1,999,216 → 2,002,288 | 1,049,088 → 991,488 | 498,401 → 493,471 | 4,358,912 → 4,358,912 |
| Flash-Next | 6 | 167 → 167 | 2,319,920 → 2,322,992 | 1,180,416 → 1,122,816 | 554,081 → 547,484 | 4,438,784 → 4,439,040 |
| Flash-Next | 7 | 167 → 167 | 2,644,592 → 2,647,664 | 1,311,744 → 1,254,144 | 623,977 → 611,590 | 4,519,040 → 4,519,168 |
| Flash-Next | 8 | 168 → 168 | 2,962,288 → 2,965,360 | 1,443,072 → 1,385,472 | 692,008 → 683,075 | 4,597,120 → 4,597,120 |

On the RTX 4090 at 450 W the multi-token kernels issued 38,400
fewer global load sectors for Qwen4 and 57,600 fewer for Flash-Next
at every width. Flash-Next reduced L2 read sectors by 4.18%, 6.58%
and 7.60% at two, three and four tokens. At two tokens the median
of 308,595 was still 0.89% above the 305,867 measured before the
exact-width kernel in a separate session. Qwen4 L2 reads stayed
within 0.04% of the baseline. DRAM reads stayed within 0.02% on
both models.

## Recurrence inside the engine

Development Nsight Systems traces on the RTX 4090 at 450 W, one
per build and model, using CUDA graph node tracing. Each trace
covered 16 requests including short greedy prompts and sampled
output with six top-k settings. The same requests matched across
builds, including all 368 Qwen4 and 339 Flash-Next output IDs.
The baseline traces overlapped a CPU build. The table shows
median GPU kernel durations at selected widths. These traces are
diagnostic. The independent throughput comparison below ran without
a concurrent build.

| Model and drafter | Tokens | Launches | µs/layer | Time change |
|---|---:|---:|---:|---:|
| Qwen4 DFlash2 | 1 | 990 → 990 | 6.240 → 6.240 | +0.00% |
| Qwen4 DFlash2 | 2 | 2,520 → 2,370 | 6.240 → 6.240 | +0.00% |
| Qwen4 DFlash2 | 3 | 1,800 → 1,920 | 7.008 → 7.007 | -0.01% |
| Qwen4 DFlash2 | 4 | 1,050 → 1,110 | 8.032 → 7.936 | -1.20% |
| Qwen4 DFlash2 | 8 | 1,290 → 1,290 | 10.336 → 10.240 | -0.93% |
| Flash-Next MTP | 1 | 7,740 → 7,740 | 8.032 → 8.032 | +0.00% |
| Flash-Next MTP | 2 | 1,944 → 1,944 | 7.136 → 7.040 | -1.34% |
| Flash-Next MTP | 3 | 468 → 468 | 8.128 → 7.680 | -5.51% |
| Flash-Next MTP | 8 | 1,512 → 1,512 | 13.088 → 13.024 | -0.49% |

## Inference

Development A/B against `b5ad5813` on an RTX 4090 at 450 W. Both
engines used `--exclusive-cuda --ple-io ram --expert-mirror full`,
16 workers, INT8 KV, and a maximum verification width of eight.
Adaptive expert swaps, PCIe balancing, suffix drafting and prompt
and conversation caches were disabled. No expert blobs were read
from the model files during requests.

At a 49,152-token cap all 12 greedy requests per model reproduced
their 64 output IDs and accepted draft counts. Qwen4 DFlash2 used
10,240 GPU slots with prompts of 14,337–32,767 tokens. Its
timing-dependent policy offered different counts of drafts on six
requests. Flash-Next MTP used prompts of 4,095–32,767 tokens. Both
builds moved from 7,233 to 7,208 and then 7,131 GPU slots as KV grew.
Flash-Next hit and lookup counts agreed on every request.

`qwada-bench` used seed 47 and a 32,768-token cap with fixed placements
of 10,240 and 7,233 slots respectively. Each model ran in A/B/B/A
order with two repetitions per run and no extra warm-up. Values
are medians across four samples per build. Verify time weights
per-width medians by window count. Passes count verification
windows, and tokens count output IDs. All structured checksums passed.

| Model and drafter | Task | Verify ms | ms/window | Tokens/window | Passes/s | Tokens/s | Change |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen4 DFlash2 | conv | 4.851 → 4.842 | 5.558 → 5.542 | 2.614 → 2.614 | 179.94 → 180.45 | 469.36 → 471.30 | +0.415% |
| Qwen4 DFlash2 | struct | 6.551 → 6.544 | 7.284 → 7.276 | 7.494 → 7.494 | 137.28 → 137.44 | 1,028.87 → 1,030.03 | +0.113% |
| Qwen4 DFlash2 | prose | 4.408 → 4.405 | 5.091 → 5.091 | 1.902 → 1.904 | 196.41 → 196.43 | 371.75 → 371.83 | +0.022% |
| Flash-Next MTP | conv | 18.022 → 18.101 | 19.353 → 19.388 | 1.962 → 1.962 | 51.67 → 51.58 | 100.34 → 100.16 | -0.181% |
| Flash-Next MTP | prose | 18.751 → 18.684 | 19.784 → 19.635 | 1.894 → 1.894 | 50.55 → 50.93 | 95.26 → 95.99 | +0.761% |

The Qwen4 throughput ranges overlapped on every task. At eight
tokens, the traced saving of 0.096 µs per layer corresponds to
about 2.9 µs per verification window across 30 layers. For
comparison, structured output took about 7.3 ms per window.

Flash-Next also had overlapping throughput ranges. Conversation
varied from 99.91 to 100.97 tokens/s before and 98.65 to 100.58
after. Prose varied from 93.84 to 95.82 and 94.06 to 96.40 tokens/s.
Expert hit rates were unchanged at 70.56% and 68.00% respectively.
Applying the traced two- and three-token savings to their shares of
all windows across 36 layers gives about 3.8 µs per window on either
task. This estimate covers only those widths. The measured end-to-end
differences are within run-to-run variation.

Fresh 16,384-token prompts served as a prefill control.
The change targets verification during decode.

| Model and drafter | Prompt ms | Tokens/s |
|---|---:|---:|
| Qwen4 DFlash2 | 948.60 → 948.75 | 17,271.8 → 17,269.0 |
| Flash-Next MTP | 2,126.40 → 2,125.10 | 7,705.0 → 7,709.8 |
