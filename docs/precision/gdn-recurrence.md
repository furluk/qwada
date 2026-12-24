# GDN verification recurrence

[简体中文](../zh/precision/gdn-recurrence.md) · [Ada validation](ada.md)

Each of a value head’s four column groups can run in its own block.
`rec_quad_kernel<T>` specializes the exact window length, 1–8 tokens.
Only the reduction trees round up to a power of two. The recurrence
skips the unused dot product for the token beyond the window. The
gate rows start copying before the state and convolution loads.

Each warp reads its own initial key rows after a warp barrier. A
block barrier still precedes the cross-warp reduction. After writing
the raw columns, the group synchronizes and its leader increments
the head counter with a device-wide acquire-release atomic. The last
arrival acquires all four groups’ writes. A block vote passes the
result to all threads before normalization. Counters return to zero.
Overlapping invocations need separate counters and output storage.

The one-block-per-head and segmented kernels share the gate load
order. The separate recurrence and peer mixer also skip the unused
final dot product. Projection formats, state precision, FP32
accumulation order, gated RMS normalization and Q8_1 packing stay
the same.

## Parity

Development A/B against `1ee06ee8` on an RTX 4090 at 450 W.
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

Compute Sanitizer reported no errors in memcheck or synccheck on
`--rec-only` and no racecheck hazards on the two eight-token launches.
The specializations compiled without register spills for sm_89 and
sm_86. Only sm_89 ran. The `nvcc --time` totals for `dec_gdn_rec.cu`
were 24.78 s and 23.54 s respectively.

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
in µs per layer. An asterisk marks in-place state updates. Flash-Next
uses the one-block-per-head kernel at one token on this GPU.

| Tokens | Qwen4 µs | Time change | Flash-Next µs | Time change |
|---:|---:|---:|---:|---:|
| 1 | 4.880 → 4.644 | -4.84% | 7.782 → 7.553 | -2.95% |
| 2 | 5.453 → 5.070 | -7.02% | 8.195 → 7.475 | -8.78% |
| 3 | 6.651 → 5.915 | -11.07% | 9.898 → 8.788 | -11.22% |
| 4 | 7.173 → 6.675 | -6.95% | 10.758 → 9.706 | -9.77% |
| 5 | 9.125 → 7.665 | -16.00% | 12.855 → 11.112 | -13.56% |
| 6 | 10.024 → 8.232 | -17.88% | 13.840 → 11.878 | -14.18% |
| 7 | 10.970 → 8.666 | -21.00% | 14.886 → 12.686 | -14.78% |
| 8 | 11.413 → 9.353 | -18.05% | 15.926 → 13.476 | -15.38% |
| 1\* | 6.717 → 6.356 | -5.37% | 10.910 → 10.325 | -5.36% |

## Memory traffic

Development RTX 4090 at 450 W. Nsight Compute replayed a single
`rec_quad_kernel` from `--rec-only` with cold caches, using the
median of five profiles for Flash-Next at two tokens. L2 counts
32-byte read sectors. Instructions count warp instructions.

| Model | Tokens | Registers/thread | Instructions | L2 reads | DRAM bytes read |
|---|---:|---:|---:|---:|---:|
| Qwen4 | 1 | 158 → 150 | 507,648 → 399,072 | 182,815 → 179,645 | 2,684,288 → 2,675,072 |
| Qwen4 | 2 | 158 → 154 | 680,192 → 619,392 | 221,218 → 221,192 | 2,741,632 → 2,741,376 |
| Qwen4 | 3 | 158 → 152 | 958,208 → 839,424 | 263,235 → 261,209 | 2,809,344 → 2,803,584 |
| Qwen4 | 4 | 158 → 152 | 1,130,816 → 1,047,456 | 301,675 → 300,584 | 2,868,096 → 2,863,616 |
| Qwen4 | 5 | 160 → 155 | 1,526,368 → 1,276,416 | 346,223 → 341,644 | 2,942,080 → 2,928,768 |
| Qwen4 | 6 | 160 → 155 | 1,696,160 → 1,481,024 | 384,628 → 381,436 | 2,999,424 → 2,990,080 |
| Qwen4 | 7 | 160 → 160 | 1,866,080 → 1,686,560 | 423,041 → 421,337 | 3,056,768 → 3,051,776 |
| Qwen4 | 8 | 160 → 162 | 2,034,592 → 1,888,672 | 461,434 → 461,153 | 3,114,112 → 3,113,344 |
| Qwen4 | 1\* | 158 → 150 | 545,536 → 439,008 | 182,817 → 179,651 | 2,684,160 → 2,675,072 |
| Flash-Next | 2 | 168 → 162 | 1,129,392 → 993,792 | 305,867 → 323,401 | 4,115,200 → 4,116,224 |
| Flash-Next | 3 | 168 → 162 | 1,554,544 → 1,337,728 | 381,138 → 396,500 | 4,201,472 → 4,197,120 |
| Flash-Next | 4 | 168 → 162 | 1,821,744 → 1,662,992 | 465,932 → 448,157 | 4,277,248 → 4,275,200 |
| Flash-Next | 5 | 168 → 168 | 2,430,768 → 1,999,216 | 519,793 → 496,984 | 4,369,664 → 4,359,040 |
| Flash-Next | 6 | 168 → 167 | 2,699,568 → 2,319,920 | 568,286 → 555,791 | 4,445,440 → 4,438,784 |
| Flash-Next | 7 | 168 → 167 | 2,968,560 → 2,644,592 | 657,093 → 627,275 | 4,521,344 → 4,518,912 |
| Flash-Next | 8 | 168 → 168 | 3,235,440 → 2,962,288 | 732,919 → 693,157 | 4,596,992 → 4,597,120 |

On the RTX 4090 at 450 W, Flash-Next used 5.73% more L2 read sectors
at two tokens and 4.03% more at three. The two-token increase repeated
on all five profiles. In a separate fixed-width prototype, moving the
gate copies ahead of the other loads raised two-token L2 reads from
304,973 to 326,063 sectors. It reduced time with distinct layers from
7.936 to 7.704 µs, while repeating a single layer went from 6.201 to
6.428 µs. The engine uses distinct layers. At four to eight tokens,
Flash-Next L2 reads fell by 2.20–5.43%. Across both models DRAM reads
changed by less than 0.5%, and global load sector counts were unchanged.

## Inference

Development A/B against `1ee06ee8` on an RTX 4090 at 450 W. Both
engines used `--exclusive-cuda --ple-io ram --expert-mirror full`,
16 workers, INT8 KV, and a maximum verification width of eight.
Adaptive expert swaps, PCIe balancing, suffix drafting and prompt
and conversation caches were disabled. No expert blobs were read
from the model files during requests.

At a 49,152-token cap all 12 greedy requests per model reproduced
their 64 output IDs and accepted draft counts. Qwen4 DFlash2 used
10,240 GPU slots with prompts of 14,337–32,767 tokens. Its
timing-dependent policy offered different counts of drafts on five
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
| Qwen4 DFlash2 | conv | 4.862 → 4.840 | 5.565 → 5.538 | 2.610 → 2.614 | 179.68 → 180.56 | 468.04 → 470.97 | +0.627% |
| Qwen4 DFlash2 | struct | 6.635 → 6.555 | 7.370 → 7.285 | 7.506 → 7.502 | 135.69 → 137.27 | 1,018.21 → 1,029.49 | +1.108% |
| Qwen4 DFlash2 | prose | 4.429 → 4.408 | 5.122 → 5.089 | 1.899 → 1.902 | 195.23 → 196.50 | 368.65 → 371.92 | +0.889% |
| Flash-Next MTP | conv | 18.381 → 18.084 | 19.665 → 19.479 | 1.962 → 1.962 | 50.85 → 51.34 | 98.75 → 99.70 | +0.960% |
| Flash-Next MTP | prose | 18.854 → 18.716 | 19.857 → 19.642 | 1.894 → 1.894 | 50.36 → 50.91 | 94.92 → 95.95 | +1.087% |

For Qwen4 structured output, eight-token windows accounted for
88.19% → 88.54% of passes and their verification time fell from
6.721 to 6.640 ms. This is the clearest throughput improvement. The
four optimized samples ranged from 1,026.52 to 1,031.55 tokens/s,
above 1,016.92–1,020.58 for the baseline. Conversation and prose
ranges overlapped. Eight-token windows accounted for under 1% of
Qwen4 prose passes.

Flash-Next used one to three tokens in 88.59% of conversation and
89.26% of prose windows in both builds. Applying the layer savings
above to that mix across 36 layers, assuming in-place updates at
one token, gives about 0.029 ms per window. The actual throughput
ranges overlapped on both tasks. Variation across restarts limits
how much of the median change can be attributed to the kernel.
Expert hit rates remained 70.56% for conversation and 68.00% for
prose.

Fresh 16,384-token prompts served as a prefill control.
The change targets verification during decode.

| Model and drafter | Prompt ms | Tokens/s |
|---|---:|---:|
| Qwen4 DFlash2 | 949.30 → 948.50 | 17,259.0 → 17,273.6 |
| Flash-Next MTP | 2,125.20 → 2,128.70 | 7,709.4 → 7,696.7 |
