# Progressive expert refill

[简体中文](../zh/benchmarks/progressive-refill.md)

## Decision

Finish restoring experts before decode. [Early ring refill](#early-ring-refill) starts
the transfers during prefill. The prototype that continued into decode moved the first token earlier
but left a pause while streaming the answer. Recheck under concurrency only if other slots
can make progress while the transfer runs. Measure first-token latency, the longest early
gap and end-to-end latency together.

## Development measurements · RTX 4090 at 450 W

Ryzen 9 3950X, Windows, exclusive CUDA, full pinned expert mirror, RAM n-grams, −550 MiB
reserve and CUTLASS. Flash-Next used native MTP and [7,687 GPU slots with slow decode](selective-prefill.md#cache-sizing).
The [automatic sizing repeat](#flash-next-with-automatic-sizing) isolates that effect. Qwen4 used DFlash2
and a 1,023,483-token checkpoint. Fresh Qwen4 prompts through 16K needed no refill.

In a separate four-run profile, 16K inputs spent a median 170 ms (Flash-Next) and 102 ms
(Qwen4 extension) returning borrowed slots at 25.5–25.7 GB/s. Two routing traces per model
showed that the first verification window selected only 40–42 of 1,783 and 78–84 of
1,519–1,520 loaned experts, respectively. Both models needed an expert in the last 2% of
the layer-ordered queue. Counts include speculative rows that the target rejected.

The prototype copied on a separate stream, synchronizing every 128 experts. For up to two
verification windows, GPU experts still in transit used the same kernels with mapped host
weights. At window boundaries, completed copies could serve the next window from VRAM.
The request waited for remaining copies before slot reuse, KV growth or completion.

After an 8K warm-up and an extra 16K extension warm-up on Qwen4, each length ran four pairs
in ABBA/BAAB order. A is synchronous, B is progressive. The table uses 24 greedy tokens,
adaptive swaps and PCIe refitting off, and no suffix drafting. Qwen4 retained elastic KV.
First-token times add the interval from REUSED to the first token to engine prefill time.
Gap is the mean of each request's largest gap among its first eight output tokens.
Total is mean engine prefill plus decode time. All times are in ms.

| Model | Added | First A → B | Gap A → B | Total A → B | Decode tok/s A → B | ms/window A → B | Passes/s A → B |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flash-Next | 4K | 1743 → 1718 | 118 → 119 | 2615 → 2622 | 26.44 → 25.12 | 71.20 → 74.94 | 14.05 → 13.34 |
| Flash-Next | 8K | 1869 → 1789 | 87 → 113 | 2722 → 2714 | 26.94 → 24.55 | 60.40 → 66.27 | 16.56 → 15.09 |
| Flash-Next | 16K | 2148 → 1995 | 110 → 200 | 3008 → 3016 | 26.76 → 22.28 | 62.94 → 75.59 | 15.89 → 13.23 |
| Qwen4 | 4K | 566 → 548 | 15 → 15 | 681 → 671 | 188.35 → 174.80 | 14.16 → 14.45 | 70.63 → 69.19 |
| Qwen4 | 8K | 855 → 811 | 19 → 67 | 987 → 1003 | 166.67 → 115.22 | 14.77 → 21.93 | 67.71 → 45.61 |
| Qwen4 | 16K | 1669 → 1545 | 22 → 98 | 1813 → 1797 | 153.80 → 88.32 | 12.24 → 24.16 | 81.70 → 41.40 |

## Output checks and limitations

Flash-Next matched all 288 greedy tokens. Qwen4 matched nine of twelve complete replies.
Two 16K pairs borrowed different numbers of slots. One 8K pair differed with equal counts.
DFlash2 chooses [verification widths from live timings](../precision/qwen4-35b-a3b.md).
Different widths can change the CPU/GPU split for misses and the resulting rounding.

In a separate Qwen4 control, the second request of each pair replayed the first request's
verification widths. All 288 generated token IDs and all 288 target logit hashes matched.
This isolates the arithmetic at matched widths. Live generation can still diverge.

The first token arrived earlier in 23 of 24 pairs. Mean total time across the three lengths
changed by +2.4 ms on Flash-Next and −3.4 ms on Qwen4. Moving the wait past the prefill
timer inflates reported prefill throughput and reduces reported decode throughput.

A separate 64-token run at 8K and 16K kept adaptive placement, suffix drafting and PCIe
balancing enabled. Five of eight Flash-Next pairs and all eight Qwen4 pairs differed.
Cache placement carried over between requests. These timings cannot establish an
equal-work speedup. At 16K, the mean longest early gap grew from 94 to 180 ms on
Flash-Next and from 13 to 90 ms on Qwen4.

## Flash-Next with automatic sizing

RTX 4090 at 450 W. Repeat the 24-token comparison with the original prototype and
prompts, removing only `--expert-cache 7500`. Both arms use 7,587 slots and predate
[selective transfers](selective-prefill.md). A is synchronous and B is progressive.

| Input | First ms A → B | Gap ms A → B | Total ms A → B | Decode tok/s A → B | ms/window A → B | Passes/s A → B |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 1477 → 1418 | 27 → 52 | 1709 → 1692 | 98.12 → 81.90 | 16.58 → 19.87 | 60.30 → 50.34 |
| 8K | 1835 → 1748 | 24 → 83 | 2054 → 2056 | 103.44 → 72.82 | 16.87 → 23.97 | 59.26 → 41.72 |
| 16K | 2118 → 1962 | 27 → 169 | 2347 → 2357 | 99.06 → 56.24 | 16.71 → 29.43 | 59.85 → 33.98 |

All 288 greedy tokens matched. In all 12 pairs the first token arrived earlier and the
longest early gap grew. The mean lead fell from 101 ms at token one to 4 ms at token eight.
Mean engine time fell by 2 ms, while client time rose by 10 ms. At 4K, synchronous prefill
alone ranged from 1,397 to 1,560 ms across prompts, so the small total gain is uncertain.

With adaptive placement, suffix drafting and PCIe balancing enabled, all eight 64-token
pairs showed the same tradeoff. The mean longest early gap grew from 13 to 71 ms at 8K
and from 17 to 146 ms at 16K. Only five pairs matched all output IDs as placement carried
over between requests. Keep these observations separate from the controlled comparison.

## Early ring refill

With one GPU, no batching and a full pinned mirror, the final fused chunk can return the
staging ring in batches. The copy stream waits for the last read of each batch. Only
experts whose entire weight blob fits in one released range are copied early. The
remaining slots follow the usual refill path. Decode sees the same expert placement.
Use `--exp prefill_ring_refill=0` to defer all copies until after prefill.

Development A/B on an RTX 4090 at 450 W, Ryzen 9 3950X, Windows, exclusive CUDA,
RAM n-grams, −550 MiB reserve, automatic expert sizing and CUTLASS. Flash-Next uses
native MTP, 7,587 slots and [selective transfers](selective-prefill.md). Qwen4 uses
DFlash2 and extends a 1,023,483-token checkpoint with elastic KV. After warm-up, run
four pairs per size in ABBA/BAAB order with 16 greedy output tokens, adaptive swaps,
suffix drafting and PCIe balancing disabled. Early slots and time saved are means.

| Model | Added tokens | Early slots | Prefill tok/s off → on | Gain | Saved ms |
|---|---:|---:|---:|---:|---:|
| Flash-Next | 6,145 | 292 | 3,619.3 → 3,634.2 | +0.41% | 6.9 |
| Flash-Next | 8,192 | 292 | 4,675.3 → 4,699.7 | +0.52% | 9.1 |
| Flash-Next | 12,288 | 292 | 6,401.9 → 6,447.3 | +0.71% | 13.5 |
| Flash-Next | 16,384 | 444 | 7,792.9 → 7,891.1 | +1.26% | 26.2 |
| Flash-Next | 24,576 | 445 | 7,971.3 → 8,078.1 | +1.34% | 40.8 |
| Qwen4 | 8,192 | 227 | 9,715.7 → 9,841.1 | +1.29% | 10.8 |
| Qwen4 | 12,288 | 249 | 10,063.1 → 10,156.2 | +0.93% | 11.2 |
| Qwen4 | 16,384 | 245.25 | 10,057.2 → 10,149.9 | +0.92% | 14.9 |

Prefill and time to first token improved in all 32 pairs. All 512 greedy tokens matched.
Separate readback checks matched the pinned source for all 292 Flash-Next and 226 Qwen4
slots restored early during warm-up. No additional GPU buffers are allocated.

Flash-Next prefill rose from 6,403.2 to 6,462.3 tok/s (+0.92%). Mean engine time fell
by 23.1 ms and the longest early gap averaged 29.2 → 27.1 ms. Decode measured
88.44 → 90.32 tok/s, 18.27 → 17.89 ms/window and 54.73 → 55.89 passes/s.

Qwen4 prefill rose from 9,981.2 to 10,081.7 tok/s (+1.01%). Mean engine time fell
by 10.9 ms and the longest early gap averaged 19.5 → 20.1 ms. Decode measured
162.45 → 160.13 tok/s, 12.31 → 12.49 ms/window and 81.23 → 80.07 passes/s.

With 192 output tokens on Qwen4 at 8K and 16K, all eight pairs improved prefill
(9,959.9 → 10,069.6 tok/s) and first-token latency (13.5 ms earlier on average).
Live DFlash2 replies differed in all eight pairs. Decode measured 159.83 → 157.02 tok/s
and mean engine time rose by 8 ms. Different output sequences prevent an equal-work
decode comparison. A separate [width replay](../precision/qwen4-35b-a3b.md) without
CUTLASS matched all 1,536 output tokens and target logit hashes.

## Smaller expert loans

For unscaled native packs with MMQ on every layer, compact prefill skips the unused
FP16 weight buffers. Grouped weights can reuse the dense projection workspace because
the compute stream finishes the dense projection before gathering the group. Groups
that exceed the workspace keep separate buffers. The saved space reduces the number
of GPU experts displaced during prefill. `--exp prefill_compact=0` disables the full
compact layout.

Development A/B on an RTX 4090 at 450 W with the early ring refill setup above and
refill enabled throughout. Only the weight layout changed. Flash-Next ran eight
pairs per size across two runs with reversed size and variant order. Qwen4 ran four
pairs per size extending the same 1,023,483-token checkpoint. Slots are means.

| Model | Added tokens | Borrowed slots | Prefill tok/s separate → shared | Change |
|---|---:|---:|---:|---:|
| Flash-Next | 512 | 180 → 153 | 659.7 → 684.7 | +3.80% |
| Flash-Next | 2,048 | 365 → 337 | 1,773.8 → 1,726.3 | −2.68% |
| Flash-Next | 4,096 | 585 → 559 | 2,833.3 → 2,854.3 | +0.74% |
| Flash-Next | 6,144 | 919 → 893 | 3,694.8 → 3,700.0 | +0.14% |
| Flash-Next | 8,192 | 1,002 → 976 | 4,713.2 → 4,726.1 | +0.27% |
| Flash-Next | 16,384 | 1,785 → 1,758 | 7,883.8 → 7,895.5 | +0.15% |
| Qwen4 | 1,024 | 53 → 30.5 | 3,156.8 → 3,213.6 | +1.80% |
| Qwen4 | 4,096 | 311 → 288 | 7,360.6 → 7,456.4 | +1.30% |
| Qwen4 | 8,192 | 767.25 → 743.75 | 9,866.6 → 9,846.4 | −0.20% |
| Qwen4 | 16,384 | 1,519 → 1,496 | 10,125.0 → 10,174.3 | +0.49% |

Flash-Next saved 62.51 MiB. Aggregate prefill rose from 4,220.6 to 4,229.0 tok/s
(+0.20%). The two runs disagreed on the overall gain (+0.47% and −0.08%). At 8K
and 16K, 15 of 16 pairs improved. All 768 greedy tokens matched.

Qwen4 saved 38.01 MiB. Aggregate prefill rose from 8,919.6 to 8,970.9 tok/s
(+0.57%), improving in 12 of 16 pairs. Mean first-token latency fell from 845.1
to 840.2 ms. Live DFlash2 replies matched in 14 of 16 pairs.
Replaying the same verification widths in a separate build without CUTLASS matched
all 512 greedy tokens and target logit hashes across 16 pairs of 32-token replies.

With only 16 output tokens per timed request, decode measured 90.67 → 90.29 tok/s
for Flash-Next and 167.77 → 169.10 tok/s for Qwen4. These short runs do not
establish a change in sustained decode speed.
