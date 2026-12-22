# Progressive expert refill

[简体中文](../zh/benchmarks/progressive-refill.md)

## Decision

Keep synchronous refill for single-slot serving. The prototype moved the first token earlier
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
