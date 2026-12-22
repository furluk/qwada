# Selective prefill transfers

[简体中文](../zh/benchmarks/selective-prefill.md)

## Flash-Next

With a full pinned [expert mirror](full-mirror.md), a borrowed staging ring of at least
256 slots and fused expert grouping on every layer, the single-GPU path starts sending
nonresident experts during attention. It checks the current layer's routing counts once
the following number of copies has been issued. The thresholds use actual chunk rows.

| Rows | Initial copies per layer |
|---|---:|
| 6,144–6,400 | 160 |
| 6,401–7,680 | 192 |
| 7,681–12,288 | 224 |

For the remaining experts, only a zero row count suppresses a transfer. The issuer
keeps the same ring positions and CUDA events, so the next batch still waits for
all required weights. Other sizes and layouts retain the previous transfer schedule.
Use `--exp prefill_skip_empty=0` for a control run.

The [hybrid prefill comparison](hybrid-prefill.md) measures when computing
some experts on the CPU beats this transfer schedule.

## Development measurements · RTX 4090 at 450 W

Ryzen 9 3950X, Windows, exclusive CUDA, RAM n-grams, −550 MiB reserve, CUTLASS,
native MTP, 7,587 automatically sized slots before borrowing. Disable adaptive swaps, PCIe balancing,
suffix drafting and prompt caching. After one 8,192-token warm-up, run four pairs
per size in ABBA/BAAB order in one process, each with 16 greedy output tokens.
The first verification window processes the last prompt token.

| Prompt tokens | Prefill tok/s, all copies | Prefill tok/s, selective | Gain |
|---|---:|---:|---:|
| 6,145 | 3,413.0 | 3,616.5 | +5.96% |
| 6,401 | 3,553.1 | 3,755.7 | +5.70% |
| 7,168 | 3,964.0 | 4,152.2 | +4.75% |
| 7,681 | 4,234.7 | 4,424.6 | +4.48% |
| 8,192 | 4,495.5 | 4,675.8 | +4.01% |
| 10,240 | 5,460.0 | 5,629.2 | +3.10% |
| 12,288 | 6,277.0 | 6,397.7 | +1.92% |

Selective transfers won all 28 pairs. Aggregate prefill rose from 4,512.2 to
4,702.8 tok/s (+4.22%). Mean engine prefill time fell from 1,840 to 1,765 ms.
Decode measured 88.96 → 88.60 tok/s, 18.51 → 18.59 ms/window and 54.01 → 53.79
passes/s. All 448 greedy tokens matched.

A separate four-prompt sweep measured 2.47, 1.40 and 1.07 GB of avoided transfers
at 6,145, 8,192 and 12,288 tokens. Waiting after only 96 transfers at 8,192 tokens
saved 2.71 GB but increased prefill from 1,832 to 1,964 ms. Sending enough experts
during attention matters more than minimizing bytes.

### Cache sizing

Forcing `--expert-cache 7500` gave 7,687 slots (17.60 GiB). The loader treats the
count as a byte budget at the largest expert size, then packs variable-sized slots.
Automatic sizing also accounts for allocations after the cache. Keep automatic sizing
and check actual slots and decode waits before comparing prefill schedules.

The forced run reported 121 MiB free. Its two arms decoded at 23.88 and 24.00 tok/s.
Repeating the same prompts on the same binary with automatic sizing gave 179 MiB free.
Across both arms, GPU wait fell from 53.54 to 4.79 ms/window while CPU expert time
changed from 12.12 to 12.28 ms/window. This is consistent with memory pressure.
The timings do not measure paging directly.

With the tuned engine settings, including adaptive swaps, shared PCIe balancing and
the hybrid conversation cache, automatic sizing gave 7,541 slots. A separate build
without CUTLASS decoded 576 tokens at 141.0 tok/s (13.05 ms/window, 76.64 passes/s)
across three fresh 8,192-token prompts after warm-up, 192 greedy tokens each.

## Qwen4

Keep the existing schedule. On the same RTX 4090 at 450 W, an 8,192-token extension
of a 1,023,483-token DFlash2 checkpoint took 843 ms. Checking after 96 copies saved
502 MB but took 931 ms. Checking after 160 saved only 31 MB and took 843 ms.
These were four runs per cutoff with adaptive swaps disabled and elastic KV enabled.

## Short MMQ chunks

With partial residency, MMQ can read aligned native weights directly in the staging
ring when neither product reads past a matrix and the layout needs no conversion
or extra scales. In the routed-only walk, predicted copies precede on-demand copies
on the same stream. One wait covers the group. Slots become reusable after the down
product. The streamed walk still releases the slots after gathering.

Development A/B on an RTX 4090 at 450 W, Ryzen 9 3950X, Windows, exclusive CUDA,
RAM n-grams, full pinned mirror, automatic expert sizing, −550 MiB reserve, CPU share
0.45 and no CUTLASS. Disable adaptive swaps, PCIe balancing and suffix drafting.
After an 8K warm-up, run four pairs per size in ABBA/BAAB order with 16 greedy
output tokens. Qwen4 used DFlash2 with elastic KV, an extra 16K warm-up and a
1,023,483-token checkpoint. The final prompt token enters verification.

| Added tokens | Qwen4 prefill tok/s gathered → direct | Change |
|---:|---:|---:|
| 256 | 1,044.2 → 1,071.7 | +2.64% |
| 512 | 1,897.7 → 1,907.1 | +0.49% |
| 1,024 | 3,195.5 → 3,217.8 | +0.70% |
| 1,536 | 4,236.1 → 4,250.1 | +0.33% |
| 2,048 | 4,949.5 → 5,056.5 | +2.16% |

Aggregate Qwen4 prefill rose from 3,335.4 to 3,376.9 tok/s (+1.24%). The median
saving was 1.9 ms, with 15 wins in 20 pairs. Two pairs saved over 20 ms each.
Decode measured 176.41 → 179.22 tok/s, 13.54 → 13.23 ms/window and 73.87 → 75.61
passes/s. All 320 greedy tokens matched.

A second run reversed the size and variant order, used different prompts and
replayed DFlash2 verification widths within pairs. Prefill rose by 0.13% (13 of
20 pairs, median 0.95 ms saved). All 640 greedy tokens and target logit hashes
matched. The size of the speedup varies with the workload.

Flash-Next needs padded down weights. A separate prototype grouped its copies and
waited once per group. With native MTP and fresh prompts of 256, 512, 1,024, 2,048,
4,096, 5,120 and 6,144 tokens, prefill fell from 2,362.9 to 2,328.9 tok/s (−1.44%).
Decode measured 88.39 → 87.50 tok/s, 17.85 → 18.03 ms/window and 56.04 → 55.47
passes/s. All 448 tokens matched. Keep the per-expert copies on this path.

## Flash-Next CPU completion

Development A/B on the same Ryzen 9 3950X and RTX 4090 at 450 W with the short
MMQ setup, 16 workers and four L3 groups. Each prototype ran against row splitting
and blocking waits in its own session with fresh 512, 1,024, 2,048, 4,096 and 6,144-token prompts.
All 320 greedy tokens matched in each comparison.

| Prototype | Prefill tok/s | Faster pairs | Decode tok/s |
|---|---:|---:|---:|
| One worker per whole expert in large batches, busiest first | 2,295.0 → 2,322.7 | 12/20 | 85.42 → 84.01 |
| New coordinating thread per layer | 2,311.1 → 2,265.2 | 8/20 | 83.74 → 84.54 |
| Yield while checking completion for up to 25 ms per layer | 2,321.4 → 2,379.2 | 16/20 | 84.54 → 82.30 |

Time the wait for CPU results separately from the subsequent CUDA upload call.
Across 960 layer waits per variant, the delay from worker completion to the host
resuming, capped at the wait duration, peaked at 126.4 ms on the baseline.
Yielding reduced the average sum of these delays from 37.35 to 4.53 ms per prompt.
Task startup averaged 1.41 ms per prompt in both arms. Upload calls took 3.84 →
3.54 ms in total per prompt. These are host timings and exclude asynchronous DMA.

With 16-token replies, yielding improved prefill by 2.49% but decode measured
18.47 → 18.97 ms/window (54.16 → 52.73 passes/s).

### Whole experts and yielding together

Development runs on the same Ryzen 9 3950X and RTX 4090 at 450 W. Use the five
prompt sizes above, a full pinned mirror, RAM n-grams and 7,587 automatic GPU
slots. Keep adaptive swaps, suffix drafting and prefix reuse off. Flash-Next
plans experts on the GPU. The host planner's shared PCIe fit does not run.

Each session warms up at 8K then runs four different prompts per length with all
four schedules in one process. Rotate the order so each schedule occupies each
position once per length. Generate up to 192 greedy tokens with native MTP.

- **Split** distributes each CPU expert's rows across workers.
- **Whole** assigns the entire expert to one worker in batches of at least 34
  experts (twice the participating threads), starting with the most routed rows.
  Smaller batches still split rows. The prototype passed all 1,602 comparisons
  across nine formats in `pool_native_test`.
- **Yield** checks for completion and yields the host thread between checks for
  up to 25 ms per layer, then falls back to a blocking wait.

CPU utilization is process CPU time divided by wall time across all 32 logical
processors. CPU seconds sum user and kernel time per prompt through the prefill
response. Engine time sums prefill and decode. Rates use summed stage times.

The first session timed each layer. Mean accumulated delay after the CPU task
finished fell from 57.04 to 0.98 ms with yielding alone. Whole experts alone
measured 36.37 ms and both changes together measured 1.72 ms. With yielding,
whole experts shortened the CPU tasks by another 10.67 ms per prompt and improved
prefill in 19 of 20 comparisons. Mean engine time fell by only 1.34 ms.

The repeat removed layer timing, changed prompts and reversed length order. Split
plus yield gained 4.70% then 2.57% over split, and whole plus yield gained 5.98%
then 3.03%. Whole alone varied from +3.36% to −1.48%. The latter includes a
2,127 ms prefill at 6,144 tokens against 1,642 ms on split. Across both runs,
all four schedules matched on 7,680 greedy tokens each, verification window
counts and GPU hit counts. These are pooled results for 40 prompts per schedule.

| Schedule | Prefill tok/s | Decode tok/s | ms/window | Passes/s | Prefill CPU | CPU s/prompt, prefill | Engine ms/prompt |
|---|---:|---:|---:|---:|---:|---:|---:|
| Split | 2,328.0 | 110.63 | 16.45 | 60.77 | 48.3% | 18.55 | 2,923.2 |
| Split + yield | 2,412.8 | 110.58 | 16.46 | 60.75 | 49.8% | 18.43 | 2,882.1 |
| Whole | 2,349.6 | 110.31 | 16.50 | 60.60 | 47.9% | 18.23 | 2,917.2 |
| Whole + yield | 2,433.0 | 110.24 | 16.51 | 60.56 | 49.9% | 18.27 | 2,878.1 |

Yielding saved 41.0 ms of engine time per prompt and the short
decode slowdown did not repeat. Adding whole experts helped prefill in 32 of 40
comparisons but only 22 of 40 complete requests. The extra mean saving was
9.5 ms for prefill and 4.0 ms overall. Paired 95% bootstrap intervals were
5.1 to 14.2 ms and −11.0 to 19.3 ms respectively (4,000 resamples within
session and length).

Flash-Next prefill uses both changes by default when the CPU handles experts.
The cutoff per batch is twice the number of participating threads, including
the coordinator, or `2 × (active workers + 1)`. Below that cutoff the host still yields while
workers split rows. Qwen4 and decode retain their existing schedules.

The release build replayed the second session's 20 prompts on the RTX 4090
at 450 W. All 3,840 greedy tokens matched all four schedules. This unpaired
check measured 2,432.0 tok/s prefill and 108.32 tok/s decode.

### Preparing CPU activations

Development A/B on the same Ryzen 9 3950X and RTX 4090 at 450 W. Keep whole
experts and yielding enabled. After an 8K warm-up, use four pairs per length
in ABBA/BAAB order at 1,024, 4,096, 512, 6,144 and 2,048 tokens, with 64 greedy
output tokens. Time the wait for the activation download, quantization and
CPU expert work separately. These overlap GPU work.

Dividing quantization into 16-token tasks for the CPU pool cut mean quantization
time from 21.05 to 7.96 ms per prompt. Prefill rose from 2,441.3 to 2,446.2 tok/s
(+0.20%, 12 of 20 pairs faster). Decode measured 103.28 → 104.65 tok/s,
17.17 → 16.94 ms/window and 58.26 → 59.03 passes/s. All 1,280 greedy tokens
matched. Both arms downloaded the full activation matrix. The baseline spent
100.24 ms per prompt waiting for this transfer.

### Selective activation downloads

For grouped Flash-Next prefill with at least 768 chunk rows, mapped host
buffers, at least two picks per token and fewer CPU picks than tokens, send
each token's activation to the CPU only once if a CPU expert needs it. Reuse
the routing ID buffer for the token list and its inverse. The gather copies
FP32 bits into pinned RAM. Other cases use the full download. Use
`--exp prefill_cpu_gather=0` for the full download on every layer.

In the same development setup on the RTX 4090 at 450 W, the prototype used
selective downloads even at 512 tokens. The mean wait for the activation
transfer fell from 100.62 to 2.94 ms per prompt. Prefill rose from 2,428.0
to 2,548.4 tok/s (+4.96%, 19 of 20 pairs faster). Decode measured 103.23 →
102.73 tok/s, 17.17 → 17.26 ms/window and 58.23 → 57.95 passes/s. All 1,280
greedy tokens matched. At 512 tokens the mean prefill time rose by 8.9 ms.

The integrated version used different prompts, BAAB/ABBA order, 96 greedy
outputs and no layer timers on the same RTX 4090 at 450 W. The final prompt
token enters verification, so a 768-token prompt has 767 prefill rows.

| Prompt tokens | Full download tok/s | Selective tok/s | Faster pairs |
|---:|---:|---:|---:|
| 769 | 913.2 | 981.1 | 4/4 |
| 1,024 | 1,159.2 | 1,197.6 | 4/4 |
| 2,048 | 1,920.3 | 1,945.2 | 3/4 |
| 4,096 | 3,050.1 | 3,220.9 | 4/4 |
| 6,144 | 3,869.3 | 4,111.6 | 4/4 |

Across these 20 pairs prefill rose from 2,460.5 to 2,580.0 tok/s (+4.86%).
Mean time to first token fell by 50.1 ms. Decode measured 106.08 → 106.66 tok/s,
16.53 → 16.44 ms/window and 60.50 → 60.83 passes/s. Four more pairs at 768
tokens used full downloads in both arms. All 2,304 greedy tokens and verification
window counts matched across the 24 pairs.

### Parallel quantization with selective downloads

The CPU pool quantizes independent groups of 16 rows after the download
finishes. All groups finish before the first expert job starts. Unused rows
stay untouched. With selective downloads, the number of rows is the number of
distinct tokens routed to the CPU in that layer. Flash-Next uses the pool by
default for selective downloads and stays serial for full downloads. Use
`--exp prefill_cpu_quant=0` for serial or `--exp prefill_cpu_quant=1` to
also parallelize full downloads. Fewer than 64 input rows always run serially.
This scheduling change leaves Qwen4 and decode alone.

Development measurements on the Ryzen 9 3950X and RTX 4090 at 450 W.
`pool_native_test --bench` matched the serial quantizers byte for byte across
nine formats, with and without L3 splitting. For 256 cached rows, 15 workers
and the coordinator, IQ4_XS took 255.8 → 19.6 µs (10.2 →
133.7 GB/s of input, median of 51 runs). This measures cache throughput.

The engine used 16 workers, whole experts, yielding and selective downloads.
After an 8K warm-up, compare serial and parallel quantization in four pairs
per length at 256, 512, 769, 1,024, 2,048, 4,096 and 6,144 prompt tokens.
The first session used BAAB/ABBA and 96 greedy outputs (32 at 256 and 512).
Across the five lengths eligible for selective downloads, mean quantization
time fell from 18.32 to 7.23 ms per prompt. A repeat used different prompts,
ABBA/BAAB, 48 greedy outputs and no layer timers. A third session repeated
the five longer sizes with new prompts and 192 greedy outputs.

| Output tokens | Prefill tok/s, serial → pool | Decode tok/s | ms/window | Passes/s |
|---:|---:|---:|---:|---:|
| 96 | 2,580.3 → 2,586.9 | 107.04 → 105.14 | 16.38 → 16.68 | 61.05 → 59.96 |
| 48 | 2,529.5 → 2,521.0 | 98.82 → 98.30 | 16.69 → 16.78 | 59.91 → 59.60 |
| 192 | 2,551.9 → 2,554.0 | 111.66 → 111.52 | 16.26 → 16.28 | 61.50 → 61.42 |

The table covers 60 pairs at 769–6,144 tokens. Prefill was flat (2,553.7 tok/s
in both arms). Mean time to first token was 1,126.5 ms in both. Process CPU
time through prefill was 17.99 → 18.06 s per prompt. Decode measured 108.32 →
107.59 tok/s. Paired 95% bootstrap intervals for the changes were −0.44% to
+0.39% for prefill and −1.70% to +0.44% for decode (4,000 resamples within
session and length). The faster quantization may help under concurrency,
which these single-slot runs did not measure.

For the 16 pairs at 256 and 512 tokens, forcing parallel quantization increased
mean time to first token from 673.8 to 682.8 ms. All 7,360 greedy output tokens,
verification window counts and GPU hit counts matched across the 76 pairs.
