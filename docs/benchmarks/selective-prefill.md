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
