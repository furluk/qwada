# CUTLASS audit · serving baselines

[简体中文](../zh/benchmarks/cutlass-measurements.md) · [Ranking](cutlass-audit.md) · [Timelines](cutlass-traces.md)

## Method · RTX 4090 at 450 W

Development runs on Windows, Ryzen 9 3950X, RTX 4090 at 450 W, driver 621.47,
Release engine at the planned-DMTP-chunk revision `f5a671a0`, CUDA 13.3,
local CUTLASS 4.9.0 enabled. Both UD-IQ4_XS packs, INT8 KV, exclusive CUDA,
RAM n-grams, full pinned mirror, −550 MiB VRAM reserve, automatic prefill,
16 workers, automatic affinity, CPU share 0.45, shipped placement profiles,
160 adaptive swaps every round with decay 0.85. Qwen4 used early fusion,
2,048 MiB prefill reuse and a DMTP probability threshold of 0.99.

Use the [WikiText prefix](context-residency.md) with the model's `conv` IDs,
inserting the training tokens two positions after the first 846. Start one
`qwada --serve` process per mode and repetition with prompt and conversation
caches and suffix drafting off. Warm up with 8,192 input tokens. Run `struct`, then
`prose`, then the conversation lengths in table order. Generate 256 greedy
tokens per request, width 8 for speculative modes and zero for plain.
Allow KV growth and placement history within each sweep. The configured modes
are Qwen4 DFlash2 and Flash-Next MTP. DMTP stays within 262,144 tokens.

Three fresh runs per mode, 21 warm-ups and 249 measured requests. All completed
256 tokens with zero prompt reuse and zero expert file reads. Report independent
per-cell medians from engine prompt and decode milliseconds excluding load.
No profiler or per-window timing in these runs. These comparisons allow adaptive placement. Routing, rounding and accepted drafts can differ.

The mirror used 16.25 GiB on Qwen4 and 56.24 GiB on Flash-Next. Initial maximum
loans were 3,160 Qwen4 slots (3,554 DMTP), 3,024 Flash slots (3,023 plain).
Free VRAM sampled after requests reached a minimum of 158 MiB. WDDM process memory
and available RAM were sampled during the series. Shared bytes include mapped
host allocations. Neither those counters nor stable throughput exclude transient paging.

## Qwen4 · RTX 4090 at 450 W

Each cell is **prefill / decode tok/s**. The two short fixtures have 109 and 30
input tokens. Setup dominates their prefill. A dash marks deferred extended DMTP.

| Input | Plain | MTP | DFlash2 | DMTP |
|---|---:|---:|---:|---:|
| struct | 3,825 / 257.5 | 3,993 / 908.4 | 3,964 / 984.6 | 2,746 / 900.1 |
| prose | 265 / 256.8 | 1,364 / 371.1 | 1,429 / 360.9 | 1,376 / 376.0 |
| 512 | 10,756 / 256.4 | 10,689 / 502.0 | 10,689 / 494.4 | 7,420 / 448.6 |
| 2,048 | 13,681 / 251.3 | 13,474 / 478.4 | 13,421 / 501.3 | 10,245 / 448.3 |
| 4,096 | 17,283 / 249.8 | 17,117 / 445.4 | 17,188 / 456.3 | 12,752 / 440.2 |
| 8,192 | 17,894 / 248.5 | 17,644 / 431.1 | 17,875 / 430.0 | 13,026 / 425.2 |
| 16,384 | 16,471 / 245.4 | 16,270 / 419.5 | 16,466 / 397.6 | 13,067 / 359.6 |
| 32,768 | 16,159 / 240.5 | 15,664 / 399.7 | 15,879 / 398.8 | 11,939 / 361.9 |
| 65,536 | 16,510 / 238.5 | 16,377 / 422.4 | 16,513 / 448.0 | 11,728 / 380.9 |
| 131,072 | 16,261 / 231.8 | 16,201 / 416.1 | 16,322 / 423.5 | 12,513 / 365.6 |
| 253,952 | 15,738 / 221.4 | 15,714 / 343.8 | 15,808 / 373.1 | 12,528 / 266.8 |
| 524,288 | 14,865 / 185.2 | 14,830 / 294.9 | 14,851 / 276.5 | — |
| 1,040,384 | 13,329 / 148.9 | 13,318 / 197.9 | 13,312 / 217.4 | — |

At 1,040,384 tokens, decode ranges were 148.4–149.7 plain, 186.4–202.7 MTP
and 213.2–219.8 DFlash2 tok/s. The prefill medians span just 17 tok/s.
Approximate first and last quarter rates from the closest progress samples
were 15,762 → 11,497 plain, 15,581 → 11,488 MTP and 15,774 → 11,476 DFlash2 tok/s.
KV capacity grows before the large request. See the [equal-sized chunk comparison](cutlass-traces.md).

## Flash-Next · RTX 4090 at 450 W

Each cell is **prefill / decode tok/s**. The short fixtures have 98 and 19 input tokens.

| Input | Plain | MTP | DFlash2 |
|---|---:|---:|---:|
| struct | 235 / 81.6 | 233 / 131.8 | 232 / 131.2 |
| prose | 58 / 83.8 | 113 / 98.1 | 113 / 94.7 |
| 512 | 705 / 90.9 | 692 / 114.1 | 680 / 111.2 |
| 2,048 | 1,977 / 107.9 | 1,859 / 144.5 | 1,823 / 142.1 |
| 4,096 | 3,217 / 105.9 | 3,125 / 146.9 | 3,046 / 150.9 |
| 8,192 | 4,824 / 110.5 | 4,726 / 152.2 | 4,656 / 141.2 |
| 16,384 | 7,901 / 105.6 | 7,846 / 140.5 | 7,712 / 135.2 |
| 32,768 | 8,223 / 105.3 | 8,163 / 125.0 | 8,123 / 131.9 |
| 65,536 | 8,333 / 102.5 | 8,295 / 144.5 | 8,257 / 137.2 |
| 131,072 | 8,347 / 100.3 | 8,314 / 130.7 | 8,297 / 118.6 |
| 253,952 | 8,217 / 88.6 | 8,170 / 116.5 | 8,185 / 116.1 |

At 253,952 tokens, decode ranged from 88.1–89.1 plain, 112.5–116.8 MTP and
106.3–120.0 DFlash2 tok/s. The two speculative modes overlap. At 32K DFlash2
delivered more tokens per second despite fewer passes per second.

## Verification and residency · RTX 4090 at 450 W

Q denotes Qwen4, F denotes Flash-Next. Count windows as emitted tokens minus
accepted drafts for these length-limited runs. Acceptance divides accepted by
offered drafts. Hit rate divides hits by lookups plus offloaded entries.
Full residency bypasses counting. Rounded 100.00% can include rare misses.
RAM is the request's RAM blob count. Offload counts routed decode entries
served by GPU reads outside its local expert slots. The units differ.

| Mode | Input | ms/window | Passes/s | Accept % | Slots | Hit % | RAM | Offload |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q plain | 8,192 | 4.02 | 248.5 | — | 10,240 | 100.00 | 0 | 0 |
| Q plain | 32,768 | 4.16 | 240.5 | — | 10,240 | 100.00 | 0 | 0 |
| Q plain | 253,952 | 4.52 | 221.4 | — | 10,240 | 100.00 | 0 | 0 |
| Q plain | 524,288 | 5.40 | 185.2 | — | 8,632 | 98.83 | 1,484 | 121 |
| Q plain | 1,040,384 | 6.71 | 148.9 | — | 5,044 | 93.56 | 7,209 | 1,261 |
| Q MTP | 8,192 | 5.77 | 173.5 | 61.0 | 10,240 | 100.00 | 0 | 0 |
| Q MTP | 32,768 | 5.99 | 167.1 | 60.6 | 10,240 | 100.00 | 0 | 0 |
| Q MTP | 253,952 | 7.09 | 141.0 | 61.4 | 10,072 | 100.00 | 6 | 0 |
| Q MTP | 524,288 | 6.99 | 143.0 | 56.6 | 7,921 | 98.49 | 2,124 | 129 |
| Q MTP | 1,040,384 | 11.48 | 87.1 | 60.2 | 3,986 | 87.63 | 13,760 | 2,737 |
| Q DFlash2 | 8,192 | 6.07 | 164.6 | 52.3 | 10,240 | 100.00 | 0 | 0 |
| Q DFlash2 | 32,768 | 6.11 | 163.6 | 53.2 | 10,240 | 100.00 | 0 | 0 |
| Q DFlash2 | 253,952 | 7.46 | 134.1 | 69.2 | 10,157 | 100.00 | 3 | 0 |
| Q DFlash2 | 524,288 | 7.29 | 137.2 | 41.7 | 8,193 | 98.84 | 1,927 | 175 |
| Q DFlash2 | 1,040,384 | 10.04 | 99.6 | 62.3 | 4,609 | 90.63 | 10,266 | 1,247 |
| Q DMTP | 8,192 | 5.47 | 182.7 | 65.5 | 10,240 | 100.00 | 0 | 0 |
| Q DMTP | 32,768 | 5.57 | 179.6 | 63.9 | 10,240 | 100.00 | 0 | 0 |
| Q DMTP | 253,952 | 6.48 | 154.2 | 58.1 | 9,158 | 99.65 | 545 | 25 |
| F plain | 8,192 | 9.05 | 110.5 | — | 7,962 | 91.28 | 12,190 | 0 |
| F plain | 32,768 | 9.50 | 105.3 | — | 7,868 | 90.30 | 13,565 | 0 |
| F plain | 253,952 | 11.28 | 88.6 | — | 6,625 | 84.87 | 21,585 | 0 |
| F MTP | 8,192 | 13.90 | 71.9 | 91.8 | 7,587 | 88.46 | 15,409 | 0 |
| F MTP | 32,768 | 14.03 | 71.3 | 90.2 | 7,487 | 85.85 | 19,485 | 0 |
| F MTP | 253,952 | 18.62 | 53.7 | 90.8 | 6,139 | 81.78 | 24,324 | 0 |
| F DFlash2 | 8,192 | 16.44 | 60.8 | 76.3 | 7,589 | 87.94 | 17,287 | 0 |
| F DFlash2 | 32,768 | 15.04 | 66.5 | 78.1 | 7,496 | 87.97 | 17,378 | 0 |
| F DFlash2 | 253,952 | 21.62 | 46.3 | 78.6 | 6,249 | 81.70 | 24,954 | 0 |

## Live continuations and images · RTX 4090 at 450 W

Separate Qwen4 diagnostics with `--decode-timing`, one engine per mode and
live prompt reuse enabled. After 8K warm-up and a 1,040,384-token prompt with
256 outputs, append the answer and a 128-token prompt three times, generating
128 tokens each time. The three reused lengths were 1,040,639, 1,040,895 and
1,041,151 in every mode. Each follow-up processed 129 fresh rows.
Host CPU time below refers to the original long request. Follow-up medians
describe three successive turns with differing acceptance.

| Mode | CPU experts ms/window | Follow-up prompt ms | Follow-up decode tok/s |
|---|---:|---:|---:|
| Plain | 1.04 | 189.0 | 157.9 |
| MTP | 4.17 | 210.8 | 280.3 |
| DFlash2 | 2.41 | 193.6 | 345.5 |

For the [image pair](cutlass-traces.md), median untraced encoder times over three
pairs including first use were 9 / 289 ms on Qwen4 and 10 / 296 ms on Flash-Next
(small / large). These exclude transfers of encoder weights and expert refill.
