# Flash-Next hybrid prefill

[简体中文](../zh/benchmarks/hybrid-prefill.md)

## Development measurements · RTX 4090 at 450 W

Flash-Next normally switches to GPU streaming at 6,144 **chunk rows**.
The experiment extends the short-chunk path, which predicts the next layer's
experts and gives some lightly used experts to the CPU. The control uses
[selective streaming](selective-prefill.md) where eligible. Both use the
same IQ4_XS pack. The experiment changes expert placement, staging space
and kernel selection together.

Windows, Ryzen 9 3950X, one slot, exclusive CUDA, release build without
CUTLASS, int8 KV, RAM n-grams, full pinned mirror, −550 MiB reserve,
7,587 automatic GPU slots before borrowing, CPU share 0.45 and 16 workers.
Adaptive swaps, PCIe balancing, suffix drafting and prompt caching were off.

Each pair used the same prompt with 16 greedy outputs and native MTP.
One prompt token goes to verification, so 6,144 rows means 6,145 prompt
tokens. Rates divide total prompt tokens by total engine prefill time.
Each session warmed both paths at 8,192 rows. The first used ABBA/BAAB,
the second BAAB/ABBA with different prompts. Each request ran one chunk.

| Rows | Streaming tok/s | Hybrid tok/s | Gain | Hybrid wins |
|---:|---:|---:|---:|---:|
| 6,144 | 3,679.5 | 4,047.7 | +10.01% | 8/8 |
| 6,400 | 3,836.3 | 4,136.9 | +7.83% | 4/4 |
| 6,401 | 3,806.4 | 4,137.9 | +8.71% | 4/4 |
| 6,656 | 3,947.0 | 4,208.9 | +6.64% | 4/4 |
| 7,168 | 4,224.0 | 4,357.7 | +3.17% | 4/4 |
| 7,680 | 4,495.6 | 4,500.1 | +0.10% | 2/4 |
| 7,681 | 4,472.3 | 4,481.1 | +0.20% | 2/4 |
| 8,192 | 4,732.4 | 4,608.9 | −2.61% | 0/8 |
| 10,240 | 5,688.6 | 4,995.2 | −12.19% | 0/4 |
| 12,288 | 6,435.6 | 5,360.2 | −16.71% | 0/4 |
| 16,384 | 7,778.0 | 5,893.2 | −24.23% | 0/4 |

Across the 24 pairs through 7,168 rows, hybrid saved 119.5 ms per request
(3,863.2 → 4,159.1 tok/s, +7.66%). Mean recorded expert copies fell from
16,844 to 12,125, including speculative copies. Process CPU time through
prefill rose from 3.35 to 22.50 CPU-seconds per request. This cost could
matter for simultaneous requests. The sweep measures single-slot latency.

At 7,680 and 7,681 rows, hybrid still avoided more than 4,000 copies
per request, yet the two paths took nearly the same time. Copy counts
alone cannot predict the crossover. The fused kernels batch more rows
per expert as chunks grow and streaming overlaps attention.

## Testing the cutoff

A third session compared streaming thresholds of 6,144 and 7,169 rows
in ABBA/BAAB order. Hybrid won four more pairs at 6,656 rows and three
of four at 7,168. Across all three sessions at 6,144–7,168 rows it won
31 of 32 pairs, improving prefill from 3,916.3 to 4,180.0 tok/s (+6.73%)
and saving 106 ms per prompt. CPU time rose from 3.34 to 22.61 seconds.

The threshold also sizes scratch for a short final chunk. Raising it
globally borrowed more expert slots even when both arms streamed.

| Rows | GPU resident experts, old → raised | Prefill change | Greedy matches |
|---:|---:|---:|---:|
| 7,169 | 6,656 → 6,597 | −0.68% | 4/4 |
| 8,192 | 6,611 → 6,574 | −0.43% | 4/4 |
| 12,288 | 6,294 → 6,294 | +0.06% | 4/4 |
| 16,384 | 5,806 → 5,806 | +0.14% | 4/4 |

Both smaller sizes slowed in every pair. A candidate for single-slot use
would choose hybrid only for standalone chunks of 6,144–7,168 rows before
planning the loan. Longer prompts would keep the existing scratch layout.
The tests do not cover tails of multi-chunk reads or a nearly full KV cache.

## Placement and quality

In the 32 pairs through 7,168 rows, 23 greedy continuations matched
exactly. To keep the scored text identical after a disagreement, a separate
development build scored 96 teacher-forced tokens in three-row verification
windows after each 6,657-token WikiText-2 prompt (6,656 prefill rows).
The 19 prompts started 2,048 tokens apart from offset zero. Their prefixes
overlap and the scored spans are disjoint.

| Metric over 1,824 positions | Streaming | Hybrid |
|---|---:|---:|
| Text perplexity | 2.7036 | 2.6972 |
| Top-1 accuracy against the text | 74.34% | 74.40% |

Hybrid had lower perplexity on 10 of 19 prompts. The pooled change was
−0.24% (approximate 95% interval −1.04% to +0.57% from 10,000 paired
prompt bootstrap samples). The paths agreed on 1,775 top choices (97.31%).
Mean KL(streaming ‖ hybrid) was 0.00863 nats over the full vocabulary.
This measures drift between two quantized paths. A matching Flash-Next
BF16 reference was unavailable, so [quality equivalence](../precision/quality.md)
remains open. The standard 256-row quality prefill misses this crossover.
