# Full expert mirror performance plan

[简体中文](../zh/benchmarks/full-mirror.md)

Use the tuned configuration on a Ryzen 9 3950X and an RTX 4090 at 450 W. Verify the full pinned mirror at startup,
keep exclusive CUDA and RAM n-grams, and use separate temporary conversation storage. Keep the current precision
and the −550 MiB reserve. Defer FP8 and DMTP contexts beyond 262,144 positions.

## Work in order

1. **Expert transfers.** Measure host-to-device bytes, copy count, PCIe rate, GPU activity and copy/compute overlap.
   Test combining adjacent transfers where the pinned source and GPU destination are both contiguous.
   Separate prefill staging, adaptive promotions and [refill after a prompt loan](progressive-refill.md) from context shrink.
2. **CPU experts.** Measure the longest gate/up and down tasks, worker stalls and work crossing L3 groups
   on both CCDs. Revisit prefetch handoff and task sizes for the slowest batches.
3. **Adaptive placement.** Replay switches, related follow-ups and repeats with fixed inputs. Track expert hits,
   promotions, CPU time, draft acceptance and changes in rounding before testing live generation.
4. **GPU kernels.** Revisit attention and routed experts where traces show exposed GPU time.
   Check L2 hit rates and DRAM traffic by shape. Keep profiler runs separate from throughput measurements.
5. **Qwen4 dense prefill.** Profile input projections and surrounding memory traffic. Recheck candidate
   tiling or fusion only with output parity and full-prompt timings.

## Baseline and acceptance

Measure 8,192 and 1,048,064 tokens on Qwen4 with DFlash2, and 8,192 and 261,632 on Flash-Next
with native MTP. Leave space for generation. Include a long continuation and a fresh short prompt after shrink.
Report prefill and decode tokens/s, ms per verification window, first-token and total latency.
Use repeated alternating runs for decisions. Compare identical token sequences and placements where possible.
Check greedy identity for arithmetic-preserving changes and use the [quality gate](../precision/quality.md)
if arithmetic or expert assignment changes. A kernel speedup alone does not justify changing the single-slot default.
If another bottleneck masks a gain, record the shape, timings, bottleneck and repro steps for later multi-slot tests.
Keep scratch and state safe for independent slots. Recheck aggregate throughput and per-request latency under load.

## Development baseline · RTX 4090, 450 W

Single observations at `24f05c13` after an 8K warm-up, with the tuned placement and hybrid cache.
Generate 192 greedy tokens at 8K and 384 at long context. CPU time is included in the verification
window and can overlap GPU work. First token and total are wall times at the client.

| Model | Input | Prefill tok/s | Decode tok/s | ms/window | CPU ms/window | First token ms | Total ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 | 8,192 | 15,369.6 | 380.4 | 5.80 | 0.00 | 575 | 1,075 |
| Qwen4 | 1,048,064 | 13,156.8 | 224.6 | 12.04 | 3.80 | 79,924 | 81,611 |
| Flash-Next | 8,192 | 4,142.8 | 127.0 | 14.97 | 7.52 | 2,083 | 3,567 |
| Flash-Next | 261,632 | 8,137.8 | 112.9 | 17.62 | 9.36 | 32,280 | 35,631 |

At long context Qwen4 held 4,615 of 10,240 GPU slots and recorded 3,930 adaptive promotions.
Flash-Next held 6,090 of 7,541 and recorded 6,361 promotions. Returning to 8K took 986 and 352 ms
respectively for KV shrink and slot recovery combined. Both models had pinned copies of all displaced experts.

An immediate edit to the long prompt forced completion of the outgoing disk snapshot. This accounted for
16.29 of 19.64 s of Qwen4 prefill and 4.74 of 8.93 s on Flash-Next. Track this separately from an append
to the current conversation. Neither timing measures expert file reads.

## Step 1 · Flash-Next staging · RTX 4090, 450 W

In a separate CUDA trace, grouping reduced the 8K staging calls from 18,177 to 5,204 for the same 44.65 GB.
The grouped copies averaged 25.69 GB/s over the staging interval. Of 1,708 ms copying, 905 ms overlapped kernels.
At 16K, 1,676 of 1,769 ms overlapped kernels. The remaining opportunity falls as compute grows.

Development A/B with the profiler off, fixed placement, no cache reuse, no adaptive swaps or suffix drafting.
Alternate single and grouped copies in ABBA/BAAB order after four warm-ups. Use the same prompt per pair
and generate 24 greedy tokens. Rates use mean prefill duration. Each row had identical output IDs.

| Fixture | Input | Runs per arm | Single tok/s | Grouped tok/s | Change |
|---|---:|---:|---:|---:|---:|
| conv | 8,192 | 4 | 4,362.2 | 4,410.5 | +1.11% |
| conv | 16,384 | 4 | 7,672.1 | 7,724.4 | +0.68% |
| struct | 6,400 | 2 | 3,456.0 | 3,481.7 | +0.74% |
| struct | 8,192 | 2 | 4,351.9 | 4,409.6 | +1.33% |
| struct | 10,240 | 2 | 5,353.8 | 5,413.1 | +1.11% |
| struct | 13,520 | 2 | 6,483.5 | 5,360.3 | −17.32% |
| struct | 13,520¹ | 4 | 6,537.1 | 6,571.3 | +0.52% |
| struct | 32,768 | 2 | 8,088.9 | 8,076.9 | −0.15% |

¹ Repeat after one 2,987 ms grouped request. The delay did not recur in four trials (2,056–2,058 ms).
Its cause is unknown. Keep the original observation.

At 8K, mean prefill plus generation time fell from 2,115 to 2,096 ms on conv and from 2,221 to 2,201 ms
on struct. No decode speedup is assumed. The rebuilt release binary matched all 288 greedy token IDs
across 12 requests, including the 32K fallback.

## Step 1 · Qwen4 staging · RTX 4090, 450 W

The shared policy groups up to eight adjacent pinned blobs in one layer on either model. It requires
single-GPU streaming, a full pinned mirror, borrowed staging and at most 16,384 tokens **per chunk**.
Each slot keeps its own readiness event. Gaps, wraparound and unreleased slots end a group.

The development experiment allowed grouping even above 16K. Three runs per arm with DFlash2 and
adaptive swaps disabled averaged 13,192 → 13,182 tok/s on a cold 1,023,488-token prompt. A matched
pair transferred 475.68 GB each in 279,168 → 59,074 calls. Larger chunks retain individual copies.

With a fixed CPU/GPU split, replaying two branches from the same 1,023,483-token checkpoint four
times per arm gave 9,268 → 9,316 tok/s for 8K and 9,837 → 9,837 for 16K. At 8K all greedy IDs
matched per prompt. One 16K prompt varied between two single-copy runs. Live continuations also
varied as placement and history changed. No consistent Qwen4 speedup or full-run identity claim.

## Spare VRAM with a partial GPU cache · RTX 4090, 450 W

With a full pinned mirror, one GPU, no peer and no batching, prefill uses available VRAM for scratch
before borrowing expert slots by default. The staging ring remains allocated for off-card experts.
With no headroom or a failed allocation, prefill borrows slots as usual. Use
`--exp prefill_partial_spare=0` to disable this behavior for a partial GPU cache.

Development A/B with Qwen4, DFlash2, elastic KV, fixed CPU share, adaptive swaps off and 24 greedy
output tokens. Alternate settings on two branches of a 1,023,483-token checkpoint. Count only full
branch reads. Medians include 3–4 runs per setting at each length and 7 at 8K.

| New tokens | Slots borrowed, off → on | Prefill ms, off → on | Throughput change |
|---:|---:|---:|---:|
| 512 | 360 → 55 | 317.8 → 291.9 | +8.9% |
| 1,024 | 431 → 117 | 367.5 → 343.5 | +7.0% |
| 2,048 | 573 → 280 | 458.4 → 437.9 | +4.7% |
| 4,096 | 730 → 415 | 599.7 → 577.9 | +3.8% |
| 8,192 | 1,140 → 827 | 884.4 → 876.1 | +0.9% |
| 16,384 | 1,907 → 1,592 | 1,666.1 → 1,659.1 | +0.4% |

Flash-Next with native MTP and automatic placement had no spare CUDA memory on any of nine requests.
The expert cache shrank from 7,541 to 6,090 slots as context grew to 256,627 tokens and returned to
7,541 on a fresh 8K prompt. Neither model read expert blobs from disk during these requests.

## Flash-Next with fewer GPU experts · RTX 4090, 450 W

With native MTP, `--expert-cache 6000` left 812 MiB available to CUDA. Slot sizes vary by layer.
Keep the same reserve, disable adaptive swaps and suffix drafting, and run one sequence per setting.
After warm-up, measure 12 fresh prompts (512–16,384 tokens), a 235,520-token prompt, six branches
and a fresh 8K prompt. Rates use total tokens divided by total stage time across the 20 requests.

| Initial slots | Spare VRAM | Prefill tok/s | Decode tok/s | Client total s |
|---:|---|---:|---:|---:|
| 7,541 (auto) | None available | 5,871.8 | 92.0 | 74.20 |
| 6,998 | Default | 5,863.1 | 86.0 | 75.25 |
| 6,998 | Disabled | 5,827.7 | 86.9 | 75.46 |

At 6,998 slots, using spare VRAM improved fresh-prompt prefill by 1.7% but slowed branch prefill
by 1.3%. All 1,392 greedy tokens including warm-up matched across the two settings. Changing cache
size changed 12 of 21 continuations. Automatic placement had the shortest total time.

## Reusing predicted expert slots · RTX 4090, 450 W

The copy stream waits until the compute stream has finished reading the previous layer's predictions.
Both layers can therefore use the same slots. For short Flash-Next layouts from 4,096 tokens, prefetch
up to 96 experts in a 128-slot ring. Qwen4 keeps its short fused ring. A short tail in a streamed layout
keeps half the slots beyond the staging area for predictions.

Development A/B with Flash-Next, native MTP, 7,587 GPU slots, no adaptive swaps, suffix drafting or
prefix reuse. Three prompts per length after warm-up, 24 greedy tokens each. Rates use summed stage times.

| Input tokens | Requests | Prefill tok/s, separate → shared | Change |
|---:|---:|---:|---:|
| 512–3,840 | 15 | 1,839 → 1,830 | −0.5% |
| 4,096–5,888 | 12 | 3,026 → 3,206 | +5.9% |
| 6,144 | 3 | 3,679 → 3,696 | +0.4% |
| 8,192 | 3 | 4,413 → 4,412 | <0.1% |

Across all 33 requests prefill rose from 2,829 to 2,892 tok/s, decode was 91.9 → 91.8 tok/s and
client time fell from 56.23 to 55.27 s. All 816 greedy IDs including warm-up matched.

Qwen4 with DFlash2 used elastic KV, a fixed CPU share and no adaptive swaps or suffix drafting.
Run the builds in ABBA order. After an 8K warm-up and a 1,023,488-token prompt, replay six branches
per length from the same 1,023,483-token prefix, generating eight tokens each. GPU slot counts
matched across builds at every step (4,600–4,678 on branches). Rates include all stage timings.

| New tokens | Requests per build | Prefill tok/s, separate → shared | Change |
|---:|---:|---:|---:|
| 512–1,792 | 48 | 3,386.3 → 3,405.2 | +0.56% |
| 2,048 and 4,096 | 24 | 6,125.4 → 6,087.2 | −0.62% |
| All branches | 72 | 4,512.5 → 4,515.7 | +0.07% |
| 1,023,488 | 2 | 13,191.9 → 13,191.5 | <0.01% |

Shared slots saved a median 3.25 ms across the 48 short pairs and won 41 of them. Across all
branches the order reversed the overall result. There was no consistent throughput gain.
Greedy outputs matched in 71 of 72 pairs. Both variants of the remaining continuation also
occurred on the baseline. Fully resident layouts skip the prediction buffer.

## Qwen4 paired hyper-connection projections · RTX 4090, 450 W

At 8,192 rows the isolated BF16 projections read 267.3 → 149.6 MB from DRAM in the tile sweep.
The L2 read hit rate rose from 72.2% to 84.6% with 4,096-row tiles. Letting each tile choose its own
algorithm changed rounding. Selecting algorithms for the full chunk matched every output in the
projection tests. At 8,191 rows the latter took 368.6 → 285.2 µs per pair (94.7 → 122.4 TFLOP/s).

Development ABBA with DFlash2, 10,240 GPU slots, INT8 KV, early fusion, RAM n-grams and the full
mirror. Disable prefix reuse, adaptive swaps, suffix drafting and PCIe balancing. Run `qwada-bench`
twice per start with seed 8731, conv followed by six prefill depths. Compare the original build
with [tiled projections](../precision/qwen4-35b-a3b.md) enabled. Rates use summed stage times.

| Workload | Original | Tiled |
|---|---:|---:|
| Prefill 6,283–13,777 tokens, tok/s | 15,646.0 | 15,703.1 |
| Same depths, second repetition only, tok/s | 15,903.6 | 16,041.9 |
| Prefill 16,687 tokens, outside tile range, tok/s | 16,026.3 | 15,988.7 |
| Conv decode, tok/s | 473.01 | 470.73 |
| Decode ms/window | 5.832 | 5.853 |
| Decode passes/s | 171.46 | 170.86 |

Eligible prefill improved by 0.36% overall and 0.87% on the second repetition. At 8,168 tokens
it gained 1.36%. Decode varied by about half a percent. A separate
Flash-Next prototype gained 0.10% across 12 pairs at 8,192–13,520 tokens and was dropped.

## Tiled normalization · RTX 4090, 450 W

Qwen4 now updates and normalizes each eligible tile before projecting it by default. In an isolated
8,191-row test the attention update plus projections took 995.6 → 982.8 µs and the expert combine
plus projections took 1,485.1 → 1,472.6 µs. Smaller tiles lost time to the projection calls.

Development comparison with the same placement and drafting settings as above. Warm each size,
then rotate four variants over four matched prompts per size, reversing size order in the second
session. Across 48 pairs at 6,144–14,336 input tokens, adding normalization to projection tiling
improved prefill from 16,817.8 to 16,877.9 tok/s (+0.36%). It saved a median 1.55 ms and won
45 pairs. Both paths used the same scratch allocation.

Reserving 48 MiB of L2 for the normalized rows improved the isolated stages but reduced overall
prefill by 3.44% against projection tiling alone. Reservations of 16, 24 and 32 MiB also failed
to beat tiled normalization without a reservation. The engine leaves cache policy unchanged.

In a separate ABBA with the same `qwada-bench` settings as above, eligible prefill changed
from 15,723.8 to 15,727.6 tok/s (+0.02%). Second repetitions alone changed from 16,019.2 to
16,006.6 tok/s (−0.08%). Decode changed from 469.77 to 469.52 tok/s and 170.17 to 170.20 passes/s,
both averaging 5.876 ms/window. These runs show no consistent overall speedup.

### L2 timing breakdown · RTX 4090, 450 W

With tiled normalization enabled, rotate four policies over matched 8,192-token prompts.
Warm each once and average eight runs per policy with the same synchronization. CUDA reported
a 13.5 MiB initial set-aside and rounded the 48 MiB request to 49.5 MiB. Stage times in ms
use CUDA events summed across layers. Total prefill includes other work.

| Set-aside and policy | Norm + projections | Mix + draft tap | GDN | QSA | MoE | Total |
|---|---:|---:|---:|---:|---:|---:|
| 0 MiB | 98.90 | 34.91 | 146.26 | 75.41 | 102.56 | 470.40 |
| 13.5 MiB, default | 98.90 | 34.88 | 146.42 | 75.39 | 102.60 | 470.62 |
| 49.5 MiB, no hint | 101.43 | 34.61 | 148.68 | 75.50 | 105.67 | 478.27 |
| 49.5 MiB, persist 48 MiB | 92.64 | 43.62 | 158.08 | 76.55 | 107.00 | 490.32 |

The prototype cleared the stream window after each projection pair but reset persistence only
at chunk end. The normalized rows have no further use after the pair. Keeping them at high
priority competes with the next stages. A separate control with the large set-aside took
477.56 ms without a window and 477.77 ms with a normal-priority window.

## Qwen4 GDN projection batches · RTX 4090, 450 W

Development tests with [QKV batching](../precision/qwen4-35b-a3b.md). In
`gdn_chunk_parity_a3b --exclusive-cuda --bench`, the median QKV projection plus scan for
8,191 rows fell from 3.093 to 2.982 ms over ten alternating runs after three warm-ups.
Counting just the projection FLOPs over that interval gives 88.9 → 92.2 TFLOP/s.

In a separate profile including the gate and output projections, the convolution read
277.6 → 34.9 MB from DRAM. Repeated weight reads raised QKV projection reads from 68.7 to
369.5 MB. Across the profiled kernels, reads rose from 805.2 to 842.9 MB and writes fell
from 1,143.1 to 1,086.3 MB. The scratch allocation stayed the same.

With the same Qwen4 DFlash2 placement as above, warm each of seven prompt sizes from 4,096
to 16,384 tokens once. Rotate the baseline and three batch sizes over four matched prompts
per size. Across 28 pairs, batches of 768 won all 28 and raised prefill from 16,790.2 to
16,875.6 tok/s (+0.51%). Batches of 1,024 reached 16,853.5 tok/s. Batches of 512 changed
23 continuations and were slower. Flash-Next retained its full projection.

In a second comparison, run `qwada-bench` with the same placement and seed, two repetitions
per start, alternating off/on/on/off. Follow conv with depths 4,000, 6,144, 8,000, 10,240,
12,000, 13,520 and 16,384. Across the four eligible prompt sizes (8,168–13,777 tokens),
prefill rose from 16,161.7 to 16,239.5 tok/s (+0.48%). All seven sizes together gained
0.31%. Conv decode varied from 470.86 to 471.68 tok/s, 5.859 to 5.845 ms/window and
170.68 to 171.09 passes/s. The option changes prefill only.

## CUTLASS GDN prefill

CMake enables local CUTLASS headers by default (system paths, `CUTLASS_ROOT` environment variable or `third_party/cutlass`).
Set `QWADA_CUTLASS_ROOT` to select a checkout. Missing auto-detected headers or `-DQWADA_CUTLASS=OFF` select cuBLAS.
With [CUTLASS 4.9.0](https://github.com/NVIDIA/cutlass/releases/tag/v4.9.0), for example, run

```sh
cmake -S . -B build -DBUILD_TESTING=ON -DQWADA_CUTLASS_ROOT=/path/to/cutlass
cmake --build build --config Release --target qwada gdn_chunk_parity_a3b gdn_chunk_parity
```

Check [parity](../precision/qwen4-35b-a3b.md) on the target device before using the fused path.
In a development run on an RTX 4090 at 450 W, `gdn_chunk_parity_a3b --exclusive-cuda --bench`
measured 2.907 → 2.617 ms for projection and scan at 8,191 rows, counting 94.5 → 105.0 TFLOP/s
for the projection over that interval. Medians use ten alternating runs after three warm-ups.

Repeating the seven-depth comparison above with fusion off/on/on/off gave 16,164.8 → 16,494.3
tok/s (+2.04%) on eligible prompts and 15,801.6 → 15,978.1 tok/s (+1.12%) across all depths.
Second repetitions alone gained 1.94% at eligible lengths. Conv decode measured 473.16 → 471.85
tok/s, 5.850 → 5.851 ms/window and 170.94 → 170.92 passes/s. All 224 greedy tokens matched
the cuBLAS build across 14 prompts. The kernel compiled for sm_86 and sm_89. Only sm_89 ran.

### Flash-Next · RTX 4090, 450 W

At 8,191 rows, `gdn_chunk_parity --exclusive-cuda --bench` measured 4.566 → 4.063 ms
(94.1 → 105.7 TFLOP/s for projection over the scan interval). See [precision](../precision/qwen38-flash-next.md#optional-cutlass-prefill).
Development runs used a full mirror, RAM n-grams, 7,687 slots before borrowing and frozen placement.
After one warm-up per length, four pairs in ABBA/BAAB order at 8,192, 10,240, 12,288 and 13,520
tokens gave 5,670.9 → 5,691.7 tok/s (+0.37%). Decode measured 65.94 → 65.61 ms/window
(15.17 → 15.24 passes/s). The integrated build matched all 256 greedy tokens.

Separate ABBA traces after warm-up showed zero CPU experts. At 8,192 tokens, 44.36 GB of
expert transfers sustained 25.55 GB/s over the cuBLAS copy interval against a 26.3 GB/s probe.
At 12,288 tokens, fusion cut GDN time from 424 to 399 ms while compute-stream waits for
experts rose from 400 to 421 ms. The transfer and compute intervals overlap.
