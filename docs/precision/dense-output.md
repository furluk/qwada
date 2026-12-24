# Qwen4 output projection in verification

[简体中文](../zh/precision/dense-output.md) · [Ada validation](ada.md)

The Q8_0 projection from 4,096 to 2,048 channels uses a fixed tile in
`dense_tc` when the weights are aligned to 16 bytes and all 128 blocks
fit in one wave. Each block handles 16 rows. Six groups of four warps
each copy the weight chunks they consume. A named barrier lets each
group start computing as soon as its own copies finish. A separate
shared array holds FP32 partial sums until the whole block meets for
the final reduction.

Each warp reads 32 activation scales, one per lane. Shuffles distribute
the scales to the lanes accumulating each column. All groups have a
first chunk. The two groups with a second chunk fetch both sets of
activations before waiting for their weights.

Integer dot products, scale application and FP32 reduction order are
unchanged for windows of one to eight tokens. Devices with fewer SMs
and bulk prefill keep their original dispatch. The
[Flash-Next projection](flash-output.md) uses a separate streaming tile.

## Kernel checks · development A/B, RTX 4090 at 450 W

Run `dense_tc_parity --exclusive-cuda --qwen4-out --bench` for this shape
or `dense_tc_parity --exclusive-cuda` for the full suite. The full run
passed 34 single shapes and 15 pairs. Two standalone IQ3_S shapes
exceeded the one-wave limit and were skipped.

The random inputs matched the eight-column result bit for bit at
every width and with reversed columns. Two overlapping 2,047-row views
exercise the generic kernel on the same weights. Maximum absolute and
relative differences were zero. The eight-column FNV-1a hash matched
`e5a64e82` (`451c8546d17c855a`). Against the scalar CPU reference with
double accumulation, maximum absolute error was 3.729756e−5 and maximum
per-element relative error was 6.395771e−4 (denominator floor 1e−30).
Compute Sanitizer memcheck, synccheck and racecheck passed on this shape.

Both builds use the verification graph's maximum shared-memory preference.
Each graph visits 47 distinct weight copies. Times are medians of seven
replays per process after one warmup, then medians across two A/B/B/A
rounds. Effective bandwidth counts the 8,912,896 weight bytes per call.

| Tokens | Block barrier µs | Group barriers µs | Time change | Group barriers GB/s |
|---:|---:|---:|---:|---:|
| 1 | 10.880 | 10.470 | −3.77% | 851.3 |
| 2 | 10.980 | 10.470 | −4.64% | 851.3 |
| 3 | 11.010 | 10.545 | −4.22% | 845.2 |
| 4 | 11.280 | 10.545 | −6.52% | 845.2 |
| 5 | 11.660 | 10.590 | −9.18% | 841.6 |
| 6 | 11.950 | 10.645 | −10.92% | 837.3 |
| 7 | 12.035 | 10.695 | −11.13% | 833.4 |
| 8 | 12.350 | 10.715 | −13.24% | 831.8 |

Dynamic shared memory stays at 82,304 bytes per block. Persistent VRAM
is unchanged. Registers per thread fall from 65 to 50 without spills.
The separate generic IQ4_XS one-tile instantiation compiled with 72
registers per thread, up from 71. Both sm_89 and sm_86 compiled.
Only sm_89 ran on hardware.

Nsight Compute, one cold-cache launch per entry, with clocks unlocked.

| Tokens | Warp instructions | DRAM bytes read | L2 read sectors | Barrier stalls | Shared store bank conflicts |
|---:|---:|---:|---:|---:|---:|
| 2 | 1,568,256 → 1,404,416 | 8,933,504 → 8,935,808 | 458,883 → 459,608 | 9.13% → 17.10% | 237 → 395 |
| 8 | 1,568,256 → 1,401,344 | 8,961,152 → 8,963,456 | 574,414 → 571,381 | 7.39% → 14.76% | 366 → 1,420 |

The kernel issues fewer instructions. Individual warps spend a larger
fraction of active cycles waiting at barriers. Groups with one chunk can
reach the final reduction while other groups still have work to do.

## Qwen4 engine · development A/B, RTX 4090 at 450 W

Compare `e5a64e82` with the group barriers. Use RAM n-grams, exclusive
CUDA, INT8 KV, 16 workers, the full pinned mirror, 10,240 resident
experts and a context limit of 32,768. Disable adaptive swaps, PCIe
balancing, suffix drafting and prompt reuse. Run `qwada-bench` with
seed 47 twice per process in A/B/B/A order with no additional warmup.
Medians include both repetitions.

| Drafting | Fixture | Verification ms | Window ms | Tokens/window | Passes/s | Tokens/s | Throughput change |
|---|---|---:|---:|---:|---:|---:|---:|
| Off | conv | 3.8645 → 3.8600 | 3.902 → 3.897 | 1 → 1 | 256.25 → 256.60 | 256.25 → 256.60 | +0.138% |
| DFlash2 | conv | 4.988 → 4.955 | 5.682 → 5.652 | 2.610 → 2.610 | 175.99 → 176.94 | 457.81 → 460.90 | +0.675% |
| DFlash2 | struct | 6.827 → 6.760 | 7.562 → 7.493 | 7.494 → 7.498 | 132.24 → 133.45 | 990.94 → 1,000.26 | +0.941% |
| DFlash2 | prose | 4.546 → 4.528 | 5.232 → 5.215 | 1.896 → 1.898 | 191.15 → 191.77 | 360.38 → 362.11 | +0.481% |

On structured text, 88% of windows contained eight tokens. Median
verification time at that width fell from 6.9285 to 6.8565 ms.
Both pairs improved passes/s on each DFlash2 fixture. Prefill with
DFlash2 on 16,384 fresh tokens took 947.45 → 947.15 ms
(17,292.7 → 17,298.2 tokens/s).

With a 49,152-token limit, 12 prompts from 14,337 to 32,767 tokens
gave identical greedy outputs at 64 generated tokens per prompt for
both DFlash2 and DMTP (1,536 tokens total).

### In-engine traces · RTX 4090 at 450 W

Nsight Systems captured ten short greedy requests and six seeded sampling
requests using DFlash2. All 368 token IDs matched. The window mix varied,
so each row compares median projection times at the same width.

| Tokens | Block barrier µs | Group barriers µs | Calls before | Calls after |
|---:|---:|---:|---:|---:|
| 1 | 11.503 | 11.168 | 1,240 | 1,320 |
| 2 | 11.104 | 10.688 | 3,200 | 3,280 |
| 3 | 11.232 | 10.752 | 2,640 | 2,600 |
| 4 | 11.552 | 10.784 | 1,520 | 1,440 |
| 5 | 11.552 | 10.752 | 440 | 400 |
| 6 | 11.968 | 10.784 | 200 | 240 |
| 7 | 12.128 | 10.848 | 80 | 80 |
| 8 | 12.512 | 10.880 | 1,720 | 1,720 |

The difference in medians across 40 layers corresponds to about
19 µs per three-token window and 65 µs per eight-token window.

## Alternative reduction · development A/B, RTX 4090 at 450 W

In a separate comparison against `8c4a8af8`, using `native_mmvq` for the same projection changes the FP32 sum order.
It lowered median conversation verification time at two tokens from
4.268 to 4.216 ms, but raised eight-token verification time on structured
text from 6.941 to 7.076 ms. Those wide windows account for 88% of that
workload. Conversation throughput rose from 456.54 to 485.81 tokens/s
as tokens per window changed from 2.610 to 2.787. Structured throughput
fell from 989.93 to 978.97 tokens/s. Mixing reductions by width would
make the result of a column depend on the rest of the window.

The earlier standalone graph omitted the engine’s preference for maximum
shared memory. A controlled A/B/B/A test changed only this graph setting.
At three tokens, the alternative took 9.75 → 9.79 µs. At eight, it took
10.195 → 15.695 µs, consistent with the engine trace (15.136 µs).
The grouped kernel at eight tokens took 10.575 → 10.630 µs.

Nsight Compute kernel replay ignored the graph attribute, so the counter
test set the preference on the alternative kernel itself and verified
the actual carveout. At eight tokens, increasing shared memory from 64
to 100 KiB shrank the space available to L1. Global load sectors missing
L1 rose from 544,879 to 1,376,243. L2 read sectors rose from 547,952 to
1,379,330 while DRAM reads stayed at 8,958,080 bytes. The additional
traffic was served by L2. The engine's memory preference is unchanged.

The [BF16 reference](quality.md#the-bf16-reference) comparison used
`qwada-bench --quality 100 --quality-t 3 --kld-base models/qwen4-bf16/a3b-bf16-wiki100.kld`.
The two reductions chose different top tokens on 1,272 of 25,500
positions. Paired 95% Student intervals use 100 chunk means and the log
ratio for perplexity.

| Metric | Generic | Alternative | Change (95% interval) |
|---|---:|---:|---:|
| Perplexity | 7.58466 | 7.59101 | +0.084% (−0.207%, +0.375%) |
| Mean KLD | 0.0636573 | 0.0631473 | −0.000510 (−0.001349, +0.000329) |
| Top-1 agreement with BF16 | 89.9961% | 90.0471% | +0.051 pp (−0.197, +0.299) |

All three intervals include zero. The fixed tile keeps the generic
reduction and avoids the wide-window slowdown of the alternative.
