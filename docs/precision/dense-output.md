# Qwen4 output projection in verification

[简体中文](../zh/precision/dense-output.md) · [Ada validation](ada.md)

The Q8_0 projection from 4,096 to 2,048 channels uses a fixed tile in
`dense_tc` when the weights are aligned to 16 bytes and all 128 blocks
fit in one wave. Each block stages 16 rows. Its 24 warps store pairs of
FP32 partial sums in a separate part of shared memory, so they can start
writing while other warps still read the weights. This removes two block
barriers, including one for a codebook that Q8_0 does not use.

The integer dot products, scale application and FP32 reduction order are
unchanged for all window widths from one to eight. The fallback for fewer
SMs, the Flash-Next projection (6,144 → 2,560) and bulk prefill keep
their original dispatch.

## Kernel checks · development A/B, RTX 4090 at 450 W

Run `dense_tc_parity --exclusive-cuda --qwen4-out --bench` for this shape
or `dense_tc_parity --exclusive-cuda` for the full suite. The full run passed 34 single
shapes and 15 pairs. Two standalone IQ3_S shapes exceeded the one-wave
limit and were skipped. Random inputs
matched the eight-column result bit for bit at every width and with the
columns reversed. Two overlapping 2,047-row views exercise the generic
kernel on the same weights. Maximum absolute and relative differences
were both zero. The eight-column FNV-1a hash matched `8c4a8af8`
(`451c8546d17c855a`). Against a scalar CPU dot product accumulated in
double, maximum absolute error was 3.729756e−5 and maximum per-element
relative error was 6.395771e−4 (denominator floor 1e−30).
Compute Sanitizer memcheck and synccheck passed on the focused case.

Each CUDA graph visits 47 distinct weight copies. Times are medians of
seven replays per process, then medians across two A/B/B/A rounds.
Effective bandwidth counts only the 8,912,896 weight bytes per call.

| Tokens | Generic µs | Fixed tile µs | Time change | Fixed tile GB/s |
|---:|---:|---:|---:|---:|
| 1 | 10.910 | 10.820 | −0.82% | 823.7 |
| 2 | 10.960 | 10.925 | −0.32% | 815.8 |
| 3 | 11.045 | 10.955 | −0.81% | 813.6 |
| 4 | 11.370 | 11.210 | −1.41% | 795.1 |
| 5 | 11.720 | 11.565 | −1.32% | 770.7 |
| 6 | 12.000 | 11.795 | −1.71% | 755.7 |
| 7 | 12.130 | 11.945 | −1.53% | 746.2 |
| 8 | 12.415 | 12.310 | −0.85% | 724.0 |

Dynamic shared memory per block rises from 70,016 to 82,304 bytes, with
no extra persistent VRAM. Registers per thread drop from 68 to 65 without
spills. Both sm_89 and sm_86 compiled. Only sm_89 ran on hardware.

Nsight Compute with cold caches recorded 1,950,208 → 1,568,256 warp
instructions at both widths. At two tokens, DRAM reads were
8,935,296 → 8,933,504 bytes and L2 read sectors 459,371 → 458,754.
At eight tokens, the counts were 8,962,944 → 8,961,152 bytes and
570,583 → 573,261 sectors. Shared store bank conflicts rose from zero
to 227 and 467 respectively. Weight traffic still dominates.

## Qwen4 engine · development A/B, RTX 4090 at 450 W

Compare `8c4a8af8` with the fixed tile. Use RAM n-grams, exclusive CUDA,
INT8 KV, 16 workers, the full pinned mirror, 10,240 resident experts
and a context limit of 32,768. Disable adaptive swaps, PCIe balancing,
suffix drafting and prompt reuse. Run `qwada-bench` with seed 47 twice
per process in A/B/B/A order. Medians include both repetitions.

| Drafting | Fixture | Verification ms/window | Passes/s | Tokens/s | Throughput change |
|---|---|---:|---:|---:|---:|
| Off | conv | 3.867 → 3.864 | 255.92 → 256.28 | 255.92 → 256.28 | +0.140% |
| DFlash2 | conv | 4.993 → 4.986 | 175.68 → 175.79 | 457.41 → 457.92 | +0.111% |
| DFlash2 | struct | 6.835 → 6.839 | 132.14 → 132.07 | 991.57 → 991.02 | −0.056% |
| DFlash2 | prose | 4.541 → 4.545 | 191.53 → 191.17 | 360.81 → 360.13 | −0.187% |

Prefill with DFlash2 on 16,384 fresh tokens took 948.15 → 949.50 ms
(17,280.0 → 17,255.4 tokens/s). Changes in whole-request rates are
within 0.2%. These runs do not establish a throughput gain.

With a 49,152-token limit, 12 prompts from 14,337 to 32,767 tokens
gave identical greedy outputs at 64 generated tokens per prompt for
both DFlash2 and DMTP (1,536 tokens total).

### In-engine traces · RTX 4090 at 450 W

Nsight Systems captured ten short greedy requests and six seeded sampling
requests using DFlash2. All 368 token IDs matched. The window mix varied
between runs, so compare medians at the same width. Each window runs
40 output projections. The traces contain 11,040 generic and 11,080
fixed-tile launches.

| Tokens | Generic µs | Fixed tile µs | Generic calls | Fixed tile calls |
|---:|---:|---:|---:|---:|
| 1 | 11.616 | 11.488 | 1,240 | 1,480 |
| 2 | 11.168 | 11.104 | 3,160 | 3,480 |
| 3 | 11.392 | 11.232 | 2,520 | 2,680 |
| 4 | 11.648 | 11.552 | 1,720 | 1,280 |
| 5 | 11.776 | 11.552 | 400 | 360 |
| 6 | 12.000 | 11.936 | 200 | 80 |
| 7 | 12.192 | 12.144 | 80 | 40 |
| 8 | 12.479 | 12.511 | 1,720 | 1,680 |

At three tokens this saves about 6.4 µs per window across the 40 layers.
At eight tokens the median rose by 32 ns per call.

## Alternative reduction · development A/B, RTX 4090 at 450 W

Using `native_mmvq` for the same projection changes the FP32 sum order.
It lowered median conversation verification time at two tokens from
4.268 to 4.216 ms, but raised eight-token verification time on structured
text from 6.941 to 7.076 ms. Those wide windows account for 88% of that
workload. Conversation throughput rose from 456.54 to 485.81 tokens/s
as tokens per window changed from 2.610 to 2.787. Structured throughput
fell from 989.93 to 978.97 tokens/s. Mixing reductions by width would
make the result of a column depend on the rest of the window.

A separate trace of the same 16 requests captured 11,520 alternative
launches. At three and eight tokens the alternative took 9.984 and
15.136 µs per call in the engine, versus 9.735 and 10.205 µs in the
isolated graph. At eight tokens the extra time over the generic kernel
amounts to about 106 µs across 40 layers. The trace locates the slowdown
in the projection itself. Its hardware cause remains open.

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
