# Qwen4 DMTP prefill

[简体中文](../zh/benchmarks/dmtp-prefill.md)

DMTP uses the target's planned chunks. Above 2,048 rows the prefill loan includes
five BF16 feature vectors per token, collected across the layers and consumed in
order after the final mix. This costs 20 KiB per row, or 640 MiB at 32,768 rows.
Short chunks use the drafter's existing scratch. The attention windows, KV formats
and context limits stay the same. Use `--exp dmtp_prefill=0` to cap chunks at
2,048 rows and omit the extra scratch.

## Batched draft projections · RTX 4090 at 450 W

Within one append, the first four layers skip groups of eight that will be overwritten
in their 2,048-row rings. The final layer still projects every row. In exact mode,
the feature and KV projections process up to 256 rows together. Q8_1 blocks fit in
the unused tail of the KV staging buffer. Short tails use the decode kernels.

Development ABBA against the eight-row implementation in `74c196bd`, with planned
chunks on both sides. Use the setup below with `--max-context 98304 --expert-cache 10240`,
no prompt reuse, `--seed 47 -r 1`, and one fresh engine per run. Rates use total
tokens divided by total engine time. The 8,364-token control varied from 651 to 766 ms.

| Prompt tokens | Eight rows, tok/s | Batched, tok/s | Change |
|---:|---:|---:|---:|
| 8,364 | 11,807 | 14,975 | +26.8% |
| 33,334 | 11,856 | 15,421 | +30.1% |
| 66,628 | 12,132 | 15,289 | +26.0% |

All four structured runs passed the 7,230-token checksum. Decode averaged 8.027 → 8.002 ms/window,
124.58 → 124.96 passes/s and 951.6 → 954.6 tok/s.

A separate greedy pair used 8,960 fixed expert slots, a 262,144-token limit and the
WikiText fixture below. Run 8,192, 2,049, 2,050, 2,057, 2,176, 4,096, 32,768, 66,628,
131,072 and 253,952 tokens in order, with 64 outputs each. All 640 token IDs and the
accepted counts matched. Adaptive proposal counts varied. At the longest prompt
prefill took 20.07 → 16.91 seconds with zero expert file reads.

With a 4,096 MiB RAM conversation cache, Nsight Systems recorded 57,344 → 846 launches
for the main draft append of a 32,768-token prompt. Summed GPU time fell from 265.5
to 82.3 ms. After an intervening conversation, both builds restored 32,799 tokens,
read 2,372 more and returned identical 64-token continuations.

`dflash2_parity --exclusive-cuda` times 256 rows including input quantization.
Effective bandwidth counts the weights once plus BF16 input and output. Both
projections matched the eight-row GPU reference bitwise. CPU errors compare sampled
outputs with dequantized weights and double accumulation (relative floor 1e-4).

| Projection | µs | Effective GB/s | CPU max abs / rel | Normalized RMS |
|---|---:|---:|---:|---:|
| Feature | 1,088.28 → 547.40 | 16.62 → 33.04 | 0.36958 / 6.3164 | 0.00377 |
| KV | 560.54 → 58.37 | 4.91 → 47.16 | 0.17550 / 17.5787 | 0.00410 |

## Feature projection loop · RTX 4090 at 450 W

Keep the five feature tiles in a loop and allow more registers per thread.
The one- and two-tile projections remain unrolled. The native four-byte dot
product and the CUTLASS integer operator gave similar times with the same
arithmetic. A wider integer dot would combine separately scaled partial sums.

In the same 256-row test, feature time fell from 547.40 to 414.28 µs
(33.04 → 43.66 GB/s). KV took 58.37 → 57.96 µs. Both frozen GPU hashes
and CPU errors were unchanged.

Development ABBA against the fully unrolled batched projection above, same
settings except `-r 2`. Both repetitions count. All eight structured checksums
passed. Decode averaged 8.006 → 8.002 ms/window, 124.91 → 124.98 passes/s
and 957.0 → 954.4 tok/s. The decode timings overlap.

| Prompt tokens | Unrolled, tok/s | Loop, tok/s | Mean time saved |
|---:|---:|---:|---:|
| 8,364 | 14,995 | 15,070 | 2.8 ms |
| 33,334 | 15,408 | 15,530 | 17.0 ms |
| 66,628 | 15,309 | 15,414 | 29.6 ms |

The same ten greedy prompts matched all 640 output IDs from the unrolled
build. With CUDA 13.3 and sm_89 the feature kernel used 151 registers per
thread, up from 128, with zero spills. Isolated `nvcc --time` for
`native_mmvq.cu` totaled 43.23 s.

## Development comparison · RTX 4090 at 450 W

Windows, Ryzen 9 3950X, Qwen4-35B-A3B UD-IQ4_XS, INT8 KV, RAM n-grams, full pinned
mirror, exclusive CUDA, −550 MiB reserve, CUTLASS 4.9.0 and automatic prefill.
16 workers, 45% CPU share, initial placement from the profile, adaptive swaps,
PCIe balancing and suffix drafting off. DMTP width 8, probability threshold 0.99.
Compare the 2,048-row build and the planned-chunk build in ABBA order, one fresh
engine per run. Run `qwada-bench -t struct -p 8192,32768,65536` once per engine
with no extra warm-up. All 10,240 slots fit before prefill. The maximum loan
grew from 3,160 to 3,554 slots. Rates divide tokens by summed engine time.

| Actual prompt tokens | Control tok/s | Planned tok/s | Change |
|---:|---:|---:|---:|
| 8,364 | 10,984 | 10,884 | −0.91% |
| 33,334 | 11,066 | 11,183 | +1.06% |
| 66,628 | 11,040 | 12,672 | +14.78% |

At 66,628 tokens, mean RAM expert accesses fell from 49,387 to 6,644. All four
structured outputs passed the checksum. Decode measured 950.8 → 949.9 tok/s,
7.987 → 8.012 ms/window and 125.20 → 124.81 passes/s.

## Long prompt check · RTX 4090 at 450 W

A separate single pair used the [WikiText prefix and conversation fixture](context-residency.md)
with 128 greedy tokens and no prompt reuse. Run planned chunks first, then the control in a
fresh process. Warm each with 8,192 tokens, then test 2,049, 2,050, 3,841, 8,192, 32,768,
131,072 and 253,952 tokens in order. Both used the same executable with the runtime switch.

| Prompt | Control tok/s | Planned tok/s | Change | RAM expert accesses |
|---:|---:|---:|---:|---:|
| 32,768 | 10,791 | 12,623 | +16.98% | 31,316 → 4,008 |
| 131,072 | 10,742 | 12,827 | +19.41% | 134,315 → 14,574 |
| 253,952 | 7,802 | 12,194 | +56.30% | 420,342 → 36,430 |

At the longest prompt the control held 9,159 slots and the planned run 9,158.
Prefill took 32.55 → 20.83 seconds. Both accepted multiple proposals in a window
and logged zero expert file reads. All 128 generated tokens matched at 2,049 input
tokens, where the last token enters decode. Longer inputs changed the greedy
continuations. Draft acceptance varied, so the comparison concerns prefill only.

## Quality · RTX 4090 at 450 W

Changing prefill chunk boundaries can affect rounding. With `qwada-bench --quality 20 --quality-t 3` against the
[BF16 reference](../precision/quality.md), all 5,100 scored rows matched byte for
byte. Both runs gave PPL 7.43208, mean KL 0.06238 and 90.41% top-1 agreement.
This gate prefills only 256 tokens.

For a longer prefix, a validation build started scoring at position 3,840 on
20 WikiText-2 test passages of 4,096 tokens. It checked each prompt ID against
the BF16 base and retained its original row offsets. The reference used llama.cpp
`0a06981`, BF16 GGUF, `-c 4096 -b 4096 -ub 4096 --chunks 20 -ngl 0`.
With all experts resident, compare the two `dmtp_prefill` settings on the same
5,100 positions (3,840–4,094 per passage) in three-token decode windows.
Teacher forcing bypasses proposal selection.

| Setting | PPL | Mean KL | BF16 top-1 agreement |
|---|---:|---:|---:|
| 2,048-row cap | 5.68951 | 0.03498 | 92.31% |
| Planned chunks | 5.69058 | 0.03417 | 92.51% |

The top choice changed at 219 positions. The paired mean change in negative log
likelihood was +0.00019 with a standard error of 0.00225 across the 20 passages.
