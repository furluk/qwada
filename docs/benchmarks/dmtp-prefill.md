# Qwen4 DMTP prefill

[简体中文](../zh/benchmarks/dmtp-prefill.md)

DMTP uses the target's planned chunks. Above 2,048 rows the prefill loan includes
five BF16 feature vectors per token, collected across the layers and consumed in
order after the final mix. This costs 20 KiB per row, or 640 MiB at 32,768 rows.
Short chunks use the drafter's existing scratch. The attention windows, KV formats
and context limits stay the same. Use `--exp dmtp_prefill=0` to cap chunks at
2,048 rows and omit the extra scratch.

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
