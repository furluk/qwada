# Shared expert down projection in decode

[简体中文](../zh/precision/shared-down.md) · [Ada validation](ada.md) · [GPU timelines](../benchmarks/cutlass-traces.md)

The exact multi-column path uses one warp per output row for Q8_0
weights at 512 → 2,048 (Qwen4) and 640 → 2,560 (Flash-Next) with
two to eight tokens. Other shapes, single-token calls, paired
projections and the alternative reduction layout keep their dispatches.

The generic kernel assigns four warps to two rows. Four lanes share a
32-value block, so only 64 of 128 threads have weights at width 512
and 80 at width 640. Each active lane contributes one dot per row and
token. One warp can compute those contributions in two or three steps.
It visits each group of eight blocks in the original warp order.
`__fadd_rn` keeps every scaled integer dot rounded before the addition.
The final XOR sum and FP32 output are unchanged.

## Checks · development A/B, RTX 4090 at 450 W

Run `mmvq_multi_parity --exclusive-cuda --bench`. The test compares two
random matrices at each width with the unchanged paired kernel, individual
single-token calls and a double-precision CPU dot on the decoded blocks.
It repeats a token at both ends of the window and checks output guards.
The eight-token fixture also checks hashes frozen from the generic kernel.

| Model | Max absolute / relative vs GPU | Max absolute / relative vs CPU | Hash |
|---|---:|---:|---|
| Qwen4 | 0 / 0 | 7.034e-06 / 2.930e-03 | `090a63e6000cbaa1` |
| Flash-Next | 0 / 0 | 7.132e-06 / 6.422e-03 | `852daf24def0c393` |

In both sm_89 and sm_86 builds the generic kernel uses 48–64 registers
per thread and 1,536–6,144 bytes of shared memory per block. The new
kernel uses 30–40 registers, no shared memory and no spills. Only sm_89
ran on hardware.

## Projection · development A/B, RTX 4090 at 450 W

CUDA 13.3. From the generic kernel to one warp per row. Each CUDA graph
cycles through 192 distinct matrices, covering 204 or 318.75 MiB.
Discard two warmups and take the median of 12 graph timings per run.
Average the two medians per build in A/B/B/A order. Throughput counts
the packed weight bytes once per call.

| Model | Tokens | µs | GB/s | Time saved |
|---|---:|---:|---:|---:|
| Qwen4 | 2 | 2.482 → 2.250 | 449.0 → 495.1 | 9.3% |
| Qwen4 | 3 | 2.514 → 2.268 | 443.1 → 491.3 | 9.8% |
| Qwen4 | 4 | 2.608 → 2.293 | 427.2 → 485.9 | 12.1% |
| Qwen4 | 5 | 2.747 → 2.385 | 405.6 → 467.0 | 13.2% |
| Qwen4 | 6 | 2.905 → 2.448 | 383.4 → 455.1 | 15.7% |
| Qwen4 | 7 | 3.075 → 2.595 | 362.3 → 429.2 | 15.6% |
| Qwen4 | 8 | 3.289 → 2.797 | 338.7 → 398.3 | 15.0% |
| Flash-Next | 2 | 3.013 → 2.981 | 577.8 → 584.1 | 1.1% |
| Flash-Next | 3 | 3.099 → 3.029 | 561.7 → 574.7 | 2.3% |
| Flash-Next | 4 | 3.445 → 3.095 | 505.3 → 562.5 | 10.2% |
| Flash-Next | 5 | 3.816 → 3.168 | 456.2 → 549.4 | 17.0% |
| Flash-Next | 6 | 4.059 → 3.322 | 428.8 → 523.9 | 18.2% |
| Flash-Next | 7 | 4.287 → 3.588 | 406.1 → 485.2 | 16.3% |
| Flash-Next | 8 | 4.752 → 3.763 | 366.4 → 462.7 | 20.8% |

Nsight Compute uses application range replay with clock and cache
controls disabled. Measure a sweep of 192 matrices after one warmup
sweep. The table reports per-call averages. L2 reads count requested
32-byte sectors. Instruction counts sum all warps in the grid.

| Width | Tokens | DRAM reads (KiB) | DRAM writes (KiB) | L2 reads (KiB) | Warp instructions |
|---:|---:|---:|---:|---:|---:|
| 512 | 2 | 1,089 → 1,088 | 3 → 3 | 1,239 → 1,238 | 482,304 → 282,624 |
| 512 | 4 | 1,088 → 1,089 | 3 → 3 | 1,386 → 1,384 | 641,024 → 411,648 |
| 512 | 8 | 1,089 → 1,088 | 3 → 3 | 1,671 → 1,671 | 1,058,816 → 667,648 |
| 640 | 2 | 1,701 → 1,701 | 3 → 3 | 1,898 → 1,888 | 775,680 → 478,720 |
| 640 | 4 | 1,700 → 1,700 | 3 → 3 | 2,077 → 2,067 | 1,011,200 → 688,640 |
| 640 | 8 | 1,701 → 1,701 | 3 → 3 | 2,437 → 2,428 | 1,658,880 → 1,113,600 |

Warp instructions dropped by 31.9–41.4% and the number of launched
warps halved. The barrier stall metric fell from 22.6–43.2% to zero.
DRAM reads changed by less than 1 KiB per call. The graph overwrites
one output buffer, so DRAM writes here exclude stores retained in cache.

## Engine · development A/B, RTX 4090 at 450 W

Run `qwada-bench` in A/B/B/A order with two repetitions per process
and seed 47. Use the default fixture order without a warmup. Use exclusive
CUDA, RAM n-grams, full pinned expert mirrors, 16 CPU workers, INT8 KV
and a 32,768-token context. Disable adaptive swaps, PCIe balancing
and suffix drafting. Qwen4 keeps 10,240 GPU expert slots and Flash-Next
keeps 7,233. No prompt reused a prefix or read expert blobs from disk.

Medians of four observations per build. The change column uses tokens/s.

| Model and drafter | Fixture | ms/window | Passes/s | Tokens/s | Change |
|---|---|---:|---:|---:|---:|
| Qwen4 DFlash2 | conv | 5.766 → 5.775 | 173.44 → 173.16 | 451.77 → 451.06 | -0.16% |
| Qwen4 DFlash2 | struct | 7.652 → 7.635 | 130.68 → 130.97 | 978.57 → 981.61 | +0.31% |
| Qwen4 DFlash2 | prose | 5.296 → 5.295 | 188.82 → 188.87 | 355.70 → 355.90 | +0.05% |
| Flash-Next MTP | conv | 19.558 → 19.586 | 51.13 → 51.06 | 99.29 → 99.14 | -0.15% |
| Flash-Next MTP | prose | 20.037 → 19.822 | 49.91 → 50.45 | 94.06 → 95.08 | +1.08% |

Prefill control at 16,384 tokens, with throughput based on median prompt time.

| Model and drafter | Prompt ms | Tokens/s |
|---|---:|---:|
| Qwen4 DFlash2 | 941.95 → 942.25 | 17,393.7 → 17,388.2 |
| Flash-Next MTP | 2,140.75 → 2,124.45 | 7,653.4 → 7,712.1 |

The decode ranges overlap for every fixture. The old shared down
projection ran almost entirely alongside routed experts in the
[32K timelines](../benchmarks/cutlass-traces.md). Structured Qwen4
output averaged about 7.8 tokens per verification window, while
Flash-Next averaged about 2.1. The wider windows benefit most in
isolation. The runs do not establish a consistent single-request gain.
Concurrent requests remain untested.

For the greedy check, each model generated 64 tokens for each of 12
prompts with a 49,152-token context limit. All 1,536 tokens matched
the saved baseline. As KV grew, Flash-Next moved from 7,233 to 7,208
and then 7,131 slots in both builds. Qwen4 retained all 10,240 slots.
