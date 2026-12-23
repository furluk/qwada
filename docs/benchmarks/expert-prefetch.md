# Routed expert prefetch during prompt processing

[简体中文](../zh/benchmarks/expert-prefetch.md) · [CUTLASS audit](cutlass-audit.md)

## What to prefetch

The v2 kernels already copy weights into alternating shared memory buffers
with `cp.async`. The extra L2 hints used to cover both ends of each raw unit
and the beginning of the next work item. The only hints retained are for
IQ4_XS gate/up. Each thread requests the header of the next 256-weight
block in its row, two 128-weight chunks ahead. The v2 down products and
IQ3_XXS gate/up issue no explicit L2 hints. The other kernels are unchanged.

## One routed layer · development A/B, RTX 4090 at 450 W

At 2,048 Qwen4 tokens, removing all hints cost 4.9% in the policy sweep.
Short tiles have less computation to hide weight latency. Prefetching
headers alone saved 10.0% in the same sweep and also helped on full tiles.
Six separate changes to load order and thread assignments in combine
and normalization saved at most 0.6% at 32,767 tokens. None are included.

The table compares the previous kernel at `a9624709` with the selected
policy in the timing harness from `prefill_fused_iq_test`. Each row is a
median of 18 CUDA event samples per arm after four warmups, alternating
order. Includes grouping, quantization, gate/up, activation and down with
all experts on the GPU. Excludes combine and host transfers. Useful
TFLOP/s counts `6 × tokens × top_k × embedding × FF` operations per layer.

| Model and gate/up, down | Tokens | µs before → after | Useful TFLOP/s before → after |
|---|---:|---:|---:|
| Qwen4 IQ4_XS, Q4_K | 2,048 | 820.5 → 745.4 | 125.6 → 138.3 |
| Qwen4 IQ4_XS, Q4_K | 8,192 | 2,158.4 → 2,065.4 | 191.0 → 199.6 |
| Qwen4 IQ4_XS, Q4_K | 32,767 | 8,029.0 → 7,687.6 | 205.4 → 214.5 |
| Flash-Next IQ3_XXS, IQ4_NL | 8,192 | 4,762.6 → 4,474.3 | 169.1 → 180.0 |
| Flash-Next IQ3_XXS, Q5_0 | 8,192 | 4,793.3 → 4,498.9 | 168.0 → 179.0 |
| Flash-Next IQ4_XS, Q5_0 | 8,192 | 6,423.8 → 6,292.9 | 125.4 → 128.0 |
| Flash-Next IQ3_XXS, Q5_0 | 32,767 | 15,392.7 → 14,628.4 | 209.3 → 220.2 |

Qwen4 timings come from a repeat after compilation finished. At 16,384
tokens one comparison during compilation took 6.8% longer. All three
repeats saved time (4.1–4.7%). Both arms used v2 only for down on Flash-Next IQ4_XS.

## Engine · development A/B, RTX 4090 at 450 W

Four `qwada-bench` processes per model in A/B/B/A order, two repetitions
each, `conv` with seed 47. Both arms used the tuned configuration with
exclusive CUDA, RAM n-grams, full expert mirrors, INT8 KV, 32,768 context,
16 workers and no prefix reuse, adaptive swaps or PCIe balancing. Qwen4
used DFlash2 and 10,240 GPU slots. Flash-Next used MTP and 7,233 slots.
No request read expert blobs from disk.

Prefill tokens/s are derived from median engine prompt time, first across
all four samples per arm, then just the two second repetitions. The first
prompt size in each process includes setup on its first repetition.

| Model | Tokens | All, before → after | Repeated, before → after |
|---|---:|---:|---:|
| Qwen4 | 2,560 | 11,035 → 11,070 | 14,811 → 15,041 |
| Qwen4 | 4,096 | 16,085 → 16,254 | 16,041 → 16,219 |
| Qwen4 | 8,250 | 16,363 → 16,493 | 16,359 → 16,493 |
| Qwen4 | 16,384 | 16,493 → 16,611 | 16,486 → 16,627 |
| Qwen4 | 24,576 | 16,345 → 16,445 | 16,332 → 16,441 |
| Flash-Next | 8,250 | 4,480 → 4,495 | 4,688 → 4,684 |
| Flash-Next | 16,384 | 7,787 → 7,811 | 7,838 → 7,860 |
| Flash-Next | 24,576 | 8,196 → 8,237 | 8,114 → 8,234 |

Qwen4 gains are consistent above 4K. Its first 2,560-token run averaged
8,769 → 8,550 tokens/s including setup. Flash-Next gains are small relative
to the spread. At 16,384 tokens the median time improved by 0.3% while
the mean time rose by 0.4%. At 24,576 tokens all four new times beat
all four baseline times.

Median decode measurements on the same workload are controls. The patch
only runs during prefill.

| Model | ms/window | passes/s | tokens/s | Output tokens |
|---|---:|---:|---:|---:|
| Qwen4 | 5.773 → 5.776 | 173.21 → 173.12 | 450.64 → 450.96 | 969 |
| Flash-Next | 19.795 → 19.598 | 50.52 → 51.03 | 98.10 → 99.08 | 868 |

## Checks

All four format pairs matched the original output hashes in pick order
at 2,048, 4,096, 8,192, 16,384 and 32,767 tokens. The CPU reference and
MMQ checks passed with `prefill_fused_iq_test --exclusive-cuda --no-timing`.
With a 49,152-token context limit, 12 greedy prompts per model from
4,095 to 32,767 tokens matched the previous build for all 64 generated
tokens each (1,536 total). Flash-Next dropped from 7,233 to 7,131 GPU
expert slots as KV grew in both builds.

The change preserves arithmetic, reduction order and scratch sizes.
Standalone `nvcc --time` for `moe_fused_iq.cu` took 19.5 s for sm_89 and
22.5 s for sm_86. Only sm_89 was tested on hardware.

## Flash-Next IQ4_XS gate/up

### Routed layer · development A/B, RTX 4090 at 450 W

The Flash-Next UD-IQ4_XS pack has 17 IQ4_XS gate/up layers, 13 with
Q5_0 down and four with IQ4_NL down. With either down format, a batch
whose gate and up rows share a stride and are all 16-byte aligned uses
v2 for gate/up. It decodes weights directly into MMA fragments for up
to 128 routed rows. Other layouts keep the native gate/up kernel.

The same isolated layer method compares `1eea5b43` with aligned v2
gate/up. Both arms use v2 down. The scale product rounds before the
integer dot is applied. Applying the weight scale to the dot first
reduced Q5_0 layer time further from 15.58 to 14.46 ms at 32,767
tokens, but changed every tested output hash. That variant is excluded.

| Down | Tokens | µs before → after | Useful TFLOP/s before → after |
|---|---:|---:|---:|
| Q5_0 | 6,144 | 5,036.4 → 3,635.2 | 119.9 → 166.1 |
| Q5_0 | 8,192 | 6,348.7 → 4,714.0 | 126.8 → 170.8 |
| Q5_0 | 16,384 | 11,820.4 → 8,174.1 | 136.3 → 197.0 |
| Q5_0 | 32,767 | 22,700.4 → 15,581.2 | 141.9 → 206.7 |
| IQ4_NL | 6,144 | 4,989.9 → 3,567.5 | 121.0 → 169.3 |
| IQ4_NL | 8,192 | 6,302.7 → 4,660.7 | 127.8 → 172.8 |
| IQ4_NL | 16,384 | 11,637.8 → 8,031.2 | 138.4 → 200.5 |
| IQ4_NL | 32,767 | 22,319.5 → 15,108.6 | 144.3 → 213.2 |

### Parity

All output hashes matched at the four sizes above and at 1,024 and
3,072 tokens. `prefill_fused_iq_test` compares the same random weights
at aligned and two-byte-offset addresses with v2 down fixed. It checks
every output bit, then drops the first token to change batch width and
position. Maximum absolute and relative differences were zero.

| Down | CPU reference max absolute error | Worst row relative error | Relative RMS |
|---|---:|---:|---:|
| Q5_0 | 32.87 | 2.645% | 1.455% |
| IQ4_NL | 37.88 | 2.556% | 1.474% |

These are errors on synthetic quantized inputs against CPU accumulation
in double precision. The standalone CUDA compile took 23.9 s for sm_89
and 20.0 s for sm_86. Only sm_89 ran on hardware.

### Flash-Next MTP · development A/B, RTX 4090 at 450 W

Using the engine method above with 7,233 GPU slots, the four 24,576-token
prompts took 2,957–2,988 ms before and 2,886–2,892 ms after. The smaller
prompts gained little. All runs showed zero expert blob reads from disk.

| Tokens | Median prompt ms | Tokens/s | Change |
|---:|---:|---:|---:|
| 8,250 | 1,834.40 → 1,835.00 | 4,497 → 4,496 | −0.03% |
| 16,384 | 2,095.60 → 2,090.10 | 7,818 → 7,839 | +0.26% |
| 24,576 | 2,981.65 → 2,890.65 | 8,242 → 8,502 | +3.15% |

Median decode was 19.547 → 19.611 ms/window, 51.16 → 50.99 passes/s
and 99.35 → 99.02 tokens/s for 868 output tokens. Mean window time
moved the other way (19.651 → 19.610 ms). The kernel runs only in prefill.

Repeating the 12 greedy prompts per model against `1eea5b43` matched
all 1,536 generated tokens. The 32,767-token Flash-Next prompt displaced
102 GPU experts as KV grew. This single prompt took 3,996 → 3,883 ms.
