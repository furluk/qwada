# Long prompts and expert residency

[简体中文](../zh/benchmarks/context-residency.md)

## Development sweep · RTX 4090 at 450 W

Windows, Ryzen 9 3950X, IQ4_XS packs, INT8 KV, exclusive CUDA, RAM n-grams, full pinned
expert mirror, −550 MiB reserve, automatic prefill, 16 workers, 45% CPU share and adaptive
placement (160 swaps per round, decay 0.85). No prompt or conversation cache, suffix drafting
or peer GPU. All runs used cuBLAS and read zero expert blobs from disk during inference.

Start a fresh engine per mode, warm up at 8,192 tokens, then increase prompt length without
reusing prefixes. Insert a WikiText-2 training prefix before the user text of the `conv` fixture
and generate 256 greedy tokens. Use width 8 for drafting and a 0.99 DMTP probability threshold.
The configured modes (Qwen4 DFlash2 and Flash-Next MTP) also ran four short prompt pairs
before the sweep. A single observation per cell includes the effects of routing, previous swaps
and draft acceptance. A policy change needs repeated tests across workloads.

Slots count the GPU capacity left after KV growth. Hit rate divides GPU hits by reported lookups
**plus** offloaded entries. The fully resident path bypasses counting. Window and CPU times
are milliseconds per verification window, including multiple generated tokens when accepted.
CPU expert work overlaps GPU work.

### Qwen4 · RTX 4090 at 450 W

| Mode | Input | Slots | Hit rate | Prefill tok/s | Decode tok/s | Window ms | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| DFlash2 | 8,192 | 10,240 | 100% | 16,644 | 434.0 | 5.96 | 0.00 |
| DFlash2 | 253,952 | 10,160 | >99.99% | 15,571 | 353.8 | 7.31 | 0.00 |
| DFlash2 | 524,288 | 8,193 | 98.59% | 14,675 | 292.5 | 7.23 | 0.48 |
| DFlash2 | 1,040,384 | 4,609 | 91.93% | 13,184 | 216.9 | 9.67 | 2.67 |
| MTP | 8,192 | 10,240 | 100% | 17,441 | 432.4 | 5.58 | 0.00 |
| MTP | 253,952 | 10,075 | >99.99% | 15,550 | 344.9 | 7.07 | 0.00 |
| MTP | 524,288 | 7,922 | 98.49% | 14,660 | 298.2 | 6.92 | 0.48 |
| MTP | 1,040,384 | 3,987 | 88.00% | 13,135 | 195.2 | 10.93 | 4.01 |
| Plain | 8,192 | 10,240 | 100% | 17,621 | 249.9 | 4.00 | 0.00 |
| Plain | 253,952 | 10,240 | 100% | 15,592 | 222.4 | 4.50 | 0.00 |
| Plain | 524,288 | 8,633 | 99.00% | 14,682 | 185.8 | 5.38 | 0.12 |
| Plain | 1,040,384 | 5,044 | 93.58% | 13,197 | 151.6 | 6.60 | 0.83 |
| DMTP | 8,192 | 10,240 | 100% | 11,079 | 423.6 | 5.45 | 0.00 |
| DMTP | 131,072 | 10,240 | 100% | 10,990 | 329.1 | 5.68 | 0.00 |
| DMTP | 253,952 | 9,159 | 99.54% | 7,744 | 267.7 | 6.93 | 0.12 |

At 1,040,384 tokens, DFlash2 kept 622 more slots than native MTP. Their elastic KV
allocations beyond the initial 32,768 cells were 11.41 and 12.53 GiB respectively.
The DFlash2 run retained 45% of all 10,240 slots and served 92% of routed entries from VRAM.
Plain decode kept the most slots. Slot count alone is a poor guide to decode speed.

This sweep used the 2,048-row DMTP control even when the planner reserved 32,768 rows.
At 253,952 tokens it logged 420,762 RAM expert accesses against 26,633 for DFlash2.
The [larger DMTP chunks](dmtp-prefill.md) can also use fused GDN.
Only native-range DMTP contexts were tested.

### Flash-Next · RTX 4090 at 450 W

| Mode | Input | Slots | Hit rate | Prefill tok/s | Decode tok/s | Window ms | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| MTP | 8,192 | 7,587 | 86.32% | 4,739 | 134.9 | 14.37 | 6.76 |
| MTP | 131,072 | 6,852 | 86.45% | 8,253 | 125.8 | 13.66 | 5.93 |
| MTP | 253,952 | 6,139 | 81.46% | 8,128 | 107.9 | 18.97 | 10.62 |
| Plain | 8,192 | 7,962 | 85.13% | 4,825 | 94.8 | 10.55 | 3.96 |
| Plain | 131,072 | 7,287 | 86.94% | 8,306 | 94.6 | 10.57 | 3.56 |
| Plain | 253,952 | 6,625 | 84.40% | 8,174 | 88.7 | 11.28 | 4.09 |
| DFlash2 | 8,192 | 7,589 | 85.40% | 4,667 | 131.3 | 17.57 | 9.23 |
| DFlash2 | 131,072 | 6,910 | 85.69% | 8,265 | 116.6 | 16.02 | 7.52 |
| DFlash2 | 253,952 | 6,249 | 81.39% | 8,153 | 115.7 | 20.49 | 11.39 |

DFlash2 and native MTP traded places across inputs. At 253,952 tokens their hit rates
were within 0.1 percentage point. DFlash2 produced more tokens per verification window
despite taking longer per window. The configured MTP mode measured 115.2 tok/s on a
second run with short-chunk fusion enabled, close to the DFlash2 result. Avoid switching
on the basis of this single comparison.

### Host and link usage · RTX 4090 at 450 W

Longest input per mode, in the same runs. CPU use is process time divided by elapsed
time across 32 logical processors. Wait is host time to reach the GPU work in ms/window.
PCIe counts expert groups per layer-window in the host counters. The device planner can
bypass those counts. RAM counts pinned expert blob accesses across prefill and decode,
including CPU reads. NVML samples exceeded the link capacity and are excluded.

| Model | Mode | CPU prefill | CPU decode | Wait ms | PCIe | RAM |
|---|---|---:|---:|---:|---:|---:|
| Qwen4 | DFlash2 | 2.7% | 52.8% | 5.39 | 0.26 | 290,307 |
| Qwen4 | MTP | 2.6% | 52.9% | 5.32 | 0.32 | 314,634 |
| Qwen4 | Plain | 2.8% | 53.3% | 5.05 | 0.01 | 273,220 |
| Qwen4 | DMTP | 1.0% | 50.3% | 4.80 | 0.00 | 420,762 |
| Flash-Next | MTP | 3.0% | 52.8% | 6.34 | 0.00 | 218,469 |
| Flash-Next | Plain | 2.9% | 52.9% | 5.86 | 0.00 | 211,665 |
| Flash-Next | DFlash2 | 2.9% | 52.9% | 6.53 | 0.00 | 217,652 |

## Fused GDN prefill · RTX 4090 at 450 W

The [CUTLASS build](full-mirror.md#cutlass-gdn-prefill) fuses QKV projection,
convolution and SiLU on the automatic chunk grid above 16,384 rows. Each multiple of
256 up to 32,768 and the row count immediately below it qualify. The short-chunk rules
for [Qwen4](../precision/qwen4-35b-a3b.md) and [Flash-Next](../precision/qwen38-flash-next.md)
are unchanged. Fusion is on by default when CMake finds the local CUTLASS headers.

With CUDA 13.3 and CUTLASS 4.9.0, a development sweep checked every FP32 projection
element at all 128 new sizes against the corresponding rows of two 16,384-row cuBLAS
products per model. All matched bit for bit. The parity tests compare the fused scan
against the full cuBLAS projection at nine large sizes, checking FP16 output, recurrent
state and convolution history. Recheck on other GPUs and library versions.

At 32,768 rows, the projection and scan took 12.117 → 10.540 ms on Qwen4 and
18.066 → 16.063 ms on Flash-Next. Use `gdn_chunk_parity_a3b --exclusive-cuda --bench`
and `gdn_chunk_parity --exclusive-cuda --bench` to repeat the kernel comparisons.

### Request prefill · RTX 4090 at 450 W

In a separate development build, a test command alternated the existing CUTLASS switches
between requests within one process. Disable adaptive swaps and PCIe balancing, keep
Qwen4 DFlash2 and Flash-Next MTP, and warm both paths at 32,768 tokens. For each input
length alternate the starting path across prompt pairs and generate 64 greedy tokens.
Rates use total input tokens divided by summed prefill time. The 32,768-token comparisons
isolate a single 32,767-row chunk. Longer requests can include a 16,384-row head chunk
that already qualified for fusion.

| Model | Input | Pairs | cuBLAS tok/s | CUTLASS tok/s | Change |
|---|---:|---:|---:|---:|---:|
| Qwen4 | 32,768 | 4 | 15,642.7 | 15,966.5 | +2.07% |
| Qwen4 | 65,536 | 2 | 16,133.9 | 16,575.9 | +2.74% |
| Qwen4 | 81,921 | 2 | 15,957.0 | 16,289.4 | +2.08% |
| Flash-Next | 32,768 | 4 | 8,141.3 | 8,247.1 | +1.30% |
| Flash-Next | 65,536 | 2 | 8,236.5 | 8,361.0 | +1.51% |
| Flash-Next | 81,921 | 2 | 8,232.1 | 8,308.1 | +0.92% |
| Flash-Next | 131,072 | 1 | 8,278.6 | 8,410.8 | +1.60% |

At 32,768 tokens the prefill DMA counter recorded 1,906 expert transfers on Qwen4
and 20,115 on Flash-Next per request, unchanged by fusion.
All 512 Qwen4 and 576 Flash-Next greedy tokens in the table matched. Two extra
Qwen4 requests at 524,288 tokens differed. The first grew the KV cache and staged
81,005 experts. The second staged 81,549. They are excluded from the table.

A separate 524,288-token replay kept adaptive swaps and PCIe balancing off. With DFlash2,
three cuBLAS runs and one CUTLASS run produced identical first-position logit hashes.
Even the first two cuBLAS controls diverged at generated token 26. The warmed pair
shared the first 14 logit hashes and diverged at token 26. The difference during
verification remains unexplained. These samples cannot establish a decode speedup.

With plain Qwen4 decode at 524,288 tokens, two cuBLAS controls and one CUTLASS run
matched all 64 logit hashes and greedy tokens. The warmed requests both staged 74,341
experts with 8,633 slots. Prefill rose from 14,764 to 15,036 tok/s (+1.84%, one pair).

### QKV pipeline depth · RTX 4090 at 450 W

The fused QKV projection uses four pipeline stages and four warps per
128 × 64 tile. Shared memory per block rises from 36 to 48 KiB. The
[gate projection](gdn-gate.md) keeps its own 36 KiB allocation. Neither
the VRAM workspace nor the arithmetic changes.

In separate Nsight Compute samples at 1,024 rows, increasing the QKV warp
count to eight doubled occupancy but raised barrier stalls from 3% to 16%
of active warp cycles. Keeping four warps and adding a pipeline stage
cut long scoreboard stalls from 3.30% to 1.36% on Qwen4 and from 2.53%
to 1.21% on Flash-Next. L2 hit rates stayed near 98%.

Development comparison against `d6003730` with exclusive CUDA, both kernels
in the same process and identical random inputs. Each sample includes the
projection, convolution, SiLU and tile edge correction. Alternate execution
order, warm up for two rounds and take the median of 40 samples of 20 calls.
All FP32 outputs and convolution histories matched bitwise.

| Model | Rows | Three stages, µs | Four stages, µs | Time saved |
|---|---:|---:|---:|---:|
| Qwen4 | 1,024 | 222.822 | 221.794 | 0.46% |
| Qwen4 | 1,279 | 281.216 | 280.214 | 0.36% |
| Qwen4 | 1,536 | 347.085 | 345.032 | 0.59% |
| Qwen4 | 2,047 | 451.377 | 448.665 | 0.60% |
| Flash-Next | 1,024 | 349.005 | 347.238 | 0.51% |
| Flash-Next | 1,279 | 458.982 | 458.445 | 0.12% |
| Flash-Next | 1,536 | 528.000 | 526.005 | 0.38% |
| Flash-Next | 2,047 | 699.110 | 693.960 | 0.74% |

At 1,024 rows this gives 154.20 → 154.92 and 153.83 → 154.61 TFLOP/s
respectively, counting only projection FLOPs. Both parity commands above
print QKV timings at 8,191, 1,024 and 2,047 rows. Isolated `nvcc --time`
totals were 16.07 s for `gdn_cutlass.cu` and 7.08 s for `gdn_chunk_parity.cu`
on sm_89. The kernel compiled for sm_86 in 16.73 s. Only sm_89 ran.

The engine ABBA used the [eight-warp gate setup](gdn-gate.md) with
`--max-context 32768` to keep KV capacity fixed. Qwen4 DFlash2 kept
10,240 expert slots and Flash-Next MTP kept 7,233. Include both repetitions
from each fresh process and divide prompt tokens by median engine time.

| Model | Prompt tokens | Three stages, tok/s | Four stages, tok/s |
|---|---:|---:|---:|
| Qwen4 | 24,576 | 15,653.0 | 15,652.0 |
| Qwen4 | 32,000 | 16,061.0 | 16,082.8 |
| Flash-Next | 16,384 | 7,585.4 | 7,589.2 |
| Flash-Next | 32,000 | 8,179.9 | 8,185.6 |

| Decode | ms/window | Passes/s | tok/s |
|---|---:|---:|---:|
| Qwen4 | 5.765 → 5.786 | 173.46 → 172.83 | 451.8 → 450.2 |
| Flash-Next | 19.665 → 19.730 | 50.85 → 50.69 | 98.7 → 98.4 |

Engine differences were within run-to-run variation. Decode skips this kernel.
The seven [greedy prompts](gdn-gate.md) at 49,152 context matched all 448
IDs per model. The production parity suites matched GPU outputs, recurrent
state and history exactly. Against the sampled double-precision CPU convolution,
maximum absolute / relative errors were 1.03e−6 / 1.68e−5 for Qwen4 and
1.33e−6 / 4.70e−4 for Flash-Next.

### Off-grid QKV probes · RTX 4090 at 450 W

A separate development probe forced QKV fusion at the two fallback heights
in the [structured prompt trace](cutlass-traces.md) and compared one layer
with the full cuBLAS product and scan. Both used the same gate inputs.
The table gives median milliseconds after three warm-ups and ten alternating
samples. Output, state and history matched bitwise at both heights and their
immediate neighbors on both models.

| Rows | Qwen4 cuBLAS → fused | Flash-Next cuBLAS → fused |
|---|---:|---:|
| 8,363 | 3.153 → 2.715 | 4.602 → 4.105 |
| 16,949 | 6.314 → 5.469 | 9.360 → 8.371 |

At 8,193 rows Qwen4 differed in 5,825,133 of 33,558,528 FP16 elements,
state and history. Flash-Next matched. Both matched at 16,385 rows.
These probes leave the production eligibility rules unchanged.
