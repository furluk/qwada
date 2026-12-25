# GDN commit from saved deltas

[简体中文](../zh/precision/gdn-commit.md) · [Verification recurrence](gdn-recurrence.md)

The fused recurrence can verify a speculative window without modifying
the recurrent state. For each token and value column it computes

```
g = exp(gate)
delta = (V - g * dot(state, K)) * beta
state[r] = fma(g, state[r], K[r] * delta)
```

The state at token `t` depends only on the preceding prefix. Once the
accepted prefix is known, its deltas are valid in the same order. The
commit applies the last line for each accepted token, starting from the
untouched state. Rejected rows have no effect. The FP32 delta replaces
V in the existing replay buffer. The other replay inputs are K and the gate.
The recurrence skips the stores of Q and beta. Convolution history still uses the raw QKV rows.

The commit stages keys in shared memory. A warp reads only the rows it
staged, so warp barriers suffice. The dynamic work queue alternates
between two claim slots to keep a fast warp from overwriting a claim
before other warps read it.

A finisher or a lazy layer can process a previous window of a different
width. All ordinary fused windows of a verifier share the same layout.
A one-token window that updates state in place owes only convolution
history. Split-head and unfused paths retain V replay.

A batch window saves deltas in the same layout. The segmented commit
replays each slot's own accepted prefix on that slot's state.

## Parity

Development comparison against `f5def398` on an RTX 4090 at 450 W.
`dec_gdn_parity --exclusive-cuda --rec-only` checked both geometries
with random inputs, window widths 1–8 and every accepted prefix,
including zero. Two additional recurrence paths ran at width three.
All 104 cases matched V replay bit for bit for state and convolution
history under static, dynamic and lazy commit. Outputs, Q8_1 packing,
K and gates matched the stage kernels. All 18 existing hashes matched.

The full recurrence suite passed, including segmented windows. For 24
mixes of one to eight slots with one to eight rows each, committing
from deltas and from V left the same bits in every slot.
`dec_commit_parity --exclusive-cuda` with `--finisher` matched
static delta replay before, during and after the dynamic commit for
every nonempty prefix. With `--lazy`, all 175 cases matched.
Both suites checked that an in-place update skips state replay
under either layout.

The CPU reference uses the stage gates and double accumulation.
Errors are maxima over absolute differences and differences divided
by `1 + abs(reference)`. State includes convolution history.

| Model | Delta absolute | Delta scaled | State absolute | State scaled |
|---|---:|---:|---:|---:|
| Qwen4 | 9.54e-7 | 1.83e-7 | 4.77e-7 | 1.77e-7 |
| Flash-Next | 7.15e-7 | 1.74e-7 | 4.77e-7 | 1.88e-7 |

Compute Sanitizer memcheck and synccheck passed on `--rec-only`.
Racecheck found no hazards in the three dynamic commits for
Flash-Next at width eight with six through eight tokens accepted.
Only sm_89 ran. The `nvcc --time` totals for `dec_gdn_rec.cu` and
`verify_kernels.cu` were 31.81 s and 17.36 s for sm_89, 31.39 s
and 17.19 s for sm_86.

## Isolated GPU time

Development measurements on an RTX 4090 at 450 W.
`dec_commit_parity --exclusive-cuda --bench-delta` times replay
from V and from saved deltas in the same binary. Each row uses two
warm-up and ten measured A/B/B/A cycles. Times are medians of 20
calls per variant. The state reset and a 128 MiB cache eviction pass
precede each timed call. GB/s counts state reads and writes only.
The test uses identical random data in the V and delta slots.

| Path | Accepted | V µs | Delta µs | Time saved | V → delta GB/s |
|---|---:|---:|---:|---:|---:|
| Qwen4 dynamic | 1 | 248.83 | 225.28 | 9.46% | 506 → 559 |
| Qwen4 dynamic | 2 | 273.41 | 233.47 | 14.61% | 460 → 539 |
| Qwen4 dynamic | 4 | 319.49 | 249.86 | 21.79% | 394 → 504 |
| Qwen4 dynamic | 8 | 408.58 | 278.53 | 31.83% | 308 → 452 |
| Flash-Next lazy | 1 | 233.47 | 232.45 | 0.44% | 943 → 947 |
| Flash-Next lazy | 2 | 237.06 | 236.54 | 0.22% | 929 → 931 |
| Flash-Next lazy | 4 | 237.57 | 235.52 | 0.86% | 927 → 935 |
| Flash-Next lazy | 8 | 246.82 | 241.66 | 2.09% | 892 → 911 |

Qwen4 uses 32 blocks for 30 layers. Flash-Next uses 128 blocks
for 35 lazy layers, without waits or prefetch. Lazy replay already
moves over 900 GB/s at short prefixes and often overlaps CPU work
in the engine. Replacing shared keys with warp shuffles increased
the eight-token lazy time to 291–298 µs. Shared keys use 96 registers
per thread for lazy replay, down from 128 with V replay.

The producer cost is measured separately by
`dec_gdn_parity --exclusive-cuda --bench-rec`. Medians cover two
A/B/B/A cycles against the previous build, with three warm-up and
100 measured graph replays per sample. Each graph covers all 30 or
36 layers. GB/s counts each input once and the recorded outputs.
Across widths 1–8 the change ranged from −0.74% to +1.05% in time.

| Model | Width | V µs/layer | Delta µs/layer | Delta GB/s |
|---|---:|---:|---:|---:|
| Qwen4 | 2 | 4.919 | 4.970 | 556 |
| Qwen4 | 4 | 6.484 | 6.506 | 451 |
| Qwen4 | 8 | 9.115 | 9.057 | 363 |
| Flash-Next | 2 | 6.698 | 6.741 | 617 |
| Flash-Next | 4 | 8.411 | 8.431 | 520 |
| Flash-Next | 8 | 12.828 | 12.847 | 378 |

## Inference

Development A/B against `f5def398` on an RTX 4090 at 450 W with
`--exclusive-cuda --ple-io ram --expert-mirror full`, INT8 KV,
16 workers, adaptive swaps and PCIe balancing off. At a 49,152-token
cap, all 24 greedy requests matched all 1,536 token IDs and accepted
draft counts. Qwen4 DFlash2 offered different draft counts on seven
requests. Its 10,240 GPU slots stayed fixed. Flash-Next MTP moved
from 7,233 to 7,208 to 7,131 slots as KV grew. Its hit and lookup
counts matched on every request.

`qwada-bench` used seed 47, the standard fixture order and warm-up,
a 32,768-token cap and fixed placements of 10,240 and 7,233 slots.
Each model ran in A/B/B/A order with two repetitions per run.
The table shows medians of four samples per build. Verify time
weights the per-width medians by window count. A pass is one
verification window. All structured checksums passed.

| Model and drafter | Task | Verify ms | ms/window | Passes/s | Tokens/s | Change |
|---|---|---:|---:|---:|---:|---:|
| Qwen4 DFlash2 | conv | 4.845 → 4.847 | 5.549 → 5.572 | 180.22 → 179.48 | 470.07 → 468.77 | −0.276% |
| Qwen4 DFlash2 | struct | 6.551 → 6.542 | 7.281 → 7.282 | 137.35 → 137.33 | 1,029.03 → 1,028.88 | −0.015% |
| Qwen4 DFlash2 | prose | 4.398 → 4.391 | 5.079 → 5.082 | 196.88 → 196.76 | 372.64 → 373.01 | +0.099% |
| Flash-Next MTP | conv | 18.221 → 18.050 | 19.421 → 19.311 | 51.49 → 51.78 | 99.99 → 100.55 | +0.562% |
| Flash-Next MTP | prose | 18.845 → 18.706 | 19.681 → 19.684 | 50.81 → 50.80 | 95.77 → 95.74 | −0.022% |

Every throughput range overlapped. One Qwen4 conversation sample
ran at 394.42 tokens/s with 15 windows above 12 ms. The longest
included 22.67 ms in the combined commit and drafting interval. The sample is included. The other
three delta samples ranged from 468.00 to 471.97 tokens/s.

For fresh 16,384-token prompts the prefill controls were
17,270.0 → 17,243.6 tokens/s on Qwen4 and 7,705.9 → 7,707.3
on Flash-Next. Delta replay only affects decode.

A separate Nsight Systems trace of the delta build covered 16
Qwen4 DFlash2 requests with 368 output tokens. Excluding the first
launch, 257 of 274 dynamic commits overlapped the DFlash2 stream.
Kernels on that stream ran during 82.9% of total commit time.
The median commit lasted 291.34 µs, with a median of 2.58 µs
outside the overlap. The overlap measures concurrent GPU execution.
It does not establish the time that a request would save.
