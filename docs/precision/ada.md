# Ada execution and validation

[简体中文](../zh/precision/ada.md)

Adamant's Ada implementation is in early development. The Linux sm_89 Release build
passes with CUDA 13.0.88, GCC 14.3.1, and warnings as errors. Runtime validation
is incomplete; compilation does not establish numerical correctness. Upstream
measurements in [qwen38-flash-next.md](qwen38-flash-next.md) and the pages beside it are not Adamant results.

## Ampere (sm_86)

`include/basalt/cuda_target.hpp` accepts compute capability 8.6 alongside 8.9;
`CMAKE_CUDA_ARCHITECTURES` takes `86`, `89` or `86;89` (default `89`), anything else is a
configure error. `gpu "auto"` selects every visible Ada or Ampere card; an explicit card of
another capability stops the start. No kernel uses FP8 or FP4 tensor instructions (NVFP4 runs
as integer MMQ), so no weight pack or KV format is excluded on 8.6 by design.

Ampere is not yet validated. The sm_86 build compiles; still open on Ampere hardware:

- Kernel parity tests against the current and CPU reference kernels.
- Decode-path PPL/KLD against the BF16 reference (`basalt-bench --quality`).
- Memcheck of the `cp.async` copy paths.
- Fast paths gated on SM count and their fallback on smaller cards.
- Performance and default tuning for 8 GB-class cards.

## Execution changes

| Operation | Adamant implementation | Numerical consequence requiring validation |
|---|---|---|
| MMQ prompt experts | Existing integer MMA tiles, without programmatic dependent launch; all configured formats retained | No arithmetic or tile-selection changes intended. Cross-device equality is not assumed. |
| NVFP4 prompt experts | Integer MMQ at all prompt sizes, not native FP4 tensor instructions | Activations use MMQ's q8_1 rounding instead of E2M1/UE4M3 rounding for long prompts. This changes numerics relative to upstream's native FP4 path. Weight bytes remain in the same format. |
| Fused prompt experts, Q5_0 down | The fused int8 prompt kernels, both the per-stage decode and v2, read Q5_0 down blocks: the high bits go into the weight bytes as in decode. A pack whose every layer they cover keeps only their MoE buffers, and its chunks from 16,384 tokens stream through the 384-slot ring, as MMQ packs do. | From 6,144 tokens per chunk, Q5_0 down layers leave MMQ: int8 activations and H per 32 values, summed in another order. Against an FP64 reference, `prefill_fused_iq_test` gives the same relative RMS error as MMQ: 1.43e-2 for IQ3_XXS / Q5_0 and 1.45e-2 for IQ4_XS / Q5_0. Fused and MMQ outputs differ by 1.5e-4. BF16 quality comparison is pending ([details](#fused-prompt-experts-with-q5_0-down)). |
| Prompt attention layers | The block selection scores as many queries per launch as the scores buffer holds at the chunk's own block count, and a batch below 4,096 blocks per query takes the reference top-k. One kernel splits, normalizes and rotates the query heads. With unrotated int8 KV, the attention kernel applies the output gate and writes the FP16 rows the output projection reads. Its warps gather their tiles into one stage each instead of two, so two blocks share a multiprocessor. | Kernels, inputs and reduction order are unchanged. The query path and the gated output are bitwise equal to the separate kernels (`prefill_qsa_q_test`, `qsa_prompt_attn_parity`), and the selections are identical (`qsa_topk_parity`). The single-stage kernel's outputs hash equal to the double-buffered one's. Greedy continuations of four long prompts were identical ([details](#prompt-attention-layers)). |
| Prompt block selection from 32K tokens of context | A selection call whose last query has 8,192 blocks or more scores every block once in single-pass FP16 (FP32 accumulation), then scores again in 3xTF32 only the blocks whose error bound reaches the query's top-k cut-off (`qsa_two_pass.hpp`). `--exp qsa_select_3x=1` scores every call in 3xTF32. | The selected cells equal the 3xTF32 scorer's by construction; kept single-pass scores are not used past the selection. `qsa_two_pass_test` and `qsa_two_pass_parity` pass, `--exp qsa_two_pass_check=1` found no difference on real prompts, and greedy continuations were identical ([details](#two-pass-block-scores)). |
| Decode block selection | Without thread-block clusters, a decode window's top-k runs on a cooperative grid sized by the capacity: a query takes the fewest CTAs whose slices hold its blocks, and they total each radix pass's histogram in the verifier's scratch behind a per-query barrier. A query one CTA holds needs no barrier. | The selection rule and its integer counts are unchanged, so the cells are identical (`qsa_topk_parity`). Greedy continuations at 4K to 1M tokens of context were identical. |
| Dense tensor-core projections and QSA middle | Local async-copy staging and supported integer MMA instructions | Must compare scale application and reduction order to the reference and test token-width invariance. |
| Fused hyper-connection read | Cooperative async copies replace tensor-map transfers; hc8 storage and the unfused implementation remain | Copy/layout equivalence and unchanged arithmetic are design intentions, not measured bitwise identity. Selecting this read instead of the unfused read can change numerics. |
| Fused GDN recurrence and norm | Four column groups in one block, with local shared-memory exchange instead of distributed shared memory | Each rank's arithmetic and the order of norm partials are intended to match the reference. Requires output/state parity and synchronization validation. The separate recurrence/norm path remains. |
| Persistent GDN middle | Not part of the Ada implementation; projections, recurrence, and norm execute as separate kernels | Path selection and reduction order can differ from the upstream persistent path. Evaluate quality rather than assuming identity. |
| Staged GPU expert rows | Cooperative async copies and block barriers replace bulk-copy completion barriers | Weight bytes and row-dot arithmetic are intended to remain unchanged. Validate stage reuse, tail work items, and peer execution. |
| Grouped expert launches | Ordered stream launches replace dependent launches | The existing fused SwiGLU/q8_1 arithmetic remains; validate ordering and exact output. |
| Scalar CPU quantizers and activation parity references | Host compilation disables multiply-add contraction | Q8_K rounds its product to fp32 before integer rounding, matching explicit-rounding SIMD and GPU kernels. This can change scalar quantization compared with a compiler-contracted build; validate exact ties and tiny activations. |
| CPU Q5_0 × Q8_0 expert down projection | F16C converts the weight and activation scales together. Their FP32 product, the fused multiply-adds, and the final reduction retain their order. | At 640 inputs and 2,560 outputs, `iq_avx2_test` matches the original kernel's frozen hash across windows of 1–8 tokens. Maximum absolute error against a dequantized double-precision dot product was 3.11 × 10⁻⁶. The UD-IQ4_XS pack produced identical greedy output across 900 tokens on three fixtures with 6,411 expert slots pinned. |
| GPU Q5_0 expert down projection | Integer multiplication spreads four packed high bits into their respective weight bytes before the existing dot product. | Grouped output matched the per-entry CUDA kernel bit for bit at 640 inputs and 2,560 outputs. |
| CPU expert activations | Once a layer's batch starts, the pool's threads quantize its token activations, one token per thread. Gate/up tasks wait behind a release/acquire gate and prefetch their rows meanwhile. | The quantizers, inputs and outputs are unchanged; only the thread differs. With the pool quantizing, `pool_native_test` matches single-thread output bit for bit for 1–130 experts. With placement pinned, UD-IQ4_XS produced identical greedy output across 900 tokens on three fixtures. |
| Decode L2 prefetch order | While a combine waits for the CPU tier, the lazy prefetch reads the next layer's hyper-connection read matrices into L2 first: the attention read's 8-bit copies, the FFN read's, the router and the shared expert's gate row. The mixer's weights follow in the order it reads them, including a GDN layer's recurrence weights. | Prefetch order only; kernels, inputs and reduction order are unchanged. With placement pinned, UD-IQ4_XS produced identical greedy output across 900 tokens on three fixtures. |
| Layer 1's PLE projections | With the n-gram table locked in RAM (`--ple-io ram`), a Q8_0 key also takes the side branch, whose rows the host gathers as the window starts. The branch forks when layer 0's experts start, and layer 0's lazy prefetch follows it. | Scheduling only; kernels, inputs and reduction order are unchanged. With placement pinned and `--ple-io ram`, UD-IQ4_XS produced identical greedy output across 900 tokens on three fixtures. |
| CPU pool L3 shares and warm-up | On a processor with several L3 caches, which Windows reports, each pool worker runs on one core. A native batch splits every expert's rows into one share per cache, and that cache's threads claim the share first. Between layers, each cache's threads read their own rows of the three likeliest next-layer experts. The reads start once the GPU has had time to read the layer's CPU rows and stop when the next layer's ring arrives. | Only the split of rows across threads changes; each row's dot product and reduction order are unchanged. On both pools, `pool_native_test` matches single-thread output bit for bit for 1–130 experts. With placement pinned and `--ple-io ram`, UD-IQ4_XS produced identical greedy output across 900 tokens on three fixtures. |
| Weight prefetch | Per-cache-line prefetch replaces bulk prefetch | No model arithmetic changes intended. Profile independently; no speed claim is made. |
| Native GR RMSNorm weight prefetch | Loads gamma values before the original input reduction for supported row widths, then uses them in the output pass; the input accumulation loop is unchanged | `native_gr_norm_parity` matches the previous kernel bitwise and compares against a double-precision CPU reference. Development A/B at 450 W: 2560 columns, baseline→prefetch 2.769→2.493 µs; 4096 columns, 2.615→2.683 µs. Results vary by width; no end-to-end speed claim. Technique follows NInfer Apache-2.0 commit `9954867a`; no source was copied. |
| Native MMQ expert gather and output map | One grouped gather handles each native expert group after waits on its staged slots; identity row destinations are derived from expert bounds instead of a per-run iota buffer. At widths where MMQ reads no byte past a matrix, a resident expert is read where it lies through a table of per-expert addresses, and only ring slots are gathered | Weight bytes and MMQ arithmetic are unchanged. Grouped/per-expert parity passed; gathered, partly in-place and all in-place products are bitwise equal, with zero memcheck errors (`prefill_mmq_in_place_test`); IQ4_XS focused memcheck and racecheck reported zero errors and hazards. A deployed-pack memcheck completed a 511-token prefill and reached verify capture, then timed out without a sanitizer summary; it is incomplete. |
| Shared expert gate/up MMVQ pair | One launch handles two same-format Q8_0 or Q6_K projections over the same Q8_1 inputs; each output uses the existing exact-layout MMVQ row and reduction code | CPU reference and focused GPU parity pass; final-binary deployed-pack greedy check passed 900 tokens across 3 requests. Pair eligibility is restricted to 2–8 columns, exact multi-column mode, and a shared stream; other calls keep the prior launches. One matched development A/B at 450 W used the deployed IQ4_XS pack, profile `c31d790a…`, 7,461 resident slots, CPU share 0.60, PCIe share 0.55, context 262144, int8 KV, spec 4, chunk 32768, seed 1: 4096-token prefill 2777.34→2775.68 ms; decode conversion 152.396→153.537 ms, struct 232.277→234.923 ms, prose 152.182→152.530 ms; struct verify window 17.197→17.003 ms and verify 14.096→13.905 ms (58.15→58.81 tokens/s). This is one development pair with mixed small changes; it does not establish a general speedup. Full-model memcheck is incomplete. BF16 quality comparison is pending because a usable BF16 reference run was unavailable. |
| Decode CPU/PCIe miss split (`--exp pcie_balance=1`) | The per-layer fit changes the fixed 1.85 factor to a linear pool-rate factor from 1.85 at 30 GB/s to 0.8 at 12 GB/s; the rounded PCIe share cap rises from 0.60 to 0.95 | Scheduling changes which expert misses run on CPU versus GPU. Expert arithmetic is unchanged, but accumulation order and output numerics may change. BF16 quality validation and Ada performance measurements are pending; no quality or speed claim is made. |

### CPU Q5_0 decode

Windows Release development A/B on a Ryzen 9 3950X and one RTX 4090 at **450 W**, with UD-IQ4_XS, int8 KV, 262,144 context and spec 8.
In ABBA order, the 16-thread down projection averaged 32.3 → 27.3 µs per expert for one token (34.9 → 41.3 GB/s of weights) and 77.9 → 50.0 µs for four tokens.

With the same 6,411 experts pinned, mean decode time per window fell from 40.92 to 39.71 ms on conversation, 154.39 to 148.54 ms on structured output, and 36.60 to 35.51 ms on prose.
Starting from the same placement with up to 160 adaptive swaps per round, mean token throughput changed by +0.9%, −1.0%, and +1.4%, respectively. The adaptive runs showed no consistent throughput gain.

### GPU Q5_0 decode

Windows Release development ABBA runs used UD-IQ4_XS, int8 KV, 262,144 context and spec 8 on one RTX 4090 at **450 W**.
With 12 experts per layer from layers 0 and 4 and three tokens per expert, the down projection averaged 13.81 → 12.89 µs (979 → 1,049 GB/s of weights).

| Fixture | Pinned ms/window | Pinned windows/s | Adaptive ms/window | Adaptive windows/s |
|---|---:|---:|---:|---:|
| Conversation | 39.55 → 39.70 | 25.28 → 25.19 | 30.25 → 30.52 | 33.06 → 32.77 |
| Structured output | 148.30 → 147.51 | 6.74 → 6.78 | 47.57 → 47.35 | 21.02 → 21.12 |
| Prose | 35.83 → 35.76 | 27.91 → 27.97 | 22.69 → 22.25 | 44.08 → 44.98 |

The runs started with the same 6,411 GPU expert slots and the same placement. The adaptive runs allowed up to 160 swaps per round.
With placement pinned, the two builds generated the same 900 greedy tokens across the three fixtures.

### CPU expert per-layer cost

Windows Release development ABBA runs used UD-IQ4_XS, int8 KV, 262,144 context, spec 8 and 16 pool workers on a Ryzen 9 3950X and one RTX 4090 at **450 W**.
They measured two changes together: the read-ahead helper wakes only for experts read from the file, and the pool's threads quantize the activations.

| Fixture | Pinned ms/window | Pinned windows/s | Adaptive ms/window | Adaptive windows/s |
|---|---:|---:|---:|---:|
| Conversation | 35.75 → 35.38 | 27.97 → 28.27 | 25.89 → 25.89 | 38.62 → 38.63 |
| Structured output | 135.83 → 135.39 | 7.36 → 7.39 | 42.17 → 42.23 | 23.72 → 23.68 |
| Prose | 31.49 → 31.13 | 31.76 → 32.12 | 21.07 → 20.96 | 47.45 → 47.70 |

The runs started with the same 6,648 GPU expert slots and the same placement. Each build ran three pinned sessions and two adaptive sessions, with up to 160 swaps per round.
Host planning fell by 0.19–0.31 ms per window. In the adaptive runs, two sessions of the same build differed by up to 0.85 ms per window, more than either build differed from the other.

### Decode L2 prefetch

Compute capability 8.9 has no programmatic dependent launch; the engine logs none in any captured window. Each decode kernel therefore starts after the previous one ends and stages no weights early.
In a trace of a pinned conversation session, a layer's first hyper-connection read took 20.4 µs at one token. In `hc_fused_parity` the same read takes 12.1 µs with its matrices in L2 and 27.7 µs without.

Windows Release development ABBA runs used UD-IQ4_XS, int8 KV, 262,144 context, spec 8 and 6,648 GPU expert slots on a Ryzen 9 3950X and one RTX 4090 at **450 W**.
GPU-reach is the time the host waits for the GPU between layers.

| Fixture | Pinned GPU-reach ms/window | Pinned ms/window | Adaptive GPU-reach ms/window | Adaptive ms/window |
|---|---:|---:|---:|---:|
| Conversation | 6.38 → 6.11 | 35.72 → 35.74 | 7.26 → 7.05 | 26.56 → 26.68 |
| Structured output | 8.88 → 8.59 | 138.50 → 137.98 | 8.47 → 8.22 | 42.81 → 44.49 |
| Prose | 6.09 → 5.81 | 31.42 → 32.00 | 7.09 → 6.97 | 21.22 → 21.13 |

Each build ran two sessions per mode; the adaptive runs allowed up to 160 swaps per round.
Two sessions of one build differed by at most 0.12 ms in GPU-reach. Their CPU expert time differed by up to 2.0 ms for the same work, which is more than the change, so the window times do not resolve it.

### Layer 1's PLE projections

On the main path, layer 1's PLE projections run after layer 0's combine. They read about 41 MB of weights, which evicts layer 1's prefetched weights from L2.
The side branch needs the window's table rows as the window starts. Read from the file, a row took about 1.3 ms at the median, longer than layer 0. Windows serves these reads through the file cache because the model file is also mapped.
A native key therefore takes the branch only when the table is locked in RAM.

Windows Release development ABBA runs with `--ple-io ram` used UD-IQ4_XS, int8 KV, 262,144 context, spec 8 and 6,648 GPU expert slots on a Ryzen 9 3950X and one RTX 4090 at **450 W**.

| Fixture | Pinned GPU-reach ms/window | Pinned ms/window | Adaptive GPU-reach ms/window | Adaptive ms/window |
|---|---:|---:|---:|---:|
| Conversation | 6.11 → 5.96 | 35.70 → 35.10 | 7.10 → 6.98 | 25.39 → 25.04 |
| Structured output | 8.55 → 8.40 | 137.31 → 136.84 | 8.32 → 8.09 | 42.02 → 41.78 |
| Prose | 5.82 → 5.69 | 31.18 → 30.73 | 6.97 → 6.83 | 20.98 → 20.09 |

Each build ran two sessions per mode; the adaptive runs allowed up to 160 swaps per round.
A trace of a pinned conversation session measured 128 µs from layer 0's combine to the launch of layer 1's experts. Before this change and the prefetch order above, the same span took 242 µs.

### CPU pool L3 shares

A Ryzen 9 3950X has four L3 caches with four cores each. In a CPU-only microbenchmark, a core read lines that another core of its cache had just read at 400–556 GB/s, but lines held by another cache at 30–40 GB/s, slower than the 43 GB/s it read from RAM.
Without the shares, the warm-up runs only when every layer's experts have the same size, which excludes UD-IQ4_XS. Split evenly across the workers instead of by cache, it brought no gain there: most lines a worker read sat in another cache than the computing thread's.

The warm-up's reads compete with the GPU's reads of the layer's CPU rows from RAM, so they wait for those rows to cross at 25 bytes per ns, about 5 µs on conversation and 23 µs on structured output. In a pinned sweep, a fixed 5 µs instead raised structured output's GPU-reach by 0.56 ms per window rather than 0.19.
The warm-up stops when the next layer's ring arrives. Reading on, it tripled the host's own per-layer work (plan, activations, job list).

Windows Release development ABBA runs with `--ple-io ram` used UD-IQ4_XS, int8 KV, 262,144 context, spec 8, 16 pool workers and 6,648 GPU expert slots on a Ryzen 9 3950X and one RTX 4090 at **450 W**.

| Fixture | Pinned GPU-reach ms/window | Pinned ms/window | Adaptive GPU-reach ms/window | Adaptive ms/window |
|---|---:|---:|---:|---:|
| Conversation | 5.96 → 6.10 | 35.34 → 33.38 | 6.97 → 7.26 | 25.13 → 24.69 |
| Structured output | 8.36 → 8.48 | 135.82 → 135.20 | 8.02 → 8.22 | 41.91 → 41.34 |
| Prose | 5.69 → 5.83 | 30.88 → 29.35 | 6.85 → 7.08 | 20.63 → 19.94 |

Each build ran two sessions per mode; the adaptive runs allowed up to 160 swaps per round.
CPU expert time fell by 1.2–2.5 ms per window with placement pinned and by 1.2–1.5 ms with adaptive swaps.
On a processor with one L3 cache, and on Linux, where the engine reads no cache layout, the pool and the warm-up are unchanged.

### Fused prompt experts with Q5_0 down

UD-IQ4_XS has 33 layers with Q5_0 down rows. On MMQ, such a layer's streamed chunk adds a host sync for the grouping, a gather into 16-expert group buffers and q8_1 of every routed slot.
`prefill_fused_iq_test` timed one layer at 16,384 tokens with 512 experts in VRAM:

- IQ3_XXS / Q5_0: 16.5 ms on MMQ, 8.4 ms fused on v2.
- IQ4_XS / Q5_0: 16.8 ms on MMQ, 11.8 ms fused.

With every layer covered, a 32,768-token chunk borrows 3,573 cache slots (8.2 GiB) instead of 4,798 (11.0 GiB).
Reads remain bound by expert copies over PCIe. Shorter MoE halves help where the 384-slot ring keeps the copy engine busy: at 16,384 tokens and above.
At that size, a 256-slot ring made a 17,008-token read 4.2% slower. A 640-slot ring was 0.8–1.6% slower than 384, because its extra borrowed slots cost more copies than its depth saves.

Windows Release development ABBA runs used UD-IQ4_XS, int8 KV, 262,144 context, 16 pool workers, `--ple-io ram` and 6,648 GPU expert slots on a Ryzen 9 3950X and one RTX 4090 at **450 W**.
Each warm session read fresh real-text prompts and answered with one token.

| Prompt tokens | Read on MMQ, ms | Read fused, ms |
|---:|---:|---:|
| 8,914 | 2,137 | 2,103 |
| 17,558 | 2,883 | 2,627 |
| 20,031 | 3,254 | 2,953 |
| 26,037 | 4,144 | 3,747 |
| 26,940 | 4,294 | 3,894 |

With placement pinned, four prompts of 7,113 to 17,010 tokens each produced 64 greedy tokens.
Two continuations matched MMQ's. Two differed from the first token, and all four were coherent.
MMQ reading in 6,144-token chunks also changed two of its continuations: one in the same way as the fused path, the other from token 25.

### Prompt attention layers

In a 16,676-token read, the ring filled during each of the 12 attention layers' attention halves and the expert copies stopped for 7–26 ms.
Per attention layer at that length:

- Block selection: 66 launches of 256 queries became 5 of about 4,000, 4.4 → 2.3 ms.
- Query split, norm and rotary: 2.3 → 1.0 ms.
- Attention with its output gate: 13.8 → 13.4 ms.
- The int8 attention kernel at two blocks per multiprocessor: 13.4 → 9.75 ms.

Windows Release development ABBA runs used the setup above at **450 W**; warm sessions read fresh prompts:

| Prompt tokens | Read with separate passes, ms | Read fused, ms | Fused, two blocks per multiprocessor, ms |
|---:|---:|---:|---:|
| 18,481 | 2,765 | 2,680 | 2,632 |
| 19,068 | 2,822 | 2,767 | 2,723 |
| 24,554 | 3,542 | 3,494 | 3,420 |
| 31,663 | 4,541 | 4,461 | 4,433 |

The last column comes from a second ABBA against the fused build, which read 2,675, 2,770, 3,495 and 4,466 ms there; at 31,663 tokens one of its two sessions read 4,470 ms.
Gathering a tile's K half under the previous tile's p.v, and its V half under its own q.k, gained nothing more: the second block already hides the gathers.
Neighbouring queries share too few cells to share tiles. In a real 16,676-token read, the union of four consecutive queries' selections is 1.7–2.0 times one query's, which would cost more tensor-core work than the gathers it saves.

### Two-pass block scores

The block scores grow with the context, so from 32K tokens of context the selection takes the two-pass scorer ported from Strata.
`qsa_two_pass_parity --bench` (256 queries a call) on sm_89, against the 3xTF32 scorer: 0.95x at 32K, 1.58x at 128K and 1.68x at 256K tokens of context.

With `--exp qsa_two_pass_check=1`, prompts of 64K, 128K and 240K tokens compared 4.14 million queries with the 3xTF32 scorer.
No query selected other cells, the 336 million blocks scored again matched bit for bit, and every kept single-pass score lay inside its bound (at most 0.18 of it).

Windows Release development ABBA runs used the setup above with a -550 MiB reserve at **450 W**.
Each session read two fresh real-text prompts per length, each followed by 16 greedy tokens; a cell is the mean of four reads.

| Prompt tokens | Read with 3xTF32 scores, ms | Read with two-pass scores, ms |
|---:|---:|---:|
| 32,768 | 5,618 | 5,574 |
| 65,536 | 9,363 | 9,281 |
| 131,072 | 18,765 | 18,301 |
| 245,760 | 37,368 | 35,479 |

The greedy tokens after every prompt were identical in all sessions and in the build before the change.
Shorter contexts keep the 3xTF32 scorer, and decode does not use this path.

A settled query's top-k reads only its short list instead of its whole row: the candidates whose bound reaches the lower end of the cut-off window (`qsa_two_pass.hpp`), 500 to 700 blocks on real prompts.
The threshold and the cells are the row's by construction; `--exp qsa_two_pass_check=1` on 64K and 250K prompts compared 2.5 million queries with no difference, and the greedy tokens after both were identical to the build before.
`qsa_two_pass_parity --bench`: the top-k of a 256-query call takes 26 µs instead of 157 µs at 256K tokens of context.
Development ABBA at **450 W** with `--max-context 1048576`, two reads per build and length:

| Prompt tokens | Read with the row top-k, tok/s | Read with the short lists, tok/s |
|---:|---:|---:|
| 255,454 | 12,847 | 13,345 |
| 511,593 | 10,998 | 11,874 |
| 1,001,442 | 8,107 | 9,737 |

Pass 1 multiplies FP16 operands (m16n8k16, FP32 accumulation) instead of TF32: each norm in the bound covers both the FP16 and the TF32 split, and a value past FP16's range leaves its block without a bound, so its query is scored again in full (`qsa_two_pass.hpp`).
`--exp qsa_two_pass_check=1` on 64K and 250K prompts compared 2.5 million queries with no difference, every kept score inside its bound (at most 0.17 of it), and the greedy tokens after both were identical to the build before.
`qsa_two_pass_parity --bench` at 256K tokens of context: pass 1 takes 137 µs instead of 276 µs, a 256-query call 321 µs instead of 460 µs.
Development ABBA at **450 W** as above:

| Prompt tokens | Read with TF32 pass 1, tok/s | Read with FP16 pass 1, tok/s |
|---:|---:|---:|
| 255,454 | 13,402 | 13,806 |
| 511,593 | 11,874 | 12,592 |
| 1,001,442 | 9,700 | 10,743 |

### 0.3.1 paths

- **Mixed gate/up layers** (`experts.layout` v7: UD-IQ1_S layer 18 is IQ2_S gate with IQ2_XXS up). Each half is decoded in its
  own format by the same row code; the decode glue and the persistent peer kernel have mixed builds, the MMQ prompt slot is
  padded to whole blocks of both types, and the CPU tier runs each half through its type's row kernel. Intended bitwise-equal
  to the uniform kernels; `mixed_gu_parity` passes bitwise on sm_89.
- **Peer prompt share** (`prefill::PeerShare`). The second card computes its experts' prompt rows from staged group buffers
  with the same MMQ formats and the same q8_1 activations the main card writes, then returns the rows. Intended bitwise-equal
  to the main card's rows; upstream's `peer_share_parity` checks the gathered bytes. `peer_share_parity` and
  `peer_experts_parity` need two GPUs and skip on one; not measured on Ada. The FP4 streamed-chunk fallback is not
  carried, so chunks at or above `stream_all_min()` stay on the primary.
- **Glue-path formats** (Q5_K/Q6_K gate/up rows, IQ4_XS gate/up rows, (IQ3_S|IQ4_XS)/Q8_0 pairs). Same row dots and
  accumulation order, fused launches only; `dec_moe_parity --kq` and `native_grouped_parity --glue` pass bitwise on sm_89.
- **Batch K/V streaming** (`kv_stream`'s segment resolve, `--kv-resident` with `--batch`). Same rows through a segment
  cursor; `kv_stream_parity` passes on sm_89.

On the deployed IQ4_XS pack, 64 greedy tokens (prose ids, int8 KV, expert cache 700, swaps 0, one RTX 4090 at 450 W) are
identical between the pre-merge build and this one.

## Prompt memory and peer execution

Integer MMQ sizes intermediate buffers for all routed rows. Large NVFP4 prompt
chunks can therefore require substantially more scratch memory than the native
FP4 implementation; automatic fitting may select a smaller chunk. Validate actual
allocation sizes and long prompts rather than extrapolating from short fixtures.
Only routed-only prompt chunks are shared with the peer; chunks at or above
`stream_all_min()` stay on the primary. Both peer-exclusive streaming and ordinary
peer placement require separate coverage on a second card.

Prompt splitting retains its existing NVFP4 pack-eligibility check using weight
metadata, independently of the removed execution API. Its inherited cost model
and chunk thresholds have not been calibrated for integer MMQ on Ada; neither
split correctness nor its performance benefit has been established.

## Required evidence

The [contribution requirements](../../CONTRIBUTING.md) apply, in particular the
parity test every new or changed kernel needs. Existing kernel and prompt-path
parity tests must pass against the current reference kernels and independent CPU
references, including non-finite output rejection, model geometry, window widths,
and token positions.

Memory, race, initialization, and synchronization checks are required for changed
copy and synchronization paths. Resource and graph-capture behavior must be
verified on the target GPU, not inferred from a successful host test.

The completed port requires decode-path PPL/KLD and top-1 agreement against the
BF16 reference ([method](quality.md#the-bf16-reference)), plus prefill/long-context and
MTP on/off checks. Report the exact
model and fixture identities, pinned expert placement, reference provenance,
configuration, and enforced GPU power limit with results. Do not treat the
short quality fixture as coverage of every prompt path.

The gate is not complete. Kernel parity and memory, race, initialization and
synchronization checks pass on sm_89; end-to-end quality results and performance
claims have not been established. The development measurements taken so far, with
their power limit and configuration, are in the [README](../../README.md#measured-on-ada). Qwen4-35B-A3B has its
decode-path score against BF16 ([precision](qwen4-35b-a3b.md#quality)); its prefill and long-context checks are open.
