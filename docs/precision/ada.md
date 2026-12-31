# Ada execution and validation

[简体中文](../zh/precision/ada.md)

QwAda's Ada implementation is in early development. Adamant recorded a successful Linux `sm_89` Release build with CUDA 13.0.88, GCC 14.3.1, and warnings treated as errors. QwAda's end-to-end tests cover the maintainer's Windows 11 and RTX 4090 setup.
The remaining platform coverage is described in the [platform guide](../platforms.md). The measurements in [the Flash Next precision guide](qwen38-flash-next.md) and related pages come from upstream.

## Ampere (sm_86)

`include/qwada/cuda_target.hpp` accepts compute capability 8.6 alongside 8.9. CMake accepts only
`86`, `89` or `86;89` for `CMAKE_CUDA_ARCHITECTURES` (default `89`). `gpu "auto"` selects every visible Ada or Ampere
card. Choosing another capability explicitly stops startup. No kernel uses FP8 or FP4 tensor instructions
(NVFP4 runs as integer MMQ), so no weight pack or KV format is excluded on 8.6 by design.

Ampere remains a build target. Runtime validation for this fork on Ampere hardware still includes the following.

- Kernel parity tests against the current and CPU reference kernels.
- Decode-path PPL/KLD against the BF16 reference (`qwada-bench --quality`).
- Memcheck of the `cp.async` copy paths.
- Fast paths gated on SM count and their fallback on smaller cards.
- Performance and default tuning for 8 GB-class cards.

## Execution changes

| Operation | QwAda implementation | Numerical consequence requiring validation |
|---|---|---|
| [Shared expert prefill experiment](../benchmarks/shared-cutlass.md) | One CUTLASS product computes gate and up tiles, then applies SwiGLU and saturates to FP16. Qwen4 accumulates in order. Each Flash-Next warp keeps two FP32 sums for alternating 32-element panels in registers and adds them before activation. | On an RTX 4090 at 450 W with CUDA 13.3, the activation matched cuBLAS plus SwiGLU bit for bit at all ten selected heights per model. Retest each library and device because cuBLAS can change the reduction order. |
| [Router and shared scalar gate](../benchmarks/shared-cutlass.md#reusing-router-inputs-for-the-shared-gate--rtx-4090-at-450-w) | The shared expert experiment tiles BF16 inputs in 8,192 rows. Router products use the full-height reduction order, with one FP32 sum or two alternating partial sums. The scalar gate uses cuBLAS. | On the same RTX 4090 at 450 W, all logits and gate values matched full-height cuBLAS bitwise at six Qwen4 and four Flash-Next heights. Other heights retain the original calls. |
| Native INT8 prompt expert inputs | In the [fused up projection and mix](hc-up-mix.md), four lanes pack each group of 32 FP32 values with its own scale. The router and shared expert still receive their BF16 and FP16 inputs. | On the RTX 4090 at 450 W, `prefill_hc_up_mix_test` matched the separate quantizer byte for byte on both shapes. Peak-normalized maximum error after dequantization against the double-precision mix was 0.003932 for Flash-Next and 0.003911 for Qwen4-35B-A3B. |
| MMQ prompt experts | Existing integer MMA tiles, without programmatic dependent launch; all configured formats retained | No arithmetic or tile-selection changes intended. Cross-device equality is not assumed. |
| NVFP4 prompt experts | Integer MMQ at all prompt sizes, not native FP4 tensor instructions | Activations use MMQ's q8_1 rounding instead of E2M1/UE4M3 rounding for long prompts. This changes numerics relative to upstream's native FP4 path. Weight bytes remain in the same format. |
| Fused prompt experts, Q5_0 down | The fused int8 prompt kernels, both the per-stage decode and v2, read Q5_0 down blocks: the high bits go into the weight bytes as in decode. A pack whose every layer they cover keeps only their MoE buffers, and its chunks from 16,384 tokens stream through the 384-slot ring, as MMQ packs do. | From 6,144 tokens per chunk, Q5_0 down layers leave MMQ: int8 activations and H per 32 values, summed in another order. Against an FP64 reference, `prefill_fused_iq_test` gives the same relative RMS error as MMQ: 1.43e-2 for IQ3_XXS / Q5_0 and 1.45e-2 for IQ4_XS / Q5_0. Fused and MMQ outputs differ by 1.5e-4. BF16 quality comparison is pending ([details](#fused-prompt-experts-with-q5_0-down)). |
| Prompt attention layers | The block selection scores as many queries per launch as the scores buffer holds at the chunk's own block count, and a batch below 4,096 blocks per query takes the reference top-k. One kernel splits, normalizes and rotates the query heads. With unrotated int8 KV, the attention kernel applies the output gate and writes the FP16 rows the output projection reads. Its warps gather their tiles into one stage each instead of two, so two blocks share a multiprocessor. A short part of a conversation past its VRAM pool copies only the K/V blocks its tokens select, into the pool. | Kernels, inputs and reduction order are unchanged. The query path and the gated output are bitwise equal to the separate kernels (`prefill_qsa_q_test`, `qsa_prompt_attn_parity`), and the selections are identical (`qsa_topk_parity`). The single-stage kernel's outputs hash equal to the double-buffered one's. The outputs over the selected blocks are bitwise equal to those over a copy of the whole K/V. The experts that made room for that copy stay in VRAM, so their rows can take the resident kernels, with other rounding. Greedy continuations of four long prompts were identical ([details](#prompt-attention-layers)). |
| Prompt block selection from 32K tokens of context | A selection call whose last query has 8,192 blocks or more scores every block once in single-pass FP16 (FP32 accumulation), then scores again in 3xTF32 only the blocks whose error bound reaches the query's top-k cut-off (`qsa_two_pass.hpp`). `--exp qsa_select_3x=1` scores every call in 3xTF32. | The selected cells equal the 3xTF32 scorer's by construction; kept single-pass scores are not used past the selection. `qsa_two_pass_test` and `qsa_two_pass_parity` pass, `--exp qsa_two_pass_check=1` found no difference on real prompts, and greedy continuations were identical ([details](two-pass.md)). |
| Decode block selection | Without thread-block clusters, a decode window's top-k runs on a cooperative grid sized by the capacity: a query takes the fewest CTAs whose slices hold its blocks, and they total each radix pass's histogram in the verifier's scratch behind a per-query barrier. A query one CTA holds needs no barrier. | The selection rule and its integer counts are unchanged, so the cells are identical (`qsa_topk_parity`). Greedy continuations at 4K to 1M tokens of context were identical. |
| Greedy pick | Without thread-block clusters, the greedy argmax cuts each row into 4,096-logit blocks across the GPU. Each block's pick goes to the stream's scratch, and the row's last block to finish merges the picks. The verifier reserves the scratch before it captures a window. | The pick depends on the row alone: the lowest index of the largest value above -inf, or 0 when there is none, so the token is unchanged. `sampler_parity --greedy` matches the one-block argmax and a serial host scan on 525 rows, including ties across blocks, NaN, -0 against +0, and rows of only NaN or only -inf. Greedy output on both models (plain and MTP decode, and DMTP on Qwen4-35B-A3B) was identical. |
| Dense tensor-core projections and QSA middle | Local async-copy staging and supported integer MMA instructions | Must compare scale application and reduction order to the reference and test token-width invariance. |
| Fused hyper-connection read | Each up-projection block covers 32 columns across four streams. The warps share one split of each FP32 activation into FP16 high and residual parts. The two tensor-core accumulation chains keep their order. Expert selection uses the saved logit tag so the last block to leave the work queue can reset its counters while selection runs. | On the RTX 4090 at 450 W, `hc_fused_parity` matched the previous fused read in all 96 output hashes across both shapes and widths 1–8. Each shape also passed 4,096 queued reads mixing routed and unrouted windows. Against the double-precision up projection and mix, maximum absolute error divided by peak reference magnitude was 1.45e-7 for Flash-Next and 8.90e-8 for Qwen4-35B-A3B. The unfused read uses a different reduction order. |
| [Q4_K routed expert down projection](q4-down.md) | For 512 inputs, a block stages up to four Q8_1 vectors for group bounds of 2–4 and eight for larger bounds. The wide path reuses the decoded weights and keeps the same dot products and reduction order. | On the RTX 4090 at 450 W, widths 1–9 matched bit for bit. Qwen4 UD-IQ4_XS with all 10,240 experts on the GPU reproduced 768 greedy tokens each with DFlash2 and DMTP. |
| BF16 multi-token hyper-connection read | Normalization writes the pending residual and saves the normalized FP32 values. The staged down projection processes two tokens per block. Each up-projection warp handles one column across all four streams, rounding each product before summing in stream order. | On the RTX 4090 at 450 W, `dflash2_parity` tested BF16 matrices at both model widths for windows of 1–8 tokens, with and without a pending residual. All outputs matched the single-token reads bit for bit. |
| [GDN QKV and Z pair](gdn-pair.md) | Full tiles with matching formats specialize Q5_K at 2,048 inputs and Q6_K or Q8_0 at 2,560. Q5_K reuses exact integer activation sums across tiles. | On the RTX 4090 at 450 W, all three matched the generic pair bit for bit. The previous build and new kernels had identical output hashes and CPU reference errors. |
| [Fused GDN recurrence and norm](gdn-recurrence.md) | Four column groups in one block, with local shared-memory exchange instead of distributed shared memory. A window of several tokens, or one token whose heads' blocks fit in one wave, gives each column group its own block: the raw output goes through global memory, and the head's last block to finish applies the norm. | Each rank's arithmetic and the order of norm partials are intended to match the reference. `dec_gdn_parity` matches the per-stage kernels bit for bit in every mode, at both model shapes, for windows of 1 to 8 tokens. The separate recurrence/norm path remains. |
| GDN state at one token | In a one-token verify window, the fused recurrence writes each head's updated state over the old one, and the commit then writes only the convolution history. This applies to a verifier on one GPU without paired windows, also for a request running alone in a `--batch` slot. Windows shared by several slots and wider windows keep the state update in the commit. | The window's recurrence and the commit's replay apply the same operations in the same order, so the state is unchanged. `dec_gdn_parity` checks in every mode, at both model shapes, that the one-token window leaves the commit's state bit for bit and the convolution history untouched. `dec_commit_parity` checks that the commit, the finisher and the lazy layers leave a state the window wrote and still commit the convolution history. Greedy tokens and logit hashes on both models (plain and MTP decode, and DMTP and DFlash2 on Qwen4-35B-A3B) were identical. |
| Persistent GDN middle | Not part of the Ada implementation; projections, recurrence, and norm execute as separate kernels | Path selection and reduction order can differ from the upstream persistent path. Evaluate quality rather than assuming identity. |
| Staged GPU expert rows | Cooperative async copies and block barriers replace bulk-copy completion barriers | Weight bytes and row-dot arithmetic are intended to remain unchanged. Validate stage reuse, tail work items, and peer execution. |
| Grouped expert launches | Ordered stream launches replace dependent launches. Where gate and up rows share a format and a lane takes at most four of a row's dot-product calls (2,048-value rows in most formats; 2,560-value IQ4_XS and IQ1_M rows), one kernel computes 32 hidden units' gate and up rows, their SwiGLU products and the q8_1 block, without the gate and up rows going through memory or a separate SwiGLU launch. A down row of 32 dot-product calls (a 512-value row in most formats) takes the eight-lanes-a-row kernel when a group can hold several entries; groups of one keep a warp a row. Where a lane takes at most one call of such a row (outside 640-value rows), that kernel reads its group's words before the group count and stages the entry's q8_1 blocks in shared memory once for its block. | The existing fused SwiGLU/q8_1 arithmetic remains: each row dot keeps its call order and warp sum, and the product is rounded on its own. `native_grouped_parity` matches the unfused launches bit for bit for every such format at 2,048 × 512 and for IQ4_XS and IQ1_M at 2,560 × 640, including groups of more than eight entries. The eight-lanes-a-row down kernel matches the warp-a-row kernel bit for bit, at 512 values as at 2,304. With groups of one, the staged warp-a-row kernel matches the v1 launches bit for bit for 13 down formats at 256 and 512 values. Validate ordering and exact output. |
| Scalar CPU quantizers and activation parity references | Host compilation disables multiply-add contraction | Q8_K rounds its product to fp32 before integer rounding, matching explicit-rounding SIMD and GPU kernels. This can change scalar quantization compared with a compiler-contracted build; validate exact ties and tiny activations. |
| CPU Q5_0 × Q8_0 expert down projection | F16C converts the weight and activation scales together. Their FP32 product, the fused multiply-adds, and the final reduction retain their order. | At 640 inputs and 2,560 outputs, `iq_avx2_test` matches the original kernel's frozen hash across windows of 1–8 tokens. Maximum absolute error against a dequantized double-precision dot product was 3.11 × 10⁻⁶. The UD-IQ4_XS pack produced identical greedy output across 900 tokens on three fixtures with 6,411 expert slots pinned. |
| GPU Q5_0 expert down projection | Integer multiplication spreads four packed high bits into their respective weight bytes before the existing dot product. | Grouped output matched the per-entry CUDA kernel bit for bit at 640 inputs and 2,560 outputs. |
| CPU expert activations | Once a layer's batch starts, the pool's threads quantize its token activations, one token per thread. Gate/up tasks wait behind a release/acquire gate and prefetch their rows meanwhile. | The quantizers, inputs and outputs are unchanged; only the thread differs. With the pool quantizing, `pool_native_test` matches single-thread output bit for bit for 1–130 experts. With placement pinned, UD-IQ4_XS produced identical greedy output across 900 tokens on three fixtures. |
| Decode L2 prefetch order | While a combine waits for the CPU tier, the lazy prefetch reads the next layer's hyper-connection read matrices into L2 first: the attention read's 8-bit copies, the FFN read's, the router and the shared expert's gate row. The mixer's weights follow in the order it reads them, including a GDN layer's recurrence weights. | Prefetch order only; kernels, inputs and reduction order are unchanged. With placement pinned, UD-IQ4_XS produced identical greedy output across 900 tokens on three fixtures. |
| Layer 1's PLE projections | With the n-gram table locked in RAM (`--ple-io ram`), a Q8_0 key also takes the side branch, whose rows the host gathers as the window starts. The branch forks when layer 0's experts start, and layer 0's lazy prefetch follows it. | Scheduling only; kernels, inputs and reduction order are unchanged. With placement pinned and `--ple-io ram`, UD-IQ4_XS produced identical greedy output across 900 tokens on three fixtures. |
| CPU pool L3 shares and warm-up | On a processor with several L3 caches visible to Windows or Linux, each pinned pool worker runs on one core. A native batch splits every expert's rows into one share per cache, and that cache's threads claim the share first. Between layers, each cache's threads read their own rows of the three likeliest next-layer experts. The reads start once the GPU has had time to read the layer's CPU rows and stop when the next layer's ring arrives. | Only the split of rows across threads changes; each row's dot product and reduction order are unchanged. On both pools, `pool_native_test` matches single-thread output bit for bit for 1–130 experts. With placement pinned and `--ple-io ram`, UD-IQ4_XS produced identical greedy output across 900 tokens on three fixtures. |
| Weight prefetch | Per-cache-line prefetch replaces bulk prefetch | No model arithmetic changes intended. Profile independently; no speed claim is made. |
| Native GR RMSNorm weight prefetch | Loads gamma values before the original input reduction for supported row widths, then uses them in the output pass; the input accumulation loop is unchanged | `native_gr_norm_parity` matches the previous kernel bitwise and compares against a double-precision CPU reference. Development A/B at 450 W: 2560 columns, baseline→prefetch 2.769→2.493 µs; 4096 columns, 2.615→2.683 µs. Results vary by width; no end-to-end speed claim. Technique follows NInfer Apache-2.0 commit `9954867a`; no source was copied. |
| Native MMQ expert gather and output map | Streamed MMQ groups gather staged weights together. Row destinations follow expert bounds. An address table lets exact-width products read compatible resident weights and [short-chunk staging slots](../benchmarks/selective-prefill.md#short-mmq-chunks) in place | Weight bytes and MMQ arithmetic are unchanged. Grouped/per-expert parity passed; gathered, partly in-place and all in-place products are bitwise equal, with zero memcheck errors (`prefill_mmq_in_place_test`); IQ4_XS focused memcheck and racecheck reported zero errors and hazards. A deployed-pack memcheck completed a 511-token prefill and reached verify capture, then timed out without a sanitizer summary; it is incomplete. |
| Generic shared expert gate/up MMVQ pair | One launch handles two same-format Q8_0 or Q6_K projections over the same Q8_1 inputs; each output uses the existing exact-layout MMVQ row and reduction code | CPU reference and focused GPU parity pass; final-binary deployed-pack greedy check passed 900 tokens across 3 requests. Pair eligibility is restricted to 2–8 columns, exact multi-column mode, and a shared stream; other calls keep the prior launches. One matched development A/B at 450 W used the deployed IQ4_XS pack, profile `c31d790a…`, 7,461 resident slots, CPU share 0.60, PCIe share 0.55, context 262144, int8 KV, spec 4, chunk 32768, seed 1: 4096-token prefill 2777.34→2775.68 ms; decode conversion 152.396→153.537 ms, struct 232.277→234.923 ms, prose 152.182→152.530 ms; struct verify window 17.197→17.003 ms and verify 14.096→13.905 ms (58.15→58.81 tokens/s). This is one development pair with mixed small changes; it does not establish a general speedup. Full-model memcheck is incomplete. BF16 quality comparison is pending because a usable BF16 reference run was unavailable. |
| [Shared expert gate and up projections](shared-gate-up.md) | Two rows per block in exact mode for Q8_0 at five to eight tokens and Q6_K at two to eight tokens | Paired outputs match independent launches and single-column calls bit for bit. |
| [Shared expert Q8_0 down projection](shared-down.md) | One warp per row for 512 → 2,048 and 640 → 2,560 with one to eight tokens in exact mode | The FP32 sum order and output bits match the generic kernel. |
| Q8_0 output projection | [Qwen4](dense-output.md) uses a fixed 4,096 → 2,048 tile and separate partial sums when all blocks fit in one wave. [Flash-Next](flash-output.md) streams aligned 6,144 → 2,560 weights through three slots. | Both keep the FP32 reduction order and output bits for one to eight tokens. |
| Qwen4 host-planned expert copies | In single-request decode, 16 CUDA blocks copy staged experts over PCIe on the idle ring stream while the main stream computes resident experts. Before the streams split, one CUDA block waits for both host signals and copies the plan. It prepares staging addresses separately so the copy still has the source addresses. The main stream waits for the copy before using the staged weights and for the CPU before combining rows. Batch and layer profiling use serial copies. | Expert selection, CPU/PCIe split and arithmetic are unchanged for a given verification window. Timing can affect adaptive window lengths. |
| Qwen4 host-planned expert merge | In single-request decode the top-8 reduction reads resident and staged rows from the GPU and the remaining rows from mapped host memory. It retains the GPU rows’ addition to positive zero, the rounded first product, the ordered FP32 FMA chain and the separately rounded shared gate product. | Bitwise parity with separate copy, addition and reduction for widths 1–8. On an RTX 4090 at 450 W the first 12 BF16 reference chunks at cyclic widths 1, 3 and 8 matched all 3,060 baseline score rows with 4,900 expert slots and swaps disabled. |
| Decode CPU/PCIe miss split (`--exp pcie_balance=1`) | The single-GPU host planner measures pool time per distinct CPU expert in each layer. Tokens sharing an expert count as one job. Empty windows do not affect the rate. Use `--exp pcie_balance=0` to skip fitting. | Moving work between CPU and GPU changes rounding. On Qwen4 UD-IQ4_XS with 4,900 slots and swaps off (Ryzen 9 3950X, RTX 4090 at 450 W, INT8 KV, RAM PLE, 100 Wiki chunks, T=3), the development replay rose from 154.7 to 166.3 tokens/s. Perplexity went from 7.5833 to 7.5916, mean KL from 0.06375 to 0.06304 and BF16 top-1 agreement from 90.05% to 89.99%. The two runs chose different top tokens on 1,289 of 25,500 rows. With the device-planned MoE tail the server instead measures CPU and link rates at start, and windows of more than one row send a share of a layer's misses to the GPU where that should save at least a fifth of the CPU's time. `dec_moe_parity` checks the share against the same experts in VRAM, bit for bit. |
| Shared initial PCIe split (default `--exp pcie_balance=2`) | Before the per-layer adjustments above, the single-GPU host planner makes one estimate across layers with matching gate, up and down formats, dimensions, expert size and activation limit. It sums pool time and distinct expert jobs across at least 48 nonempty layer batches and 300 jobs. Each layer keeps its own samples for later adjustments. | Timing can change the split and the generated tokens. On a Ryzen 9 3950X and RTX 4090 at 450 W, a Qwen4 UD-IQ4_XS structured prompt as the first request (4,900 slots, swaps off, INT8 KV, RAM PLE, no drafting) rose from 105.8 tokens/s in mode 1 to 109.5 in mode 2 over two runs per mode. The 384 output tokens matched in all four runs. In a separate 100-chunk replay with the settings above, fixed share versus the new default gave 160.8 vs 163.6 decode tokens/s, perplexity 7.5833 vs 7.5876, mean KL 0.06375 vs 0.06396 and BF16 top-1 agreement 90.05% vs 89.89%. |
| Flash-Next adaptive prompt ranking (`--exp prompt_seed=1`, off by default) | When the prompt and recent expert usage have cosine similarity below one third, up to 320 nonresident experts receive prompt counts instead of 32. This can change placement, rounding and generated tokens. | Development A/B on RTX 4090 at 450 W, UD-IQ4_XS, native MTP, INT8 KV, RAM PLE, 160 adaptive swaps. Two matched pairs per suite gave 118.69 to 122.58 tokens/s with repeated prompts and 121.07 to 123.57 with related prompts. In a separate T=3 text check, ten consecutive WikiText chunks followed by ten interleaved with other tasks gave perplexity 2.26254 to 2.26414. Top tokens differed on 77 of 5,100 rows. No Flash-Next BF16 reference was available. |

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

### CPU IQ4_XS gate and up projections

The AVX2 row kernel expands the eight signed six-bit scales of each 256-weight block together. A single codebook lookup handles the low and high nibbles in opposite 128-bit lanes. The signed weights supply the activation signs directly. This IQ4_XS loop leaves prefetching to the hardware and the worker pool. Integer products, FP32 accumulation order and the stored weight format stay unchanged.

`iq_avx2_test --bench` includes IQ4_XS (type 23). The test checks all 64 scale codes in each sub-block, compares against a double-precision reference and checks the frozen output hashes for one to eight tokens.

### CPU pool L3 shares

The warm-up considers CPU experts among each token's predicted top k. It ranks each expert by its largest margin above the kth score on any token, plus a correction for that layer and expert. Each completed prediction decays the correction by 15/16, subtracts 1/8 for a candidate and adds 1/4 for actual CPU use, counting each expert once per window. Corrections stay within ±1 and reset if the position repeats, rewinds or skips past the previous window. This affects prefetch only. The target router never reads the corrections.

On the RTX 4090 at 450 W and Ryzen 9 3950X, a replay of Flash-Next UD-IQ4_XS MTP traces at 131,072 and 261,632 tokens (INT8 KV, `--ple-io ram`) contained 14,817 predictions with CPU candidates. The first choice was used 9,282 times, up from 8,224. This counts a correct prediction even when the next layer interrupts the read.

The AVX2 warm-up predictor packs activations and scales once per worker and reuses them across its router rows. Interleaving pairs from the two halves of a block preserves the FP32 accumulation order with byte dot products. Each L3 share starts a fresh 32 KiB chunk at each expert boundary so a short last chunk cannot skip the start of the next expert. The GPU still determines the actual routes.

On a Ryzen 9 3950X and RTX 4090 at 450 W, an interleaved Flash-Next UD-IQ4_XS run with INT8 KV and `--ple-io ram` compared the two predictors. For eight-token windows the time from arming the warm-up to selecting experts fell from 92.2 to 65.1 µs (weighted mean of medians for completed predictions matched by layer, window width and CPU expert count). `cpu_warm_test` checks the scores bit for bit against a scalar reference at both model widths for 1–8 tokens.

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
Linux reads the L3 layout from sysfs and uses only CPUs in the thread's affinity mask. With one visible cache or unavailable cache topology, the pool uses ordinary worker scheduling and warm-up. The performance results above are from Windows.

### Refit the PCIe share when the expert cache changes

`--exp pcie_refit=1` opts the single-GPU host planner into recalibration. With all experts in VRAM, the 2,000-window timeout stays idle. The first eviction starts fitting. A cumulative change in either direction of at least 1/16 of all expert slots since the last restart clears samples and restarts from the link estimate. Returning to full capacity clears the fit. The default (`pcie_refit=0`) fits once at startup. `pcie_balance=0` disables both paths.

Windows development A/B on a Ryzen 9 3950X and an RTX 4090 at **450 W**, Qwen4-35B-A3B UD-IQ4_XS, INT8 KV, 16 workers, RAM PLE, full expert mirror, adaptive swaps and no CPU prefetch. In one session per setting growing from 256K to 1M, DFlash2 decode at 512K, 768K and 1M changed by +3.35%, +1.40% and +3.32%. Plain decode changed by +0.92%, −0.66% and +1.77%. At 1M the mean final target fell from 55% to about 31%. Draft acceptance and placement varied.

Changing CPU/GPU assignments can change rounding and generated tokens. A separate BF16 replay on the same 450 W setup used 100 WikiText chunks at T=3, swaps off and 10,240 → 6,616 → 4,726 → 6,616 → 10,240 slots. Over 25,500 positions, enabling refits changed perplexity from 7.5903 to 7.5904, mean KL from 0.06381 to 0.06393 and BF16 top-1 agreement from 89.96% to 89.97%. The two settings chose different top tokens at 930 positions. Scored throughput fell 5.86%, including slowdowns during both fully resident controls.

### CPU prefetch after expert eviction

`--exp host_cpu_warm=1` enables prefetch for single-GPU decode when all experts fit at startup and KV growth later displaces some. It requires native experts and multiple L3 cache groups. The first such window builds a CPU copy of the router for prediction. On a layer with a VRAM miss, the host saves a private Q8_1 copy of the activations before releasing the GPU. Idle workers predict up to two next-layer experts and read their own rows from resident RAM until the next layer arrives. The predictor never selects the actual routes. Automatic PCIe balancing can still respond to the changed CPU timings.

A Windows development A/B on a Ryzen 9 3950X and RTX 4090 at **450 W** used Qwen4-35B-A3B UD-IQ4_XS, INT8 KV, DFlash2 (spec 8), 16 workers, a full expert mirror and `--ple-io ram`. Two prompts reused 1,023,483 tokens and added 8,192 each. With expert placement, PCIe share (90/256) and the draft confidence policy fixed for the comparison, decode averaged 166.5 tok/s off and 174.5 tok/s on. All 2,048 greedy tokens per setting matched across eight paired requests.

With automatic PCIe balancing, adaptive draft lengths and up to 160 expert swaps per round on the same 450 W setup, 32 interleaved requests averaged 246.8 tok/s off and 243.7 tok/s on. CPU expert time fell from 2.28 to 2.06 ms/window, but the two prompts disagreed on overall speed. Separate release sessions averaged 248.8 and 232.3 tok/s respectively. Greedy outputs varied even across baseline repetitions with adaptive policies. Prefetch remains off by default.

### Fused prompt experts with Q5_0 down

UD-IQ4_XS has 33 layers with Q5_0 down rows. On MMQ, such a layer's streamed chunk adds a host sync for the grouping, a gather into 16-expert group buffers and q8_1 of every routed slot.
`prefill_fused_iq_test` covers one layer at 16,384 tokens with 512 experts in VRAM. Development measurements on an RTX 4090 at **450 W** include grouping and quantization.

- IQ3_XXS / Q5_0: 16.5 ms on MMQ, 8.4 ms fused on v2.
- IQ4_XS / Q5_0 took 8.18 ms with the scale product rounded first and 7.66 ms with the weighted dot rounded first, both on v2.

With Q5_0 or IQ4_NL down, aligned Flash-Next IQ4_XS gate/up rounds the weight scale times the integer dot, then applies the activation scale in an FP32 FMA. Unaligned batches still round the product of both scales first. Qwen4 is unchanged. In the [100-chunk BF16 comparison](../benchmarks/expert-prefetch.md#bf16-gate) forcing fused prefill, PPL went from 3.22615 to 3.22785, mean KL from 0.081429 to 0.081724 and top-1 agreement from 90.439% to 90.345%.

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

The two-pass scorer, its validation and its measurements: [two-pass.md](two-pass.md).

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
- **K/V streaming** (`kv_stream`, `--kv-resident`). The same bytes from VRAM or RAM, in solo and batch windows;
  `kv_stream_parity` passes on sm_89, also while the pool grows, shrinks or holds the whole K/V. `prompt_split_state_test` covers RAM shared by `--kv-ram-mib`.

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
their power limit and configuration, are in [long-context prefill and decode](../benchmarks/long-context.md). Qwen4-35B-A3B has its
decode-path score against BF16 ([precision](qwen4-35b-a3b.md#quality)); its prefill and long-context checks are open.
