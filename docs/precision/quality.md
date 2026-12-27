# How quality is measured

[简体中文](../zh/precision/quality.md)

QwAda scores a model against a full-precision reference on the same text, through the decode path that generates tokens.
[Qwen3.8-Flash-Next](qwen38-flash-next.md) is scored this way.

## The gate

`qwada-bench --quality` runs the gate. `tools/ppl_gate.py` runs it offline against a built engine ([commands](#reproduce-the-reference)).

- **Text:** wikitext-2 in 512-token chunks. The first 256 tokens of each chunk are prefilled.
- **Scored rows:** 256 to 510, through the decode path in verify windows of `--quality-t` tokens (default 3). The window tokens are the
  reference text, so the drafter's output is not used.
- **Reference:** a llama.cpp KL-divergence base file (`--kl-divergence-base`).
- **KLD** is KL(base || test) over the full vocabulary, from the fp32 log-softmax, summed in double. Base terms at log-probability -16 or
  below are skipped, a tiny underestimate.
- **Reported:** PPL, mean KLD (the tables also give median and p99) and top-1 agreement.
- **Length:** 20 chunks for a quick check. A change to numerics needs 100.
- **Coverage:** the 256-token prefill halves run the MMQ prompt path. The gate does not reach the long-chunk prompt path or the split
  prompt across cards; those are measured separately ([Flash-Next prefill](qwen38-flash-next.md#prefill)).
- **Determinism:** two runs of one build match row for row, with the tiers pinned and PCIe fitting disabled (see [greedy identity](#greedy-identity)).

### Against whole conversations

`--kld-base` also takes a reference of conversations in safetensors, such as those of
[jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2). [Mistral 5 Nano](mistral5-nano.md) is scored this way.

```sh
qwada-bench --model PACK.basalt --quality 417 --quality-t 16 --kld-base ref_assistant.safetensors
```

- **Text:** `--quality N` takes N conversations spread evenly over the file. Each is prefilled up to its first assistant row. The context
  is sized for the longest one unless `--max-context` is given after `--`.
- **Scored rows:** those of tokens the assistant wrote. The rest of the conversation is decoded but not scored.
- **KLD** covers the tokens the reference stored for the row, and all others as one.
- **PPL** covers the rows whose next token is among the stored ones.

The errors of the KLD, the top-1 agreement and ln(PPL / base) come from drawing whole chunks or conversations again, 2,000 times.

## The BF16 reference

Every score is against the original model in BF16:

| Model | Base | Base PPL |
| --- | --- | --- |
| Qwen3.8-Flash-Next | unsloth's BF16 GGUF through `llama-perplexity` (llama.cpp commit 436f6f89e), 100 chunks of 512, `-b 8192 -ub 8192` | 3.2749 (3.2733 on the scored rows) |
| Qwen4-35B-A3B | unsloth's BF16 GGUF through `llama-perplexity` (llama.cpp commit 0a06981), 100 chunks of 512, `-b 8192 -ub 8192` | 7.5364 (7.5257 on the scored rows) |

The official Flash-Next packs are scored against this base on their
[Hugging Face card](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt#quality). That gate is 100 chunks, T 3, int8 KV, resident
experts and tiers pinned.

A quantized base is not a reference. llama.cpp's Q8_0 GGUF adds its own rounding, so every pack reads 0.003 to 0.010 KLD higher against a
Q8_0 base than against BF16 (see [Flash-Next](qwen38-flash-next.md#summary)).

Numerics changes: report PPL, mean KLD and top-1 next to the previous build. Bitwise-neutral changes: show greedy identity.

## Expert placement and quality

GPU residency can change as the KV cache grows or the engine promotes experts.
An expert in RAM can also stream to the GPU for computation. CPU and GPU kernels
can round the same weights and inputs differently. Either can be closer to BF16
on a particular row. A changed greedy continuation alone says little about quality.

- For scheduling changes that preserve placement and arithmetic, pin the tiers
  and check greedy identity.
- When moving work between validated implementations, compare both placements
  against BF16 on paired inputs. Report PPL, KLD and top-1 agreement with the
  uncertainty of the differences. Check representative cache sizes and exercise
  the affected prompt lengths. Optimize throughput among placements with
  comparable quality. An inconclusive comparison cannot establish equivalence.
- For changes to quantization or arithmetic, run kernel parity and the full
  100-chunk gate. Test long prefill separately whenever its execution changes.

For a [different QKV reduction order](../benchmarks/gdn-reductions.md),
keep the expert placement fixed and check which kernel actually ran. Compare
both paths on the same continuation. A change in the model's preferred
token measures disagreement. Perplexity measures how well it predicts the
text, and KL divergence from BF16 measures how closely it follows the
reference distribution. Set an acceptable loss before testing equivalence.

The [config tuner](../probe.md#tune-a-serving-config) can extend hybrid
Flash-Next prefill for single chunks. It runs the existing CPU and grouped
GPU kernels on rows otherwise handled by the fused GPU path. It changes no
weight formats. See the [long-prompt comparison](../benchmarks/hybrid-prefill.md#placement-and-quality)
for the paired text scores. Expert placement and adaptive swaps can also
change rounding during decode. The tuner's greedy checks and timing thresholds
do not establish BF16 parity.

## Greedy identity

Pin the placement first, or experts moving between the CPU pool and the GPUs will round differently: `--adapt-swaps 0 --peer-adapt-swaps 0`,
a fixed `--expert-cache N`, and a fixed peer tier. Use `--exp pcie_balance=0` to disable timing-based adjustments to the PCIe share.

Forced-window identity (the same window width must give the same rows):

```sh
for width in 1 3 7; do
    python3 tools/ppl_gate.py --model PACK.basalt --engine-bin bin/qwada --base flashnext-bf16-base.kld \
        --chunks 20 --t "$width" --out "gate-t$width" --spec 8 --expert-cache N \
        --kv int8 --resident-experts --prefill auto --gpu 0 --exp pcie_balance=0
done
python3 tools/ppl_gate.py --diff gate-t1/rows.tsv gate-t7/rows.tsv
```

MTP on and off, token by token: one engine session per configuration over `--serve`:

```sh
spec=0  # repeat with spec=7
bin/qwada --serve --model MODEL.basalt --spec "$spec" --expert-cache N --prefill auto --kv int8 \
    --vram-reserve-mib 700 --resident-experts --gpu 0 --max-context 8192 \
    --adapt-swaps 0 --peer-adapt-swaps 0 --exp pcie_balance=0,concur9_logit_hash=1
```

After `READY`, `GEN 256 temperature=0 ID,ID,...` on stdin returns `T ID` lines and ends with `DONE`; `QUIT` ends the session. `LH` hash lines on stderr. Compare per position, matching rows by position.

### DFlash2 conversation restore

To isolate the drafter, restore the same target checkpoint, alternating draft restore off/on/on/off twice.
The control skips the draft upload. Compare greedy token IDs and target logit hashes at shared positions.
A development check on an RTX 4090 at 450 W used RAM n-grams, fixed expert placement and 96 output tokens
per request. All eight runs agreed on every output token and every shared hash for each prompt
(Qwen4 at 106,496 tokens and Flash-Next at 40,960). This checks resumed decode only.

Separately, after switching away and back through RAM, Flash-Next differed from fresh prefill on the
last two of 24 tokens in one case. The same difference occurred with draft restore disabled. All 144
tokens across that six-request sequence matched between the two builds.

### DMTP conversation restore

A development comparison on an RTX 4090 at 450 W used a 32,768-token Qwen4 text prompt, RAM n-grams and
fixed expert placement. After a warm-up, the same checkpoint was restored eight times, alternating native
MTP and restored DMTP in the order above. All 96 greedy output tokens and all 100 shared target logit
hashes agreed on every run. A separate RAM conversation switch at 40,989 tokens also matched all 24
output tokens and 28 target logit hashes before and after the switch.

### Expert mirror check

A development comparison on an RTX 4090 at 450 W used 20 WikiText-2 chunks, three-token verify windows,
INT8 KV, RAM n-grams and adaptive expert swaps. Each model scored 5,100 targets. The compact and full modes of
[`expert-mirror`](../configuration/index.md) produced identical score files under the following conditions.

- Qwen4 UD-IQ4_XS used 4,615 GPU expert slots and `--exp pcie_balance=0` to keep the CPU/GPU split fixed.
  PPL was 7.4568, mean KL divergence was 0.06250 and top-1 agreement with BF16 was 89.84%.
- Flash-Next UD-IQ4_XS used 7,587 GPU slots. Text PPL was 2.267426. Only the target log probabilities
  and top predictions were compared because the Flash-Next BF16 logits were unavailable.

With automatic PCIe balancing, measured bandwidth can change which device computes an expert.
The devices round differently, so greedy output can vary even when weight bytes match.

## Reproduce the reference

Flash-Next base (the model does not fit in RAM and VRAM, so the experts stream from disk):

```sh
llama-perplexity -m Qwen3.8-Flash-Next-BF16-00001-of-00008.gguf -f wikitext-2-raw/wiki.test.raw \
    --kl-divergence-base flashnext-bf16-base.kld -c 512 -b 8192 -ub 8192 --chunks 100 -ngl 99 --n-cpu-moe 99 -t 16
```

Score a pack against it with the same command and `-m PACK.gguf --kl-divergence` added.
