# qwada-probe

[简体中文](zh/probe.md)

`bin/qwada-probe` starts the engine as a child process (`--serve`, like `qwada-bench`), asks it for the machine's
rates, measures cold decode speed on the three standard fixtures and prints a short report with suggested values.
It compares an existing `--expert-profile-save` file without rewriting it. Use `--logs DIR` to keep the engine log.

```
qwada-probe --model PACK.basalt -- ENGINE FLAGS...
```

| Option | Meaning |
|---|---|
| `--model FILE` | the model file |
| `--engine BIN`, `--fixtures DIR`, `--logs DIR` | as for `qwada-bench` |
| `--gpu A,B` or `auto` | the cards, as for the server; default GPU 0 |
| `-- ARGS` | engine flags, as for `qwada-bench`; the report prints the flags it used. `--expert-profile-save FILE` is compared, never written |

## Tune a serving config

[Setup](setup.md) can run the tuner for you and write its picks into your config file. To run it yourself:

Build the current engine and run the tuner from the source checkout with
the server's Python environment. Unload the serving model first so the
benchmark has the GPU to itself. Add `--dry-run` to check the configured
models and fixtures without loading weights or writing the output.

```sh
python tools/tune.py --config example_tuned_qwada_config.json --ple-io ram --output local.tuned.json
```

The tool loads models one at a time. It needs a single GPU, the CPU pool and at least 6,208 context
tokens. With `parallel`, the trials send one request at a time. It preserves exclusive CUDA, the
expert mirror and KV format. Trials disable prompt and conversation caching,
use temporary cache storage and suppress profile saves. `--ple-io ram` applies
only to the trials. Use the same override when serving the tuned file.

| Option | Effect |
|---|---|
| `--model ALIAS` | Tune just this configured entry. |
| `--engine BIN` | Select a build with the current probe commands. |
| `--stages cpu hybrid short draft adapt vram` | Run all stages (default). List a subset for a shorter run. |
| `--drafter PATH` | Also compare a local DFlash2 or DMTP drafter. Requires one alias and the draft stage. Repeat for more candidates. |
| `--reserve-mib N` | Compare a specific reserve instead of the automatic VRAM candidate. |
| `--output FILE` | New file beside the original, default `NAME.tuned.json`. Keeping the directory preserves relative paths. |

### Prefill

The CPU and hybrid sweeps pin placement by disabling adaptive swaps and
PCIe fitting. The CPU sweep warms up, measures a 2,048-token prompt with
the configured CPU share and worker count, then tries half and three
quarters of the active workers, CPU shares of 0, 0.25, 0.5, 0.75 and 1,
and the best combination. Live worker limits approximate a smaller pool.

Validation pairs use 1,024, 2,048, 4,096 and 6,144 token prompts and 64
greedy outputs. The faster setting must win three pairs, improve pooled
prefill throughput by at least 3% and lose at most 1% on decode. Worker-only
changes must preserve the greedy outputs.

The [Flash-Next hybrid sweep](benchmarks/hybrid-prefill.md) tests 6,144
through 8,192 rows in steps of 512. Each size has four pairs in alternating
order and 32 greedy outputs. The same speed criteria apply. Stop at the first
loss or unavailable layout. The selected maximum applies before borrowing
for a single eligible chunk. Larger reads keep their existing scratch plan.

### Short prompts

A new prompt part of up to `short-read` tokens is read through decode windows,
a longer one as a chunk. The `short` stage warms up, then times both ways up to
the first token, eight reads each, for lengths of 16 to 96 tokens. It leaves the
configured limit only where the other way is at least 3% faster.

### Mistral 5 Nano

The CPU computes experts only for decode there. The `cpu` stage therefore
compares half and three quarters of the workers by decode speed, with the rules
below. The `draft` and `vram` stages run as for the other models. The `hybrid`,
`short` and `adapt` stages have nothing to set.

### Decode and memory

Decode trials use the serving configuration's placement policy. With
adaptation enabled, each sequence starts from the original placement.
The live sweep runs conversation, prose and structured prompts with 96
greedy outputs each. It compares MTP threshold scales or DMTP confidence
thresholds for the configured drafter, and adaptive cadence, swaps and decay
when experts are outside VRAM. A live pick must win twice, including the
reverse order, by at least 3% on decode and improve total time.

Loading a different drafter or changing the reserve starts a fresh engine.
The draft stage considers plain decode, built-in MTP when available,
another block verification width and any supplied drafters. A shared
top-level block drafter prevents removing it from just one model.
Fresh sessions also check live picks. The comparison adds a 2,048-token
prompt, requires a 3% combined throughput gain, at least two thirds of
the pairs won and no more than 1% decode loss. A winner must repeat with
reversed session and fixture order.

The VRAM stage skips fixed expert counts. Low headroom favors a larger
reserve. Ample headroom can lower a positive reserve. A negative reserve
never becomes more aggressive. The tuner compares free memory, slot counts
and throughput. It discards sessions with reported migration to system
RAM, including a drop of at least 64 MiB of dedicated memory alongside
a shared-memory rise of at least half the drop. Where those counters are
unavailable, low headroom and sustained slowdowns are indirect warnings.
The tuner leaves driver settings alone.

### Several slots

With `parallel` above 1, the picks of all stages are compared with the
original settings once more, with every slot decoding at once. If they are
more than 3% slower there, the original settings stay.

The output is a candidate config. Review changed continuations and
[check quality](precision/quality.md#expert-placement-and-quality) before
deployment. These are short workloads. Retest at typical KV occupancy. A short run cannot prove that paging never occurs.

## What it does

1. Starts the engine and reads the rates with `PROBE rates` (GPU copy and link rates, host read rate, CPU expert time per worker count).
2. Runs `conv`, `struct` and `prose` once each, greedy, 400 tokens. These are **cold** speeds: the first request after load counts.
3. Measures its suggestions (below).

The token budget is part of "cold": the tiers keep adapting, so a longer request reads faster.

## Suggested values

Printed only when a value beats the built-in default by more than the measured noise:

- **`--pool-workers N`**: the fewest workers within 2% of the fastest measured CPU expert time.
- **`--adapt-every`, `--adapt-swaps`, `--adapt-decay`**: tried from the start placement (`PROBE adapt`) with a prose-then-struct switch.
  `64 / 256 / 0.7`, `1 / 160` and a small round (swaps 12 at the engine's own cadence and decay) are tested against the engine's own, which runs twice to set the noise band.
- **`--prefill-cpu-share F`**: 2048-token chunks, short enough for the share to apply (from 6,144 tokens every expert streams to
  the GPU), each ending in a fixture's assistant header as a chat does; share 0, 1 and the balance, two each at the balance and the
  engine's own. Printed only when at least 8% faster and faster chunk for chunk: a disturbance only ever slows a chunk.
- **`--draft-threshold-scale F`**: 1.0, 1.5 and 2.0 against the engine's own, which runs twice to set the noise band; each run
  decodes conv, struct and prose, from the start placement when the tiers adapt. Measured rather than derived from the RAM rate
  in the first line: the best value also depends on the GPU's time per layer and on how much of the pack is in RAM.
- **`--expert-profile-save FILE`**: suggested when a saved profile is faster beyond the band.

## Engine command: `PROBE rates`

With `--serve`, `PROBE rates` on stdin between requests answers in one to two seconds with `PROBE begin rates v1`, lines
`PROBE <section> key=value` (sections `wake`, `gpu`, `host`, `pack`, `link`, `gpu_mem`, `host_mem`, `cpu_expert`, `peer`, `copy`)
and `PROBE end ms=`. It first keeps each card copying until NVML reports its link at the full generation and its memory clock
near the maximum (at most 2 s): an idle card's slower link and memory would set the figures. It changes no engine state.
`PROBE set workers=K share=F draft=F short=N` sets the pool's worker count, the prompt CPU share, the draft threshold's scale and the
short-prompt limit (Mistral 5 Nano: `workers` and `draft`); `PROBE tune` answers with the live values, the free VRAM and the expert slots;
`PROBE adapt [every=N] [swaps=N] [decay=F] [profile=FILE]` resets the tiers and sets the adaptive settings for the next request.
