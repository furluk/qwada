# basalt-probe

[简体中文](zh/probe.md)

`bin/basalt-probe` starts the engine as a child process (`--serve`, like `basalt-bench`), asks it for the machine's
rates, measures cold decode speed on the three standard fixtures and prints a short report with suggested values. It is
manual: it prints and saves nothing (a `--expert-profile-save` file is compared, never written). It is a separate
program, not a subcommand of `basalt`.

```
basalt-probe --model PACK.basalt -- ENGINE FLAGS...
```

| Option | Meaning |
|---|---|
| `--model FILE` | the model file |
| `--engine BIN`, `--fixtures DIR`, `--logs DIR` | as for `basalt-bench` |
| `--gpu A,B` or `auto` | the cards, as for the server; default GPU 0 |
| `-- ARGS` | engine flags, as for `basalt-bench`; the report prints the flags it used. `--expert-profile-save FILE` is compared, never written |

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
`PROBE set workers=K share=F draft=F` sets the pool's worker count, the prompt CPU share and the draft threshold's scale;
`PROBE adapt [every=N] [swaps=N] [decay=F] [profile=FILE]` resets the tiers and sets the adaptive settings for the next request.
