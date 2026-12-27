# Diagnostics and measurement flags

[简体中文](../zh/configuration/diagnostics.md)

Flags for measuring, debugging and testing the engine. All are off by default and are not settings.
Binary: **CLI** = `bin/qwada` one-shot (`--tokens IDS`), **serve** = `--serve` engine, **bench** = `qwada-bench`.

## One-shot generation

| Flag | Binary | Default | What it does |
|---|---|---|---|
| `--tokens`, `--tokens-file` | CLI | required | The prompt as token ids. |
| `--max-new` | CLI | 16 | Tokens to generate. |
| `--greedy` | CLI | on | Argmax decoding. |
| `--seed` | CLI | | Sample with this seed under `--top-k` 20, `--top-p` 0.95, `--temperature` 1.0. |
| `--stop-eos` | CLI | off | Stop at an end-of-turn token. |
| `--eos-ids` | engine | `248044,248046` | The end-of-turn tokens. |
| `--gpu-plan` | engine | | Print the `--gpu` choice as JSON and exit. |

## Timing and profiles

| Flag | Binary | What it does |
|---|---|---|
| `--stats` | CLI | Per-token wall time, host phases and the pool's breakdown. |
| `--no-pool` | CLI | Skip the CPU expert pool: the GPU-only floor. |
| `--no-capture` | CLI | Run layers directly, not as graphs. Needs `--no-pool`. |
| `--stage-timing` | CLI | Per-stage shares by kernel count. Needs `--no-capture`. |
| `--graph-only` | CLI | Time the per-layer `pre` graphs only. |
| `--gpu-only-full` | CLI | Replay every graph and the head, no pool: the per-token GPU floor. Not with a layer split. |
| `--gpu-stages` | CLI | Time each layer's three graphs, print, exit. Not with a layer split. |
| `--profile` | serve | GPU stage times per request. Not for A/B timing. |
| `--wait-stats` | serve | Host wait times in the decode loop. |
| `--decode-timing` | serve | Two lines per request: where decode time went, and the CPU pool's batches (per thread its first claim, gate/up and down time, waits and idle time after its last part; the stops of the work between layers). |
| `--draft-log FILE` | serve | One line per verify window (width, accepted, time). |

## Dumps and speculation tests

| Flag | Binary | What it does |
|---|---|---|
| `--dump-residual`, `--dump-mixed`, `--dump-final-r` | CLI | Write residual or head inputs as f32, for bisecting. |
| `--dump-routing` | CLI | Routed expert ids and weights per layer and position. |
| `--spec-oracle FILE` | CLI | With `--spec N` on a pack without a drafter: draft from an expected continuation. The verify exactness test. |
| `--prefill-until P` | CLI | Batch the first P prompt positions; run the rest teacher-forced. |
| `--spec-corrupt N` | CLI | Replace every Nth draft with a wrong token, to test rejection. |
| `--force-zero-doorbell` | serve | Scheduling test on a card that cannot hold every expert. The output is wrong by design. |

## Experts and n-gram table

In `direct` mode, the per-layer n-gram (PLE) table stays on disk and the engine reads rows as needed. It reads from the model file unless
`--ple-gguf` names another GGUF that carries it, and either file may hold the table alone or among other tensors. Rows
use the file's stored format (`IQ4_NL`, `Q5_0`, `Q8_0`, or `BF16`). The byte count depends on both the format and the model's row width.

| Flag | Binary | Value, default | What it does |
| --- | --- | --- | --- |
| `--ple-gguf` | engine | path, the model file | Read the table from this GGUF instead of the model file. |
| `--ple-io` | engine | `direct`, `ram`; `direct` | `direct` reads rows on demand and uses the bounded row cache. Linux uses unbuffered reads. Windows prefetches the pages in batches through the file cache. `ram` preloads the table into RAM at startup. |
| `--ple-row-cache` | engine | rows, 1048576 | A bounded cache of fetched rows, one row's bytes each; `0` turns it off. |
| `--ple-inflight` | engine | 1..1024, 1024 | Outstanding reads. |
| `--ple-delay-us` | engine | microseconds, 0 | Fault injection: each row read completes no earlier than this. |

## Quality gate and bench

| Flag or key | Binary | Default | What it does |
|---|---|---|---|
| `--quality` | bench | 20 chunks | Run the PPL/KLD/top-1 gate through decode. [method](../precision/quality.md) |
| `--kld-base FILE` | bench | | The llama.cpp KL-divergence base, or a [reference of conversations](../precision/quality.md#against-whole-conversations). |
| `--quality-t N` | bench | 3 | Tokens per verify window in the gate. |
| `--ppl-base`, `--ppl-out` | serve | | Base file for `ppl=` requests, and where they write rows. |
| `ppl=K`, `ppl_t=T` | request keys | | Score chunk K; window width T. |

The request keys go on a `GEN` line of the engine's stdin protocol, before the token ids.

| Bench flag | Default | What it does |
|---|---|---|
| `-t conv,struct,prose` | all three if neither `-t` nor `-p` is given | Decode fixtures, run in that order. |
| `-p DEPTHS` | `16384` if neither `-t` nor `-p` is given | Prefill depths, e.g. `32k`. Supplying only `-p` runs prefill alone. Supplying only `-t` runs decode alone. |
| `-r N` | 1 | Repetitions; above 1 the table shows mean and deviation. |
| `--seed N` | | Seed every decode request. |
| `--set "FLAG VALUE"` | | Replace or add engine arguments (repeatable). |
| `--engine PATH`, `--fixtures DIR` | built engine, `data/bench` | Binary and fixtures. |
| `-o md` or `json` | md | Output format. |
| `--power-label W` | read from the GPU | The power limit to print. |
| `--logs DIR`, `--no-windows`, `--print-command` | | Logs, window stats, command printing. |
| `--hardware` | | Measure CPU, RAM and each GPU's link, then exit. |
| `--community`, `--submitter NAME`, `--community-file PATH` | | The community preset and its row, which names the model ([community runs](../community.md)). |

`qwada-device`, a helper in the build directory, takes `--list-devices` (every GPU the runtime sees and whether this
build runs on it), `--link-rates` (one `pcie_h2d BUS_ID GB_PER_S` line per GPU, which `--hardware` reads) and
`--selftest`; with no flag it prints the main GPU and the memory plan.

## Experiment keys (`--exp`)

`--exp NAME=VALUE[,...]` sets experiment switches. They carry no stability promise and go away with their experiment.

- `concur9_logit_hash=1`: print a hash of each accepted row's head logits on stderr.
- `concur5_digest=1`: batch slots print a state digest per window.
- `spec_log=1`: with `--draft-log`, also write each row's target distribution.
- `host_ev=1`: print GPU time per window's verify, commit and draft, and the idle gap.
