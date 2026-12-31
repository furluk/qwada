# Configuration reference

[简体中文](../zh/configuration/index.md)

Every setting: server options, engine flags, and the sampling fields. [Setup](../setup.md) writes a config file that fits the machine, and
the [web UI](../running.md#settings-in-the-web-ui) changes the common settings while the server runs. Effects on speed and precision: [running](../running.md),
[precision](../precision/index.md).

- [How settings are given](#how-settings-are-given) · [Automatic settings](#automatic-settings) · [Server](#server) · [Model and GPUs](#model-and-gpus)
- [Context and KV](#context-and-kv-cache) · [Expert cache](#expert-cache-and-memory) · [Prompt](#prompt-processing) · [Drafting](#drafting)
- [Slots](#parallel-slots) · [Conversation cache](#conversation-cache) · [Vision](#vision) · [Control vectors](#control-vectors)
- Pages: [models and the router](models.md), [sampling](sampling.md), [adaptive tier](adaptive.md), [video](video.md), [examples](examples.md), [diagnostics](diagnostics.md)

## How settings are given

```sh
bin/qwada serve --config qwada_config.json [--model NAME] [options]
bin/qwada serve MODEL.basalt [--python PY] [options]
```

- **Server options** (the Python server): model, address, port, slots, vision, logging. `--name value` on the command line.
- **Engine flags** (`bin/qwada --help`): context, KV, expert cache, prefill, speculation. Given like any flag; the server passes them
  on in order and asks the engine which it accepts.

A config file is one JSON object. `models` lists the models; `engine` applies to every model that takes it; `server` is shared:

```json
{ "version": 2, "models": [{ "model": "model.basalt", "kv": "int8" }],
  "engine": { "resident-experts": true }, "server": { "port": 8080 } }
```

- Where a setting goes in a config file: `server` is the `server` block, `entry` a model entry or the top-level `engine`,
  `engine` (an engine flag) the same places, `model entry` a model entry only.
- When a change takes effect in a running server: `server` settings after a restart, the sampling, idle and answer-length settings and
  `exclusive-cuda` at once, everything else after a reload of the model.
- The [web UI](../running.md#settings-in-the-web-ui) shows `parallel`, `max-context`, `vision-max-tokens`, `video-max-tokens`, `ple-io`, `dflash2`, `kv`,
  `kv-ram-mib`, `temperature`, `top-p`, `top-k`, `min-p`, the penalties, `max-tokens`, `reasoning-budget-tokens`, `thinking-loop-tokens`,
  `fit-max-tokens`, `gpu`, `idle-sleep`, `idle-unload`, `exclusive-cuda`, `conversation-cache-mib`, `conversation-cache-disk-mib`,
  `conversation-cache-slots`, `vram-reserve-mib`, `ram-reserve-mib`, `host`, `port`, `allowed-host`, `lazy` and the PermiVox settings. It
  keeps the others as the file has them.
- Keys are flag names without dashes. Switches are `true`. A repeatable option (`allowed-host`, `cors-origin`, `image-url-host`,
  `image-dir`) takes a list. `model` and `dflash2` paths are relative to the file.
- Both Qwen models use the `qwen4exp` engine options. Some settings depend on the pack, platform, or GPU layout. The engine checks its flags at startup. [Checks at start](models.md#checks-at-start)
- Command-line settings take precedence over the config file and defaults. With `--config`, `--model NAME` [selects the startup model](models.md) and `--alias` belongs in a model entry.
  A wrong block or an unknown name stops the start. `api-key` cannot be in a file.
- The defaults are the fastest settings that need no knowledge of the machine. The keys that change output or memory (8,192 context,
  fp16 KV) are kept for you to set.

## Automatic settings

When left out, the engine picks `peer-exclusive`, `resident` (`resident-budget-gib`), `pool-affinity` and `pool-workers`. A given value
always wins. It prints one `[server] auto` line, where `ram-experts` is the `resident` amount (the experts held in RAM, not the whole model):

| Setting | Rule |
| --- | --- |
| `peer-exclusive` | On only with a peer card, when the full expert set does not fit in free RAM but the set without the peer's share does |
| `resident` | Free RAM above the safety floor, capped at the experts the GPUs do not hold |
| `pool-affinity` | `auto` |
| `pool-workers` | physical cores minus the host thread; on hybrid CPUs, P-cores minus one plus half the E-cores |

## Server

Command line `--name`; the Where column says which config block takes it.

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `model` | model entry | path | required | The `.basalt` file: weights, tokenizer, chat template, drafter, vision projector and default sampling. |
| `alias` | model entry | string | name in the file | The model name the API reports. |
| `chat-template` | server | path | none | Render prompts with this Jinja file instead of the model's own chat template. |
| `host` | server | address | `127.0.0.1` | Listen address. `0.0.0.0` serves the network. Set `--api-key` to require API authentication. |
| `port` | server | integer | `8080` | TCP port. |
| `api-key` | command line | string | none | Require this key on `/v1/*` (`Authorization: Bearer` or `x-api-key`). Command line only. |
| `allowed-host` | server | string, repeatable | none | Also answer to this `Host` name; `"*"` turns the check off. |
| `cors-origin` | server | string, repeatable | none | Let web pages from this origin call `/v1/*`. |
| `fit-max-tokens` | entry | switch | off | Clamp `max_tokens` to the remaining context instead of a 400. |
| `max-tokens` | entry | integer | `0` (remaining context) | Default output token limit when a request omits `max_tokens`, `max_completion_tokens` or `max_output_tokens`. An explicit request value wins. |
| `open` | server | switch | off | Open the web page when ready. |
| `lazy` | server | switch | off | Load on the first request. A single-model server drops its vision sidecar and keeps dynamic vision available. A multi-model server starts the selected sidecar when it loads that model. |
| `idle-unload` | entry | seconds | off | Unload after this long idle. Frees VRAM for other programs. |
| `idle-sleep` | entry | seconds | off | Sleep after this long idle: VRAM freed (on Windows the expert cache's), RAM kept, wake in seconds. [running](../running.md#sleep---idle-sleep) |
| `min-free-vram-mib` | entry | integer | off | Load an unloaded model only when this much VRAM is free; else 503. |
| `grammar` | entry | switch (`--no-grammar`) | on | Hold tool calls and JSON formats (`json_object`, `json_schema`) to their schema inside the engine. Without it, other JSON formats are refused with 400. |
| `max-payload-mib` | server | MiB | `256` | Largest request body the server reads; a bigger one gets a 413. |
| `video-max-mib` | server | MiB | `8192` | Largest video read from a URL or an `image-dir`. [video](video.md#in-a-request) |
| `local-tool-review` | server | switch | off | Experimental [local tool review](tool-review.md) for Anthropic Messages. |
| `permivox-backend` | server | choice | auto | Select the reviewer by environment (`auto`), use local preferences (`embedded`) or use the stateless reviewer (`classic`). |
| `permivox-dashboard` | server | switch | off | Start or reuse the [desktop dashboard](tool-review.md#desktop-dashboard) with embedded review. |
| `debug` | server | switch | off | One log line per request, and the raw model text. |
| `request-lines` | server | switch | off | Echo the per-request summary on stdout. |
| `log-keep-months` | server | months or `0` | 6 | Delete engine logs set aside longer ago than this. 0 keeps all. The log in use always stays. [running](../running.md#the-console-log) |
| `temperature`, `top-p`, `top-k`, `min-p`, `presence-penalty`, `frequency-penalty`, `repetition-penalty`, `penalty-last-n`, `seed` | entry | number (`top-k`, `penalty-last-n`, `seed`: integer) | the model file's `sampling`, else the engine's | Default for a request that leaves the field out. See [sampling](sampling.md). |
| `reasoning-budget-tokens` | entry | integer | `0` | Thinking budget for requests that name none. A request's own value wins. |
| `thinking-loop-tokens` | entry | integer | `256` | End thinking when one token repeats this many times in a row; `0` turns it off. |
| `answer-room` | entry | switch (`--no-answer-room`) | on | Reserve room for closing the thinking and the answer (caps of 1,024 tokens or more). |
| `config` | command line | path | none | The config file. Command line only. |

## Model and GPUs

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `gpu` | entry, `qwada`, `qwada-bench`, `qwada-probe` | `"0"`, `"0,1"`, `"auto"` | GPU 0 alone | Cards, numbered as `nvidia-smi`. The first is the main card. `auto` takes every Ada (sm_89) or Ampere (sm_86) card and makes the fastest main. [GPUs](gpus.md) |
| `exclusive-cuda` | engine | switch | off | Windows only. CUDA programs that start while the engine runs do not see its GPUs (not those in WSL2 or containers): the NVIDIA driver's global "CUDA - GPUs" setting, set after the engine starts CUDA and put back when it ends ([running](../running.md#other-programs-on-the-gpu---exclusive-cuda)). |
| `peer-reserve-mib` | engine | MiB | 600 | VRAM the second card keeps free after its experts and prompt buffers. Raise it when the start says the peer's buffers do not fit. [GPUs](gpus.md#two-16-gb-cards) |

## Context and KV cache

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `max-context` | engine | tokens | 8192 | Longest context. Shared by `parallel` slots. The KV cache grows with it. |
| `kv` | engine | `fp16`, `int8`, `q4_0`, `k8v4` | `fp16` | KV storage. `int8` halves VRAM. `q4_0` is 4-bit after rotation; `k8v4` keeps K int8 and V 4-bit (816 bytes per cell against `int8`'s 1,056). Not with `kv-resident`. Any other value is refused. |
| `kv-resident` | engine | `auto`, cells (min 20,480) or `0` | 0 | Keep at most N cells of KV in VRAM and all of it in pinned RAM. With `parallel` and `kv` `int8`, every slot streams its own K/V this way. With elastic KV, a conversation holds only the VRAM its cells need, up to N. `auto` (elastic KV only) sizes N by itself: K/V beyond 20,480 cells per working conversation takes only VRAM the experts leave free, shared between the conversations. A short message in a conversation past that VRAM copies only the K/V its tokens read. On Mistral 5 Nano: a conversation's newest positions that stay in VRAM, any number ([Memory](../models/mistral5-nano.md#memory)). |
| `kv-ram-mib` | engine | MiB or `0` | 0 | With `kv-resident` `auto`: the pinned RAM all conversations share, taken at load. A conversation whose K/V fits in VRAM uses none; one the RAM has no room for stays whole in VRAM. When neither has room, a request waits for another to end. 0 pins the full context of every slot. 256K tokens of `int8` K/V take 3,168 MiB on Flash-Next, 1,312 MiB on Mistral 5 Nano. |
| `rope-scaling` | engine | `none`, `linear`, `yarn` | model's, else `none` | Extend past the trained length. Fixed for the run. |
| `rope-scale` | engine | number | model's, else 1 | Factor for `linear` and `yarn`. |
| `rope-freq-base`, `rope-freq-scale` | engine | number | 0 (model's own) | Raw RoPE values. Leave at 0 unless you know them. |
| `yarn-orig-ctx`, `yarn-ext-factor`, `yarn-attn-factor`, `yarn-beta-fast`, `yarn-beta-slow` | engine | number | 0 (262144), auto, 1, 32, 1 | YaRN parameters, as in llama.cpp. |

## Expert cache and memory

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `vram-reserve-mib` | engine | MiB: `0`, at least 256 (128 on Linux), or negative (Windows, one GPU) | 700 (lowered to 300 on a card with too few slots) | VRAM kept free on the main card beyond the engine's own allocations. `0` leaves no extra free VRAM; cache sizing still budgets allocations made after it. A negative value sizes the expert cache that many MiB past the free VRAM the driver reports ([running](../running.md)). On a full card, another program's allocation moves engine memory to system RAM until a restart. |
| `resident-experts` | engine | switch | on with a profile | Keep experts the GPU does not hold in page-locked RAM. Falls back to a file mapping when RAM is short. |
| `expert-mirror` | engine | mode | `compact` | `compact` uses the usual RAM tier. `full` requires a CUDA-pinned copy of every expert so GPU evictions need no copy back. `auto` tries `full` at load time and falls back to `compact` if the budget, placement or pinning prevents it. Both enable `resident-experts` and leave room for the configured conversation cache and RAM reserve when sizing the mirror. |
| `resident-budget-gib` | engine | GiB | auto | At most N GiB of experts in RAM, hottest first. |
| `mmap-experts` | engine | switch | off | Use a file mapping instead of the RAM copy. |
| `shared-expert-arena` | engine | file path | off | One shared file for the resident arena across processes (put it on `/dev/shm`). |
| `expert-profile` | engine | file | `data/profiles/<arch>-<layers>x<experts>.prof` | Which experts start in VRAM. |
| `expert-profile-save` | engine | file | off | Save the learned placement on exit and periodically; a start places from it. Needs the adaptive tier. |
| `expert-profile-save-every` | engine | minutes | 10 (`0` = on exit only) | Save period. |
| `resident-cpu-experts` | engine | switch | off (implied by `resident-experts`) | With `mmap-experts`: keep RAM-resident experts in ordinary RAM. |
| `vram-elastic` | engine | switch | off | Hold the expert cache in segments so `POST /v1/vram` can lend VRAM between requests. |
| `vram-segment-mib` | engine | MiB, at least 64 | 512 | Segment size for `vram-elastic`. |
| `expert-cache` | engine | `auto` or a count | `auto` | Expert blobs kept in VRAM. `auto` takes what fits after weights, session and reserve. |
| `ram-reserve-mib` | engine | MiB | 2048 | RAM left free for the rest of the system. The expert tiers take what is above it after the engine's own host buffers, and the serving RAM guard holds it. `0` keeps nothing and turns the guard off. [memory floors](../running.md#memory-floors) |
| `adapt-every` | engine | windows | 1 on a server, 4 with a layer split (`0` = off) | An adaptive round every N windows. [adaptive](adaptive.md) |
| `adapt-swaps` | engine | integer | 96 (`0` = off) | Most experts one round swaps into the main GPU. [adaptive](adaptive.md) |
| `peer-adapt-swaps` | engine | integer | `adapt-swaps` | Most experts one round swaps into the peer card. |
| `adapt-decay` | engine | number | 0.85 (0.7 with a layer split) | Factor applied to routing counts after each round. [adaptive](adaptive.md) |

## Prompt processing

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `prefill` | engine | `auto`, `auto:N` (N = 8192, 16384 or 32768), or tokens | `auto` | Prompt chunk size. |
| `prefill-cpu-share` | engine | 0 to 1 | 0.6 | Share of a prompt chunk's streamed experts the CPU computes: those with the fewest rows (8 at most), in chunks under 6,144 tokens on one card. Fixed, so output is the same run to run. |
| `short-read` | engine | tokens | 32 (`0` = off) | A fresh part of at most N tokens is read through decode windows. |
| `no-peer-prefill` | engine | switch | off | The peer card computes none of the prompt rows; the prompt stays on the main card. |
| `read-beside` | engine | switch | off | With `batch`: a prompt read short enough to take the GPU alone (under 16384 tokens) runs beside the decoding slots on its own thread, instead of stopping between layers for one of their windows at a time. A read with no slot decoding takes the alone path, so one stream behaves exactly as before. Beside the slots the read lends only RAM-backed cache slots (no other cap when RAM copies exist) and is still slower than a read alone because it shares the GPU with the windows; a conversation checkpoint inside such a read still pauses the windows. |
| `read-decode-share` | engine | number 0..1 | 0.5 | With `batch`: of a prompt chunk read interleaved with the slots' windows, the share of the chunk's time the windows get before the next chunk. `0` runs such a read whole (the windows then wait for it). |
| `read-live-chunk` | engine | integer tokens, multiple of 256 | 1024 | With `batch`: the chunk a prompt read takes while slots decode, so a long prompt holds the windows back for one short chunk at a time. Capped by the run's own chunk. |

## Drafting

With exact verification, drafting checks proposals against the target model. Keep expert placement and numerical settings fixed when comparing with plain decoding. `relaxed-drafting`, `route-tail-skip`, and `route-prior` can change output.

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `spec` | engine | integer | 8 (MTP), else 0 | Verify windows of at most N tokens. `0` or `1` turns it off. |
| `suffix-draft` | engine | tokens | 3 (`0` = MTP only) | Prompt lookup: fill a window from an earlier repeat of at least N tokens. |
| `mtp-max-t` | engine | integer | 0 (= `spec`) | Caps the MTP's own windows. |
| `mtp-window` | engine | cells | 32768 (`0` = all) | The drafter attends to the last N cells. |
| `draft-threshold-scale` | engine | number, 0 or more | 1.75 | A window keeps drafts while their joint chance of acceptance reaches 0.35 times this (times 0.5 when the GPUs hold every expert, rising to 1.5 as more expert bytes stay in RAM). Higher verifies fewer drafts, which pays when the CPU reads experts from slow RAM; `0` fills every window. The start line `draft threshold` shows the result; [qwada-probe](../probe.md#suggested-values) measures other values. |
| `relaxed-drafting` | engine (`[P]`) | `true` or 0 to 1 | off | **Changes the sampling distribution.** Keeps a draft the model gives probability P or more. Greedy decoding, `logit_bias`, JSON and tool calls disable relaxed verification. [precision](../precision/qwen38-flash-next.md#relaxed-drafting) |
| `route-tail-skip` | engine (`[R]`) | `true` or 1 to 9 | off | **Changes output.** Skips experts no GPU holds when they rank R or lower in every window entry. Needs the device MoE tail. [precision](../precision/qwen38-flash-next.md#lossy-routing-flags) |
| `route-prior` | engine (`[LAMBDA]`) | `true` or 0 to 16 | off | **Changes output.** Adds LAMBDA to held experts' router logits. Needs the device MoE tail. [precision](../precision/qwen38-flash-next.md#lossy-routing-flags) |

## Parallel slots

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `parallel` | entry | 1..8 | 1 | Serve N requests at once. Sets the engine's `batch`. With `kv-resident`, each slot keeps at most those cells in VRAM; with `auto` the slots share what is free. |
| `slot-full-context` | entry | switch | off | Give every slot the whole `max-context`, at N times the KV when all of them are full. |

## Conversation cache

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `prompt-cache` | engine | integer | 6 | Conversation checkpoints kept, about 118 MB of RAM each. `0` reads every prompt from the start. |
| `prompt-cache-every` | engine | tokens | 16384 (`0` = off) | Also checkpoint every N freshly read tokens (RAM only). |
| `prompt-cache-root` | engine | tokens | 2048 (`0` = never) | Checkpoint the end of the system prompt when it is at least this long. |
| `turn-token` | engine | token id | 248045 | The token that opens a chat turn; checkpoints go at the last one. |
| `tail-role-token` | engine | token id | -1 (off) | A short trailing turn that opens with this token keeps the checkpoint in front of it. |
| `conversation-cache-mib` | engine | MiB | 0 (off) | RAM budget for parked conversations. Another version of a parked conversation (an edited or cancelled last message) is not stored again when only a short tail differs. |
| `conversation-cache-dynamic` | engine | switch | off | Treat the RAM budget as a ceiling, trim parked conversations under pressure and stream large snapshots to and from the disk tier. |
| `conversation-cache-slots` | engine | integer | 4 | Most parked conversations. |
| `conversation-cache-min-free-mib` | engine | MiB | 2560 | Physical RAM kept free when parking. |
| `conversation-cache-min-tokens` | engine | tokens | 0 | Park only conversations of at least this many tokens. |
| `conversation-cache-disk-mib` | engine | MiB | 0 (off) | Disk budget for parked conversations. [running](../running.md#conversations-on-disk---conversation-cache-disk-mib) |
| `conversation-cache-dir` | engine | directory | model cache folder | Another folder for the disk tier. |

## Vision

These settings apply to images and [videos](video.md).

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `vision` | entry | `off`, `dynamic`, `cpu`, GPU number | `off` | Image input. A GPU number runs a sidecar on that card (about 1.5 GiB of its expert cache). `cpu` is slow. Needs a model with a vision projector. 32 MiB and 64 megapixels per image. [running](../running.md#vision---vision) |
| `vision-max-tokens` | entry | integer ≥ 8 | `4096` | Maximum image tokens per image for `dynamic`, `cpu` or a GPU sidecar. Lower values resize large images more. |
| `video-max-tokens` | entry | integer ≥ 2048 | `64000` (`cpu`: `12288`) | Maximum image tokens per video. [video](video.md#what-the-model-sees) |
| `image-url-host` | server | `HOST` or `HOST:PORT`, repeatable | none | Allow `http(s)` image URLs on this host from other machines. [image sources](image-sources.md) |
| `image-dir` | server | directory, repeatable | none | Allow image files under this directory from other machines. [image sources](image-sources.md) |
| `image-remote-only` | server | switch | off | Treat this machine's requests as remote too. [image sources](image-sources.md) |

Diagnostic flags: [diagnostics](diagnostics.md).

## Control vectors

A GGUF control vector added to the residual stream. A request switches it with `experimental_speed_projection`.

| Setting | Where | Type, values | Default | What it does |
| --- | --- | --- | --- | --- |
| `control-vector` | engine | file | off | A vector at scale 1. |
| `control-vector-scaled` | engine | `FILE:SCALE[,...]` | off | Vectors with their scales. |
| `control-vector-layer-range` | engine | `A B` | 1 to last layer | Layers it applies to, inclusive. |
| `cvec-mode` | engine | `add`, `project` | `add` | `add`: h += s v. `project`: h -= s (h.v) v. |
| `cvec-dir` | engine | `per-layer`, `single:L` | `per-layer` | Each layer's own direction, or layer L's everywhere. |
