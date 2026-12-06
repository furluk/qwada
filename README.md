# QwAda

[简体中文](README.zh-CN.md)

QwAda is a local inference engine for running Qwen mixture-of-experts models on one workstation.
It adds support for **Qwen4-35B-A3B** and optimizes inference on Ada Lovelace GPUs. QwAda forks
[Adamant](https://github.com/nixcat-dev/adamant), which forks [Basalt](https://github.com/jesdga95/basalt),
which in turn forks [Strata](https://github.com/Niko1221/Strata). It also supports **Qwen3.8-Flash-Next**.

Development and optimization focus on the maintainer's PC with an **NVIDIA GeForce RTX 4090**,
an **AMD Ryzen 9 3950X**, and **128 GB of DDR4 RAM**. The maintainer has limited access to other
hardware and limited time to test it. Build reports, correctness checks, benchmarks, and patches
from other systems are welcome. See the [contribution guide](CONTRIBUTING.md#other-ways-to-help).

> **Status: early development.** The Ada port builds and passes its Linux test
> suite on an RTX 4090, but numerical quality and headline performance are still
> open gates — see [Ada execution and validation](docs/precision/ada.md). The
> performance numbers below are development runs on one card, not the
> maintainer's headline numbers. Expect breakage; flags, defaults and the pack
> layout can still change. Linux and Windows platform support is retained as a
> port requirement.

Experts that do not fit in VRAM live in system RAM, and optionally on a second GPU used as a peer expert tier.
A large MoE model runs on one workstation, behind an OpenAI- and Anthropic-compatible API.

## Requirements

- Linux x86-64 with AVX2 (AVX-512 is used when present), or Windows 10 1903+ x64 ([platforms](docs/platforms.md)).
- An NVIDIA Ada Lovelace (compute capability 8.9) or Ampere (8.6) GPU with CUDA 13. Ampere is not
  yet validated: the sm_86 build compiles, but parity, quality and performance on Ampere are still
  to be measured.
- CMake 3.24 or newer, GCC 13 or newer (Linux), Python 3.10 or newer, and enough system RAM for the experts that do not fit in VRAM.

## Quick start

```sh
git clone <repository-url> qwada && cd qwada
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j                  # bin/qwada, bin/qwada-bench, bin/qwada-probe, bin/qwada-vision
pip install -r requirements.txt
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-GSQ-RCO-IQ3_S.basalt --local-dir models
```

The build targets sm_89 by default and also builds for sm_86; `-DCMAKE_CUDA_ARCHITECTURES`
accepts `86`, `89` or `86;89`, and anything else is refused. The toolchain and test invocations
used for the results below are in [Ada execution and validation](docs/precision/ada.md), which
also lists what is still open on Ampere.

The commands use the `qwada` prefix. Existing `.basalt` model packs work directly.

Put your settings in `qwada_config.json`: the `models` list names the packs, and each entry's own `gpu` and `kv` win over the
top-level `engine` block ([models and the router](docs/configuration/models.md)):

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen3.8-FN-GSQ-RCO-IQ3_S.basalt", "gpu": "0,1", "kv": "int8" }],
  "engine": { "expert-cache": "auto", "prefill": "auto", "resident-experts": true },
  "server": { "port": 8080 }
}
```

```sh
bin/qwada serve --config qwada_config.json
```

The server listens on 127.0.0.1. Every setting: [configuration](docs/configuration/index.md). More examples:
[example configurations](docs/configuration/examples.md).

## Measured on Ada

### Long-context prefill and decode

Windows x64 Release development runs on one RTX 4090 at a **450 W** power limit, with a Ryzen 9 3950X and
128 GB of DDR4 RAM. The local packs were `Qwen3.8-FN-UD-IQ4_XS.basalt` and `Qwen4-35B-A3B-UD-IQ4_XS-vl.basalt`.

| Model | Context limit | Prompt tokens | Prefill (s) | Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next | 256K | 261,888 | 34.96 | 7,492 | 35.4 |
| Qwen4-35B-A3B | 256K | 261,888 | 18.50 | 14,160 | 195.2 |
| Qwen4-35B-A3B | 512K | 524,032 | 40.15 | 13,053 | 140.4 |
| Qwen4-35B-A3B | 1M | 1,048,320 | 91.95 | 11,401 | 80.0 |

Each row is one timed request. After loading the pack, the engine warmed up on a 16,384-token prompt and generated 32 tokens.
The GPU's SM clock rose from 210 MHz during loading to 2,730 MHz before each timed request. The timed prompt repeated the
body of the model's `prefill.ids` fixture and was followed by 128 greedy decode tokens with end-of-sequence stopping disabled.
The rates use the engine's prefill and decode timers, excluding model loading and warm-up.

Settings were int8 KV with elastic growth, `--ple-io ram`, automatic expert cache sizing, and
`--spec 0 --prompt-cache 0 --adapt-swaps 0`. The engine logged model-file expert reads during prefill for
Flash-Next at 256K and Qwen4 at 512K and 1M.

### Earlier development runs

Development measurements, not the maintainer's headline runs: one RTX 4090 at a
**450 W** power limit, the GSQ-RCO IQ3_S pack converted with `tools/convert`,
int8 KV, expert cache auto — all experts held in 17.4 GiB of VRAM and 29.4 GiB of
page-locked RAM, none read from the SSD.

A measured Adamant-versus-Strata development comparison across three fixtures
and two prompt lengths is documented in [the comparison report](docs/benchmarks/strata-comparison.md).

`qwada-bench` fixtures, MTP drafter off → on: conv 115 → 190, struct 116 → 372,
prose 116 → 169 tok/s (draft acceptance 69%, 94%, 60%). The spread is drafting
acceptance per content, not engine speed. No accuracy-reducing option is enabled
(`--route-tail-skip`, `--route-prior`, `--relaxed-drafting` are off).

## Models

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| Packs | default `Qwen3.8-FN-NVFP4-DQ6_K`, [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | built from Unsloth's GGUF ([model file](docs/model-file.md#qwen4-35b-a3b-pack)) |
| Context | default 8,192; `--max-context` sets it | the same |
| Drafting | MTP drafter in the pack, on; `--spec` default 8 | the same |
| Images | yes | yes |
| Guide | [guide](docs/models/qwen38-flash-next.md) | [guide](docs/models/qwen4-35b-a3b.md) |
| Precision | [precision](docs/precision/qwen38-flash-next.md) | [precision](docs/precision/qwen4-35b-a3b.md) |

All models compared: [models](docs/models/index.md).

On Ada the NVFP4 packs run through the integer MMQ path rather than native FP4
tensor instructions, so their numerics differ from a Blackwell run; the IQ3_S,
Q4_K and Q5_K formats use the same kernels. `Qwen3.8-FN-GSQ-RCO-IQ3_S` is the
quant the measurements above used, and the recommended starting point on a
24 GB card. A pack can be built locally from a GGUF, drafter included
([model file](docs/model-file.md), [precision on Ada](docs/precision/ada.md)).

## Documentation

- **Run:** [running](docs/running.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [diagnostics](docs/configuration/diagnostics.md), [qwada-probe](docs/probe.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).

## Credits

- [Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next): the model. The packs are under the [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE), not Basalt's MIT license.
- [unsloth](https://huggingface.co/unsloth): the UD and Q8_0 GGUFs the packs are built from.
- IST Austria DAS Lab: the GSQ-RCO quants; please cite [GSQ](https://arxiv.org/abs/2604.18556) and [RCO](https://arxiv.org/abs/2605.00649).
- [NVIDIA](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4): the NVFP4 experts.
- [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp): quantization formats and kernels extracted into `src/` (MIT, see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)).

## License

The engine uses the [MIT license](LICENSE). Bundled components include Apache 2.0 code. See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
