# QwAda

[简体中文](README.zh-CN.md)

QwAda is a local inference engine for running mixture-of-experts models on one workstation.
It runs **Qwen4-35B-A3B**, **Qwen3.8-Flash-Next** and **Mistral 5 Nano**, and optimizes inference on Ada Lovelace GPUs.

I forked Adamant to improve inference performance on my older workstation. Adamant is a fork of Basalt, which is a fork of Strata.
[Adamant](https://github.com/nixcat-dev/adamant) · [Basalt](https://github.com/jesdga95/basalt) · [Strata](https://github.com/Niko1221/Strata)

Development and optimization focus on the maintainer's PC with an **NVIDIA GeForce RTX 4090**,
an **AMD Ryzen 9 3950X**, and **128 GB of DDR4 RAM**. The maintainer has no access to other
hardware for testing and has limited time. Build reports, correctness checks, benchmarks, and patches
from other systems are welcome. See the [contribution guide](CONTRIBUTING.md#other-ways-to-help).

> **Early development.** End-to-end inference and the development benchmarks below were run on the maintainer's Windows 11 x64
> workstation with an RTX 4090. Linux remains a build target, and selected CPU tests have run in WSL2 on that same machine.
> Native Linux inference, other Windows versions, and other GPUs are outside the maintainer's current validation coverage.
> Numerical quality and headline performance validation are still open. [Ada execution and validation](docs/precision/ada.md)

Experts that do not fit in VRAM live in system RAM, and optionally on a second GPU used as a peer expert tier.
A large MoE model runs on one workstation, behind an OpenAI- and Anthropic-compatible API.

<picture>
  <source media="(prefers-reduced-motion: no-preference)" srcset="assets/pelican-bicycle.svg">
  <img src="assets/pelican-bicycle-still.svg" alt="A pelican riding a bicycle">
</picture>

> This pelican was created with [Open WebUI](https://github.com/open-webui/open-webui) using a single prompt ("Please create an animated SVG of a pelican riding a bicycle.") with Qwen4-35B-A3B UD-IQ4_XS through QwAda with reasoning set to `xhigh`.
> Open WebUI had access to [Open Terminal](https://github.com/open-webui/open-terminal).
> The observed decode rate ranged from **292 to 403 tokens/s** on the maintainer's Windows 11 workstation with an RTX 4090 at a **450 W** power limit.

## Requirements

- An x86-64 CPU with AVX2, FMA, and F16C. The engine uses AVX-512 kernels where the required extensions are available.
- An NVIDIA Ada Lovelace (compute capability 8.9) or Ampere (8.6) GPU and an NVIDIA driver compatible with the CUDA version used to build QwAda. Ampere is a build target awaiting runtime validation on this fork.
- CUDA Toolkit 13.0 or newer and CMake 3.24 or newer for source builds. Use a CUDA-compatible MSVC toolset on Windows or GCC 13 or newer on Linux. The Quick Start uses Ninja.
- Python 3.10 or newer for the server and Python tools, and enough system RAM for the experts that do not fit in VRAM.

[Platform and toolchain details](docs/platforms.md)

## Quick start

### Get QwAda

Extract a [release archive](https://github.com/furluk/qwada/releases), open its top directory, and skip to [Install Python dependencies](#install-python-dependencies). For runtime requirements, see [release archives](docs/platforms.md#release-archives).

To build from source, run these commands from a shell on Linux or an x64 Developer Command Prompt for Visual Studio on Windows.

```
git clone https://github.com/furluk/qwada.git
cd qwada
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The executables go in `bin/`. The source build targets Ada (`sm_89`) by default. To target Ampere, add `-DCMAKE_CUDA_ARCHITECTURES=86` to the configure command. To target both, add `-DCMAKE_CUDA_ARCHITECTURES="86;89"`. [Ada and Ampere validation](docs/precision/ada.md)

### Install Python dependencies

From the repository or extracted archive directory, create and activate a virtual environment.

**Linux**

```sh
python3 -m venv .venv
. .venv/bin/activate
```

**Windows (Command Prompt)**

```bat
py -3 -m venv .venv
.venv\Scripts\activate.bat
```

Install the requirements in the active environment. They include the Hugging Face CLI (`hf`).

```sh
python -m pip install -r requirements.txt
```

### Build the Qwen4 model pack

Download the UD-IQ4_XS GGUF shards and BF16 vision projector. Fetch the BF16 tensors and MTP drafter, then build the `.basalt` pack. Allow disk space for both the downloads and the output pack. [Model file guide](docs/model-file.md#qwen4-35b-a3b-pack)

```
hf download unsloth/Qwen4-35B-A3B-GGUF UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf mmproj-BF16.gguf --local-dir models/qwen4-gguf
python tools/convert/mtp_fetch.py fetch --model qwen4-35b-a3b --part form --out models/qwen4-form
python tools/convert/mtp_fetch.py fetch --model qwen4-35b-a3b --part mtp --out models/qwen4-mtp
python tools/convert/convert.py --gguf models/qwen4-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mmproj models/qwen4-gguf/mmproj-BF16.gguf --form-source models/qwen4-form --mtp-source models/qwen4-mtp --out models/Qwen4-35B-A3B-UD-IQ4_XS-vl.basalt
```

### Start the server

Both configurations use Qwen4-35B-A3B on GPU 0 and resolve the model path relative to the configuration file.

- **Standard** uses the default 8,192-token context and platform memory settings. To enable images, add `"vision": "dynamic"` to the model entry. [qwada_config.json](qwada_config.json)
- **Tuned** uses the maintainer's dedicated RTX 4090 configuration for Windows, with four parallel slots of up to 262,144 tokens, dynamic vision, and int8 KV. It uses negative VRAM reserve and `exclusive-cuda`, which changes a global NVIDIA driver setting. [example_tuned_qwada_config.json](example_tuned_qwada_config.json) · [Memory and GPU sharing](docs/running.md#memory-floors)

**Linux**

```sh
./bin/qwada serve --config qwada_config.json
```

**Windows (Command Prompt)**

```bat
bin\qwada.exe serve --config qwada_config.json
```

To use the tuned Windows configuration, pass `--config example_tuned_qwada_config.json`. The [local config tuner](docs/probe.md#tune-a-serving-config) benchmarks each model on your hardware and writes a separate JSON file. The server binds to `127.0.0.1:8080` by default. The tuned file's optional `server.allowed-host` entry accepts the `host.docker.internal:8080` Host header from Docker clients that can reach the listening address.

The web UI and both APIs share port `8080` by default.

| Interface | Address or client base URL | Endpoints |
| --- | --- | --- |
| Web UI | [http://127.0.0.1:8080/](http://127.0.0.1:8080/) | Chat and server stats |
| OpenAI-compatible API | `http://127.0.0.1:8080/v1` | `POST /v1/chat/completions`, `POST /v1/responses`, `GET /v1/models` |
| Anthropic-compatible API | `http://127.0.0.1:8080` | `POST /v1/messages`, `POST /v1/messages/count_tokens` |

Use `"model": "qwen4-35b-a3b"` in API requests. `GET /v1/models` lists the configured aliases and their load status.
[Configuration reference](docs/configuration/index.md) · [Models and the router](docs/configuration/models.md)

## Measured on Ada

### Long-context prefill and decode

Windows x64 Release development runs on one RTX 4090 at a **450 W** power limit, with a Ryzen 9 3950X and
128 GB of DDR4 RAM. The RTX 4090 was dedicated to inference with ECC disabled. A separate small GPU drove
the monitors, leaving the RTX 4090's full usable VRAM available for inference.

These runs served one request at a time. Model accuracy and performance with concurrent requests remain untested.

**Hugging Face sources for the local benchmark packs**

- `Qwen3.8-FN-UD-IQ4_XS.basalt` was built from Unsloth's four UD-IQ4_XS GGUF shards. [Qwen3.8-Flash-Next UD-IQ4_XS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-IQ4_XS)
- `Qwen4-35B-A3B-UD-IQ4_XS-vl.basalt` was built from Unsloth's UD-IQ4_XS GGUF and BF16 vision projector, with BF16 tensors and the MTP drafter from Qwen's original checkpoint. [Qwen4-35B-A3B UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) · [Vision projector](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/mmproj-BF16.gguf) · [Qwen checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B)

Both methods used the engine settings in `example_tuned_qwada_config.json`.

```text
--vram-reserve-mib -550 --exclusive-cuda --prefill auto
--conversation-cache-mib 8192 --conversation-cache-slots 4 --resident-experts
--prefill-cpu-share 0.45 --pool-workers 16 --pool-affinity auto
--adapt-every 1 --adapt-swaps 160 --adapt-decay 0.85
```

Both also used `--gpu 0 --kv int8 --spec 8 --ple-io ram --prompt-cache 0`, with elastic KV and automatic expert cache sizing.
Each row averages three measured repetitions in the same loaded process with expert-cache adaptation enabled.
Rates use the engine's prefill and decode timers. Warm-up and model loading are excluded.

**Direct engine timing.** Each session warmed up with a 16,384-token prompt and 32 generated tokens. The GPU's SM clock
reached 2,730–2,745 MHz before the first timed request. The timed prompts repeated the model's `prefill.ids` body, each
followed by 128 greedy decode tokens with end-of-sequence stopping disabled (`--eos-ids 2147483647`).

| Model | Context limit | Prompt tokens | Prefill (s) | Prefill (tok/s) | Decode after long prompt (tok/s) |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next | 256K | 261,888 | 34.26 | 7,646 | 158.3 |
| Qwen4-35B-A3B | 256K | 261,888 | 18.53 | 14,131 | 279.4 |
| Qwen4-35B-A3B | 512K | 524,032 | 39.62 | 13,230 | 238.2 |
| Qwen4-35B-A3B | 1M | 1,048,320 | 89.06 | 11,782 | 150.3 |

**Integrated `qwada-bench`.** Used `-t conv,struct,prose -r 4 --seed 1` and averaged repetitions 2–4 after the first
repetition warmed up the GPU. In table order, `-p` used `257722`, `257711`, `515714`, and `1031719` to match the actual long
prompt lengths above. The decode columns time the separate `conv`, `struct`, and `prose` fixture prompts at each configured
context limit.

| Model | Context limit | Prefill (tok/s) | Conv decode (tok/s) | Struct decode (tok/s) | Prose decode (tok/s) |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next | 256K | 7,512 | 109.0 | 203.6 | 114.0 |
| Qwen4-35B-A3B | 256K | 14,073 | 323.8 | 472.0 | 292.5 |
| Qwen4-35B-A3B | 512K | 13,148 | 295.1 | 429.6 | 259.0 |
| Qwen4-35B-A3B | 1M | 11,750 | 292.9 | 432.4 | 259.4 |

## Models

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
|---|---|---|---|
| Pack | `Qwen3.8-FN-UD-IQ4_XS.basalt` | `Qwen4-35B-A3B-UD-IQ4_XS-vl.basalt` | `Mistral-5-Nano-Preview-MXFP4.basalt`, a [download](docs/models/mistral5-nano.md#pack) |
| Context | default 8,192; `--max-context` sets it | the same | the same |
| Drafting | MTP drafter in the pack, on; `--spec` default 8 | the same | the same; `--spec` default 4 |
| Images | yes | yes | yes |
| Video input | [yes](docs/configuration/video.md), with ffmpeg | yes, with ffmpeg | no |
| Guide | [guide](docs/models/qwen38-flash-next.md) | [guide](docs/models/qwen4-35b-a3b.md) | [guide](docs/models/mistral5-nano.md) |
| Precision | [precision](docs/precision/qwen38-flash-next.md) | [precision](docs/precision/qwen4-35b-a3b.md) | [precision](docs/precision/mistral5-nano.md) |

All models compared: [models](docs/models/index.md).

On Ada the optional Flash-Next NVFP4 packs run through the integer MMQ path, which gives different
numerics from Blackwell's native FP4 tensor instructions. The IQ3_S, Q4_K and
Q5_K formats use the same kernels. A pack can be built locally from a GGUF, drafter included
([model file](docs/model-file.md), [precision on Ada](docs/precision/ada.md)).

## Documentation

Parts of the Simplified Chinese documentation were inherited from Adamant and have been updated with AI assistance.
I don't speak Chinese, so I can't verify the factual accuracy or tone of the Chinese text. I'm sorry for any errors or awkward wording.

- **Run:** [running](docs/running.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [diagnostics](docs/configuration/diagnostics.md), [qwada-probe](docs/probe.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [Mistral 5 Nano](docs/models/mistral5-nano.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).

## Credits

Thank you to the developers of Qwen, Strata, Adamant, Basalt, and Unsloth for your incredible work and for sharing it under
licenses that let projects like QwAda build on it.

- The Qwen team released both Qwen models. [Qwen3.8-Flash-Next (Qwen Community License 1.0)](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE) · [Qwen4-35B-A3B (Apache 2.0)](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE)
- Mistral AI released NemoChonk Nano 95B-A7B Preview under a modified MIT license with commercial terms, and Basalt published its pack and the engine code this port adapts. [Checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · [Pack](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt)
- Unsloth published the UD-IQ4_XS GGUFs used for the benchmark packs. [Unsloth on Hugging Face](https://huggingface.co/unsloth)
- [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp): quantization formats and kernels extracted into `src/` (MIT, see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)).

## License

The engine uses the [MIT license](LICENSE). Bundled components include Apache 2.0 code. See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
