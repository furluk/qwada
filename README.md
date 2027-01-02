# QwAda

[简体中文](README.zh-CN.md)

**Large mixture-of-experts models on one gaming GPU, for several people or agents at once.**

QwAda is a local inference engine for **Qwen4-35B-A3B**, **Qwen3.8-Flash-Next** and **Mistral 5 Nano**, tuned for NVIDIA's Ada Lovelace
GPUs. Experts that do not fit in VRAM live in system RAM, so a 91 GiB model runs on a 24 GB card. Programs talk to it through
an OpenAI- and Anthropic-compatible API. QwAda builds on Adamant, Basalt and Strata ([credits](#credits)).

| RTX 4090 at 450 W, Ryzen 9 3950X (AVX2, no AVX-512), 128 GB DDR4-3200<br>64K tokens of Wikipedia text per chat | Qwen4-35B-A3B | Qwen3.8-Flash-Next | Mistral 5 Nano |
|---|---:|---:|---:|
| Model file | 32 GiB | 91 GiB | 55 GiB |
| Quantization | UD-IQ4_XS | UD-IQ4_XS | MXFP4 |
| KV cache | int8 | int8 | int8 |
| Reads a prompt | **16,455 tok/s** | **8,050 tok/s** | **10,250 tok/s** |
| Writes one reply | 402 tok/s | 150 tok/s | 188 tok/s |
| Writes four replies at once, together | **720 tok/s** | **172 tok/s** | **317 tok/s** |
| Writes eight replies at once, together | 724 tok/s | 132 tok/s | 354 tok/s |
| First token of the next message in a chat | 0.05 s | 0.30 s | 0.42 s |

Flash-Next and Mistral compute part of their experts on the CPU, from system RAM. The CPU and the DDR4 RAM of this PC are old and slow for
that, so a newer CPU with DDR5 should write replies faster on both ([the PC](#measured-on-an-rtx-4090)).

## What it does

- **Serves up to eight requests at once.** Each can use the full context if the RAM allows it: 256K tokens on Flash-Next, 1M on Qwen4 and
  Mistral. The replies share their passes through the model, and each one drafts ahead. [Concurrent requests](docs/running.md#concurrent-requests---parallel-n)
  On the Qwen models, four chats write about as much text in total as eight, or more, except on Qwen4 with short contexts. Eight leave little or
  no room for drafts in a pass, and on Flash-Next they also need more experts from RAM at once. Use eight there to keep more chats open.
  Mistral writes most with eight, up to 64K each.
- **Keeps writing while it reads.** A long prompt does not stop the replies in progress, and a short message joins them almost
  unnoticed. Prompts that wait together are read together when experts have to come from RAM.
- **Remembers conversations.** Only new tokens are read, also after thinking, after a change of slot and, with the disk cache, after a restart.
- **Shares VRAM by itself.** Context memory grows with each conversation and goes back to the experts afterwards. The most used
  experts move to the GPU while the model runs.
- **Drafts ahead.** Every model comes with an MTP drafter. The Qwen models can use DFlash2 instead, and Qwen4 also DMTP. The model
  checks every draft. [Drafting on Qwen4](docs/models/qwen4-35b-a3b.md)
- **Sees pictures and videos.** The vision encoder runs inside the engine and takes no VRAM at rest. The Qwen models watch
  videos, whole or in part, and OpenAI's `video_read` tool lets a model pick the parts itself. [Video](docs/configuration/video.md)

## Measured on an RTX 4090

One, four and eight requests at once, each with a full-length context, through the API as a client sees it. The context is English Wikipedia text
(WikiText-2), and the replies are essays about it. [Method, tables and data](docs/benchmarks/serving.md)

| The PC | |
|---|---|
| GPU | GeForce RTX 4090 24 GB on PCIe 4.0 x16, **450 W** power limit, ECC off, VRAM overclocked to 23 Gbps (stock: 21). A second card drives the monitors |
| CPU | Ryzen 9 3950X from 2019, 16 cores. It has **no AVX-512**, so the experts on the CPU run on the AVX2 kernels |
| RAM | 128 GB DDR4-3200, two channels |
| SSD, system | NVMe on PCIe 3.0 x4, Windows 11 |

**On a newer PC,** Flash-Next and Mistral should write faster: the RAM's bandwidth limits the experts that the CPU computes, and DDR5 has
more of it. The engine also has AVX-512 kernels, which this CPU cannot run. Qwen4 fits in VRAM and depends mostly on the GPU. None of
this is measured yet.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-q4-dark.svg">
  <img src="assets/speed-q4-light.svg" alt="Qwen4-35B-A3B: prefill and decode speed and the times to the first and last token, from 1K to 1M tokens of context, for one, four and eight requests">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-fn-dark.svg">
  <img src="assets/speed-fn-light.svg" alt="Qwen3.8-Flash-Next: prefill and decode speed and the times to the first and last token, from 1K to 256K tokens of context, for one, four and eight requests">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-mi-dark.svg">
  <img src="assets/speed-mi-light.svg" alt="Mistral 5 Nano: prefill and decode speed and the times to the first and last token, from 1K to 1M tokens of context, for one, four and eight requests">
</picture>

### Prose, code and JSON

The more predictable a text is, the more drafts are right and the faster it is written. The essays of the charts above are the hard case, JSON with
a fixed pattern is the easy one. Eight requests on Qwen4 gain nothing from it, and on Flash-Next only a single request gains much.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/kinds-dark.svg">
  <img src="assets/kinds-light.svg" alt="Tokens per second for an essay, a Python module, invented JSON records and JSON with a fixed pattern, on all three models, for one, four and eight requests">
</picture>

### Reading and writing at the same time

A long prompt takes most of the GPU, but the replies in progress go on, and all four share the full speed again once it is read.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/mixed-dark.svg">
  <img src="assets/mixed-light.svg" alt="Tokens per second over time while a 64K prompt arrives beside three running replies, on all three models">
</picture>

### Pictures and videos

Generated pictures of random shapes, and generated one-minute videos.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/vision-dark.svg">
  <img src="assets/vision-light.svg" alt="Time to the first token with a new picture of three sizes, with a one-minute video, and for the next question">
</picture>

### The n-gram table: SSD or RAM

Flash-Next can leave its 27 GiB n-gram table on the SSD, and the charts above were measured this way. Over PCIe 3.0, prompts are read
up to 17 % slower than with the table in RAM. Replies are written equally fast, within the variation between runs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ngram-dark.svg">
  <img src="assets/ngram-light.svg" alt="Flash-Next prefill and decode speed with the n-gram table on the SSD and in RAM">
</picture>

> **Early development.** Inference is tested on this one PC. The Linux build compiles with GCC 13 and CUDA 13.0 and passes its CPU and
> GPU tests in a container, but inference on Linux, other Windows versions and other GPUs is untested. The quality measurements on Ada are not
> complete. [Ada execution and validation](docs/precision/ada.md)
>
> Build reports, correctness checks, benchmarks and patches from other systems are welcome: the maintainer has no other
> hardware and limited time. [How to help](CONTRIBUTING.md#other-ways-to-help)

## Requirements

- An x86-64 CPU with AVX2, FMA, and F16C. The engine uses AVX-512 kernels where the required extensions are available.
- An NVIDIA Ada Lovelace (compute capability 8.9) or Ampere (8.6) GPU and an NVIDIA driver compatible with the CUDA version used to build QwAda. Ampere is a build target awaiting runtime validation on this fork.
- For source builds: CUDA Toolkit 13.0 or newer, CMake 3.24 or newer, Ninja, and GCC 13 or newer on Linux or a CUDA-compatible MSVC toolset on Windows. The CUTLASS headers are optional and speed up prompts and images on Qwen4.
- Python 3.10 or newer for the server and Python tools, and enough system RAM for the experts that do not fit in VRAM. Video input also needs ffmpeg.

[Platform and toolchain details](docs/platforms.md)

## Quick start

### Get QwAda

Extract a [release archive](https://github.com/furluk/qwada/releases), open its top directory, and skip to [Install Python dependencies](#install-python-dependencies). For runtime requirements, see [release archives](docs/platforms.md#release-archives).

To build from source, follow the [installation guide](docs/installation.md). It lists every dependency for Ubuntu 24.04 and Windows 11, with the commands. The executables go in `bin/`.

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

### Set up a model

`qwada setup` opens a page that writes a config file for your machine. Pick the models, slots and context, see what they take in RAM
and VRAM, and let it download the model and tune the engine. It ends with the command that starts the server. [Setup](docs/setup.md)

```sh
bin/qwada setup
```

The next two sections do the same by hand.

### Build the Qwen4 model pack

Download the UD-IQ4_XS GGUF shards and BF16 vision projector. Fetch the BF16 tensors and MTP drafter, then build the `.basalt` pack. Allow disk space for both the downloads and the output pack. [Model file guide](docs/model-file.md#qwen4-35b-a3b-pack)

```
hf download unsloth/Qwen4-35B-A3B-GGUF UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf mmproj-BF16.gguf --local-dir models/qwen4-gguf
python tools/convert/mtp_fetch.py fetch --model qwen4-35b-a3b --part form --out models/qwen4-form
python tools/convert/mtp_fetch.py fetch --model qwen4-35b-a3b --part mtp --out models/qwen4-mtp
python tools/convert/convert.py --gguf models/qwen4-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mmproj models/qwen4-gguf/mmproj-BF16.gguf --form-source models/qwen4-form --mtp-source models/qwen4-mtp --out models/Qwen4-35B-A3B-UD-IQ4_XS-vl.basalt
```

### Start the server

Both configurations use GPU 0 and resolve model paths relative to the configuration file. The standard one serves Qwen4-35B-A3B.

- **Standard** uses the default 8,192-token context and platform memory settings. To enable images, add `"vision": "dynamic"` to the model entry. [qwada_config.json](qwada_config.json)
- **Tuned** is the maintainer's configuration for a dedicated RTX 4090 on Windows: all three models, four parallel slots of up to 256K tokens (1M on Mistral), dynamic vision and int8 KV. It uses negative VRAM reserve and `exclusive-cuda`, which changes a global NVIDIA driver setting. [example_tuned_qwada_config.json](example_tuned_qwada_config.json) · [Memory and GPU sharing](docs/running.md#memory-floors)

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
| Web UI | [http://127.0.0.1:8080/](http://127.0.0.1:8080/) | Server stats and settings |
| OpenAI-compatible API | `http://127.0.0.1:8080/v1` | `POST /v1/chat/completions`, `POST /v1/responses`, `GET /v1/models` |
| Anthropic-compatible API | `http://127.0.0.1:8080` | `POST /v1/messages`, `POST /v1/messages/count_tokens` |

Use `"model": "qwen4-35b-a3b"` in API requests. `GET /v1/models` lists the configured aliases and their load status.
[Configuration reference](docs/configuration/index.md) · [Models and the router](docs/configuration/models.md)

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

- **Run:** [setup](docs/setup.md), [running](docs/running.md), [speed test](docs/speedtest.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [diagnostics](docs/configuration/diagnostics.md), [qwada-probe](docs/probe.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [Mistral 5 Nano](docs/models/mistral5-nano.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Speed:** [serving](docs/benchmarks/serving.md), [long-context prefill and decode](docs/benchmarks/long-context.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality.md).
- **Build and develop:** [installation](docs/installation.md), [building](docs/building.md), [adding a model](docs/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).

## Credits

I forked Adamant to get more speed out of my older workstation. Adamant is a fork of Basalt, which is a fork of Strata.
[Adamant](https://github.com/nixcat-dev/adamant) · [Basalt](https://github.com/jesdga95/basalt) · [Strata](https://github.com/Niko1221/Strata)

Thank you to the developers of Qwen, Mistral AI, Strata, Adamant, Basalt, and Unsloth for your incredible work and for sharing it under
licenses that let projects like QwAda build on it.

- The Qwen team released both Qwen models. [Qwen3.8-Flash-Next (Qwen Community License 1.0)](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE) · [Qwen4-35B-A3B (Apache 2.0)](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE)
- Mistral AI released NemoChonk Nano 95B-A7B Preview under a modified MIT license with commercial terms, and Basalt published its pack and the engine code this port adapts. [Checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · [Pack](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt)
- Unsloth published the UD-IQ4_XS GGUFs used for the benchmark packs. [Unsloth on Hugging Face](https://huggingface.co/unsloth)
- [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp): quantization formats and kernels extracted into `src/` (MIT, see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)).

## License

The engine uses the [MIT license](LICENSE). Bundled components include Apache 2.0 code. See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
