# QwAda

[English](README.md)

QwAda 是一个在单台工作站上运行混合专家模型的本地推理引擎。
它支持 **Qwen4-35B-A3B**、**Qwen3.8-Flash-Next** 和 **Mistral 5 Nano**，并针对 Ada Lovelace GPU 优化了推理。

我从 Adamant 创建了这个分支，希望提升自己那台较老工作站上的推理性能。Adamant 源自 Basalt，Basalt 则源自 Strata。
[Adamant](https://github.com/nixcat-dev/adamant) · [Basalt](https://github.com/jesdga95/basalt) · [Strata](https://github.com/Niko1221/Strata)

开发和优化主要基于维护者的电脑，配置为 **NVIDIA GeForce RTX 4090**、**AMD Ryzen 9 3950X** 和 **128 GB DDR4 内存**。
维护者没有其他硬件可供测试，测试时间也有限。欢迎提交在其他系统上的构建报告、正确性验证结果、基准测试结果和补丁。
详见[贡献指南](CONTRIBUTING.zh-CN.md#其他贡献方式)。

> **早期开发阶段。** 端到端推理测试和下文的开发基准测试均在维护者的 Windows 11 x64 工作站上运行，使用 RTX 4090。
> Linux 仍是构建目标，部分 CPU 测试已在同一台机器的 WSL2 中运行。原生 Linux 推理、其他 Windows 版本和其他 GPU 尚不在维护者目前的验证范围内。
> 数值质量验证和正式性能评估仍待完成。[Ada 平台的执行与验证](docs/zh/precision/ada.md)

放不进 VRAM 的专家驻留在系统 RAM 中，并且可以可选地使用第二块 GPU 作为对等专家层。
一台工作站就能运行大型 MoE 模型，对外提供 OpenAI 和 Anthropic 兼容的 API。

<picture>
  <source media="(prefers-reduced-motion: no-preference)" srcset="assets/pelican-bicycle.svg">
  <img src="assets/pelican-bicycle-still.svg" alt="一只鹈鹕骑自行车">
</picture>

> 这只鹈鹕使用 [Open WebUI](https://github.com/open-webui/open-webui) 创作，只用了一条提示词（“Please create an animated SVG of a pelican riding a bicycle.”），通过 QwAda 调用 Qwen4-35B-A3B UD-IQ4_XS，推理强度设为 `xhigh`。
> Open WebUI 可以访问 [Open Terminal](https://github.com/open-webui/open-terminal)。
> 在维护者的 Windows 11 工作站上，RTX 4090 的功耗限制为 **450 W**，观察到的解码速度为 **292 至 403 token/s**。

## 环境要求

- 支持 AVX2、FMA 和 F16C 的 x86-64 CPU。具备所需的 AVX-512 扩展时，引擎会使用相应的内核。
- NVIDIA Ada Lovelace（计算能力 8.9）或 Ampere（8.6）GPU，以及与构建 QwAda 时所用 CUDA 版本兼容的 NVIDIA 驱动。Ampere 是构建目标，在此分支上仍待运行验证。
- 从源码构建需要 CUDA Toolkit 13.0 或更新版本，以及 CMake 3.24 或更新版本。Windows 使用与 CUDA 兼容的 MSVC 工具集，Linux 使用 GCC 13 或更新版本。快速开始使用 Ninja。
- 服务器和 Python 工具需要 Python 3.10 或更新版本。系统内存须足以容纳放不进显存的专家权重。

[平台与工具链详情](docs/zh/platforms.md)

## 快速开始

### 获取 QwAda

解压[发布归档](https://github.com/furluk/qwada/releases)，进入解压后的顶层目录，直接从[安装 Python 依赖](#安装-python-依赖)开始。运行要求见[发布归档](docs/zh/platforms.md#发布归档)。

若从源码构建，请在 Linux 的 shell 中运行以下命令。Windows 上请使用 Visual Studio 的 x64 开发人员命令提示符。

```
git clone https://github.com/furluk/qwada.git
cd qwada
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

可执行文件输出到 `bin/`。源码构建默认面向 Ada（`sm_89`）。若要面向 Ampere，请在配置命令中加上 `-DCMAKE_CUDA_ARCHITECTURES=86`。若要同时构建两种架构，请加上 `-DCMAKE_CUDA_ARCHITECTURES="86;89"`。[Ada 和 Ampere 的验证情况](docs/zh/precision/ada.md)

### 安装 Python 依赖

在仓库或解压后的归档顶层目录创建并激活虚拟环境。

**Linux**

```sh
python3 -m venv .venv
. .venv/bin/activate
```

**Windows（命令提示符）**

```bat
py -3 -m venv .venv
.venv\Scripts\activate.bat
```

在已激活的虚拟环境中安装依赖，其中包括 Hugging Face 命令行工具（`hf`）。

```sh
python -m pip install -r requirements.txt
```

### 构建 Qwen4 模型包

下载 UD-IQ4_XS GGUF 分片和 BF16 视觉投影器。获取 BF16 张量及 MTP 草稿模型，然后构建 `.basalt` 模型包。请为下载文件和输出模型包留出磁盘空间。[模型文件指南](docs/zh/model-file.md#qwen4-35b-a3b-pack)

```
hf download unsloth/Qwen4-35B-A3B-GGUF UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf mmproj-BF16.gguf --local-dir models/qwen4-gguf
python tools/convert/mtp_fetch.py fetch --model qwen4-35b-a3b --part form --out models/qwen4-form
python tools/convert/mtp_fetch.py fetch --model qwen4-35b-a3b --part mtp --out models/qwen4-mtp
python tools/convert/convert.py --gguf models/qwen4-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mmproj models/qwen4-gguf/mmproj-BF16.gguf --form-source models/qwen4-form --mtp-source models/qwen4-mtp --out models/Qwen4-35B-A3B-UD-IQ4_XS-vl.basalt
```

### 启动服务器

两份配置都在 GPU 0 上运行 Qwen4-35B-A3B，模型路径相对于配置文件。

- **标准配置**使用默认的 8,192 token 上下文和平台内存设置。要启用图像输入，请在模型条目中添加 `"vision": "dynamic"`。[qwada_config.json](qwada_config.json)
- **调优配置**用于维护者运行 Windows 的专用 RTX 4090，设有四个并行槽位（每个最多 262,144 token）、动态视觉和 int8 KV。它采用负值显存预留，并启用会修改 NVIDIA 驱动全局设置的 `exclusive-cuda`。[example_tuned_qwada_config.json](example_tuned_qwada_config.json) · [内存与 GPU 共享](docs/zh/running.md#内存下限)

**Linux**

```sh
./bin/qwada serve --config qwada_config.json
```

**Windows（命令提示符）**

```bat
bin\qwada.exe serve --config qwada_config.json
```

要使用 Windows 调优配置，请传入 `--config example_tuned_qwada_config.json`。[本地配置调优工具](docs/zh/probe.md#调优服务配置)在你的硬件上逐个测试模型，并将结果写入独立的 JSON 文件。服务器默认绑定 `127.0.0.1:8080`。能访问监听地址的 Docker 客户端若发送 `host.docker.internal:8080` 作为 Host 请求头，调优配置中的可选 `server.allowed-host` 条目会接受该请求头。

网页界面和两种 API 默认共用 `8080` 端口。

| 接口 | 地址或客户端基础 URL | 端点 |
| --- | --- | --- |
| 网页界面 | [http://127.0.0.1:8080/](http://127.0.0.1:8080/) | 聊天和服务器统计信息 |
| OpenAI 兼容 API | `http://127.0.0.1:8080/v1` | `POST /v1/chat/completions`、`POST /v1/responses`、`GET /v1/models` |
| Anthropic 兼容 API | `http://127.0.0.1:8080` | `POST /v1/messages`、`POST /v1/messages/count_tokens` |

在 API 请求中使用 `"model": "qwen4-35b-a3b"`。`GET /v1/models` 会列出已配置的模型别名及其加载状态。
[配置参考](docs/zh/configuration/index.md) · [模型与路由](docs/zh/configuration/models.md)

## Ada 上的实测

### 长上下文预填充与解码

开发性测试使用 Windows x64 Release 构建，测试机配备一块功耗限制为 **450 W** 的 RTX 4090、Ryzen 9 3950X 和
128 GB DDR4 内存。RTX 4090 专用于推理，关闭了 ECC。显示器由另一块小型 GPU 驱动，RTX 4090 的全部可用显存均留给推理。

这些测试每次只处理一个请求。模型在并发请求下的准确性和性能尚未测试。

**本地测试模型包的 Hugging Face 来源**

- `Qwen3.8-FN-UD-IQ4_XS.basalt` 由 Unsloth 的四个 UD-IQ4_XS GGUF 分片构建。[Qwen3.8-Flash-Next UD-IQ4_XS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-IQ4_XS)
- `Qwen4-35B-A3B-UD-IQ4_XS-vl.basalt` 由 Unsloth 的 UD-IQ4_XS GGUF 和 BF16 视觉投影器构建，并使用了 Qwen 原始检查点中的 BF16 张量及 MTP 草稿模型。[Qwen4-35B-A3B UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) · [视觉投影器](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/mmproj-BF16.gguf) · [Qwen 检查点](https://huggingface.co/Qwen/Qwen4-35B-A3B)

两种测试方法均使用 `example_tuned_qwada_config.json` 中的引擎设置。

```text
--vram-reserve-mib -550 --exclusive-cuda --prefill auto
--conversation-cache-mib 8192 --conversation-cache-slots 4 --resident-experts
--prefill-cpu-share 0.45 --pool-workers 16 --pool-affinity auto
--adapt-every 1 --adapt-swaps 160 --adapt-decay 0.85
```

两种方法均额外使用 `--gpu 0 --kv int8 --spec 8 --ple-io ram --prompt-cache 0`，启用弹性 KV 和自动专家缓存容量。
每行是在同一个已加载模型的进程中测得的三次平均值，测试期间启用专家缓存自适应。
速率根据引擎的预填充和解码计时计算，模型加载和预热时间不计入。

**引擎直接计时。** 每个会话先用 16,384 个 token 的提示词预热，再生成 32 个 token。首次计时请求前，GPU 的 SM 时钟
达到 2,730–2,745 MHz。计时提示词通过重复该模型的 `prefill.ids` 测试样本正文构成，随后贪心解码 128 个 token，
并通过 `--eos-ids 2147483647` 关闭遇到序列结束符时的停止行为。

| 模型 | 上下文上限 | 提示词 token 数 | 预填充（秒） | 预填充（token/秒） | 长提示词后解码（token/秒） |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next | 256K | 261,888 | 34.26 | 7,646 | 158.3 |
| Qwen4-35B-A3B | 256K | 261,888 | 18.53 | 14,131 | 279.4 |
| Qwen4-35B-A3B | 512K | 524,032 | 39.62 | 13,230 | 238.2 |
| Qwen4-35B-A3B | 1M | 1,048,320 | 89.06 | 11,782 | 150.3 |

**内置 `qwada-bench`。** 使用 `-t conv,struct,prose -r 4 --seed 1`，第一轮用于 GPU 预热，取第 2–4 轮的平均值。
按表格顺序，`-p` 分别设为 `257722`、`257711`、`515714` 和 `1031719`，以匹配上表的实际长提示词长度。
解码列测量各上下文上限下 `conv`、`struct` 和 `prose` 测试样本各自的独立提示词。

| 模型 | 上下文上限 | 预填充（token/秒） | Conv 解码（token/秒） | Struct 解码（token/秒） | Prose 解码（token/秒） |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next | 256K | 7,512 | 109.0 | 203.6 | 114.0 |
| Qwen4-35B-A3B | 256K | 14,073 | 323.8 | 472.0 | 292.5 |
| Qwen4-35B-A3B | 512K | 13,148 | 295.1 | 429.6 | 259.0 |
| Qwen4-35B-A3B | 1M | 11,750 | 292.9 | 432.4 | 259.4 |

## 模型

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
|---|---|---|---|
| 模型包 | `Qwen3.8-FN-UD-IQ4_XS.basalt` | `Qwen4-35B-A3B-UD-IQ4_XS-vl.basalt` | `Mistral-5-Nano-Preview-MXFP4.basalt`，可直接[下载](docs/zh/models/mistral5-nano.md) |
| 上下文长度 | 默认为 8,192 个 token，可用 `--max-context` 设置 | 相同 | 相同 |
| 草稿生成 | 默认启用模型包内置的 MTP 草稿模型，`--spec` 默认为 8 | 相同 | 相同，但 `--spec` 默认为 4 |
| 图像输入 | 支持 | 支持 | 支持 |
| 视频输入 | [支持](docs/zh/configuration/video.md)，需要 ffmpeg | 支持，需要 ffmpeg | 不支持 |
| 指南 | [指南](docs/zh/models/qwen38-flash-next.md) | [指南](docs/zh/models/qwen4-35b-a3b.md) | [指南](docs/zh/models/mistral5-nano.md) |
| 精度 | [精度](docs/zh/precision/qwen38-flash-next.md) | [精度](docs/zh/precision/qwen4-35b-a3b.md) | [精度](docs/zh/precision/mistral5-nano.md) |

所有模型对比：[模型](docs/zh/models/index.md)。

在 Ada 上，可选的 Flash-Next NVFP4 模型包经由整数 MMQ 路径运行，数值结果与 Blackwell 上的原生 FP4 张量指令不同。IQ3_S、Q4_K 和 Q5_K 格式使用相同的内核。可以在本地从 GGUF 构建包含 MTP 草稿模型的模型包。（[模型文件](docs/zh/model-file.md)、[Ada 上的精度](docs/zh/precision/ada.md)）

## 文档

部分简体中文文档沿用自 Adamant，后续更新借助了 AI。我不会中文，无法核对中文版中的事实是否准确，也无法判断措辞和语气是否得体。
如有错漏或措辞不当，敬请谅解。

- **运行：**[运行](docs/zh/running.md)、[配置](docs/zh/configuration/index.md)、[模型与路由](docs/zh/configuration/models.md)、
  [采样](docs/zh/configuration/sampling.md)、[图像来源](docs/zh/configuration/image-sources.md)、
  [诊断](docs/zh/configuration/diagnostics.md)、[qwada-probe](docs/zh/probe.md)、[平台](docs/zh/platforms.md)。
- **模型：**[模型](docs/zh/models/index.md)、[Flash-Next](docs/zh/models/qwen38-flash-next.md)、[Mistral 5 Nano](docs/zh/models/mistral5-nano.md)、
  [`.basalt` 文件](docs/zh/model-file.md)、[文件格式变更](docs/zh/basalt-file-changelog.md)。
- **质量：**[精度](docs/zh/precision/index.md)、[方法](docs/zh/precision/quality.md)。
- **构建与开发：**[构建与测试](docs/zh/building.md)、[新增模型](docs/zh/adding-a-model.md)、[社区实测](docs/zh/community.md)、
  [更新日志](docs/zh/changelog/index.md)、[贡献指南](CONTRIBUTING.zh-CN.md)。

## 致谢

衷心感谢 Qwen、Strata、Adamant、Basalt 和 Unsloth 的开发者。感谢你们出色的工作，也感谢你们以允许他人继续开发和使用的许可分享成果，让 QwAda 这样的项目成为可能。

- 两个 Qwen 模型均由 Qwen 团队发布。[Qwen3.8-Flash-Next（Qwen Community License 1.0）](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE) · [Qwen4-35B-A3B（Apache 2.0）](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE)
- Mistral AI 发布了 NemoChonk Nano 95B-A7B Preview，采用附带商业条款的修改版 MIT 许可证；Basalt 发布了该模型包，以及本移植所改编的引擎代码。[检查点](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · [模型包](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt)
- Unsloth 发布了测试模型包所用的 UD-IQ4_XS GGUF。[Unsloth 的 Hugging Face 页面](https://huggingface.co/unsloth)
- [ggml 和 llama.cpp](https://github.com/ggml-org/llama.cpp)：被提取到 `src/` 中的量化格式与 kernel（MIT，见 [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)）。

## 许可证

引擎采用 [MIT 许可证](LICENSE)。随附组件包含采用 Apache 2.0 许可证的代码，详见 [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)。
