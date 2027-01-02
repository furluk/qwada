# QwAda

[English](README.md)

**在一块游戏显卡上运行大型混合专家模型，可同时服务多个用户或智能体。**

QwAda 是 **Qwen4-35B-A3B**、**Qwen3.8-Flash-Next** 和 **Mistral 5 Nano** 的本地推理引擎，针对 NVIDIA 的 Ada Lovelace GPU 调优。
放不进显存的专家驻留在系统内存中，因此 24 GB 的显卡也能运行 91 GiB 的模型。程序通过兼容 OpenAI 和 Anthropic 的 API 与它通信。
QwAda 建立在 Adamant、Basalt 和 Strata 之上（[致谢](#致谢)）。

| 450 W 的 RTX 4090、Ryzen 9 3950X（AVX2，无 AVX-512）、128 GB DDR4-3200<br>每个对话 64K token 的维基百科文本 | Qwen4-35B-A3B | Qwen3.8-Flash-Next | Mistral 5 Nano |
|---|---:|---:|---:|
| 模型文件 | 32 GiB | 91 GiB | 55 GiB |
| 量化格式 | UD-IQ4_XS | UD-IQ4_XS | MXFP4 |
| KV 缓存 | int8 | int8 | int8 |
| 读取提示词 | **16,455 token/秒** | **8,050 token/秒** | **10,250 token/秒** |
| 生成一个回复 | 402 token/秒 | 150 token/秒 | 188 token/秒 |
| 同时生成四个回复，合计 | **720 token/秒** | **172 token/秒** | **317 token/秒** |
| 同时生成八个回复，合计 | 724 token/秒 | 132 token/秒 | 354 token/秒 |
| 对话中下一条消息的首个 token | 0.05 秒 | 0.30 秒 | 0.42 秒 |

Flash-Next 和 Mistral 的一部分专家由 CPU 从系统内存中计算。这台电脑的 CPU 和 DDR4 内存较旧，对此而言速度偏慢，
因此换用较新的 CPU 和 DDR5 后，这两个模型的回复生成应当更快（[测试电脑](#rtx-4090-上的实测)）。

## 功能

- **同时处理最多八个请求。**只要内存足够，每个请求都可以使用完整的上下文：Flash-Next 为 256K token，Qwen4 和 Mistral 为 1M。
  各个回复共用模型的前向计算，并各自提前起草。[并发请求](docs/zh/running.md#并发请求--parallel-n)
  在两个 Qwen 模型上，四个对话合计生成的文本与八个大致相当或更多（Qwen4 的短上下文除外）：八个对话在每次计算中几乎不给草稿留出空行，在 Flash-Next 上还需要同时从内存读取更多专家。
  在这两个模型上，需要保持更多对话时再用八个。Mistral 在每个对话不超过 64K 时，八个对话合计生成最快。
- **边读边写。**长提示词不会中断正在生成的回复，短消息加入时几乎察觉不到。需要从内存取专家时，同时等待的提示词会一起读取。
- **记住对话。**只读取新的 token，即使对话包含思考内容、换了槽位也是如此；启用磁盘缓存后，重启后同样有效。
- **自动分配显存。**上下文内存随每个对话增长，用完后归还给专家。模型运行时，最常用的专家会移到 GPU 上。
- **提前起草。**每个模型都自带 MTP 草稿模型。Qwen 模型可以改用 DFlash2，Qwen4 还可以使用 DMTP。模型会检查每个草稿。
  [Qwen4 的草稿生成](docs/zh/models/qwen4-35b-a3b.md)
- **能看图片和视频。**视觉编码器在引擎内运行，空闲时不占显存。Qwen 模型可以观看整段或部分视频，
  OpenAI 的 `video_read` 工具则让模型自己挑选片段。[视频](docs/zh/configuration/video.md)

## RTX 4090 上的实测

一个请求，以及同时发送的四个和八个请求，每个都有完整长度的上下文，通过 API 从客户端一侧测得。上下文为英文维基百科文本（WikiText-2），
回复是关于这些文本的文章。图表文字为英文。[方法、表格和数据](docs/zh/benchmarks/serving.md)

| 测试电脑 | |
|---|---|
| GPU | GeForce RTX 4090 24 GB，PCIe 4.0 x16，功耗限制 **450 W**，关闭 ECC，显存超频至 23 Gbps（默认 21）。显示器由另一块显卡驱动 |
| CPU | 2019 年的 Ryzen 9 3950X，16 核。它**不支持 AVX-512**，因此 CPU 上的专家使用 AVX2 内核计算 |
| 内存 | 128 GB DDR4-3200，双通道 |
| SSD、系统 | PCIe 3.0 x4 上的 NVMe，Windows 11 |

**在较新的电脑上，**Flash-Next 和 Mistral 的生成速度应当更快：由 CPU 计算的专家受内存带宽限制，而 DDR5 的带宽更高。引擎还有
AVX-512 内核，这块 CPU 无法运行。Qwen4 可以完全放进显存，主要取决于 GPU。以上均尚未实测。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-q4-dark.svg">
  <img src="assets/speed-q4-light.svg" alt="Qwen4-35B-A3B：1K 至 1M token 上下文下，一个、四个和八个请求的预填充与解码速度，以及到首个和末个 token 的时间">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-fn-dark.svg">
  <img src="assets/speed-fn-light.svg" alt="Qwen3.8-Flash-Next：1K 至 256K token 上下文下，一个、四个和八个请求的预填充与解码速度，以及到首个和末个 token 的时间">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-mi-dark.svg">
  <img src="assets/speed-mi-light.svg" alt="Mistral 5 Nano：1K 至 1M token 上下文下，一个、四个和八个请求的预填充与解码速度，以及到首个和末个 token 的时间">
</picture>

### 文章、代码和 JSON

文本越容易预测，命中的草稿就越多，生成也越快。上面图表中的文章是困难的情形，固定模式的 JSON 则是容易的情形。
在 Qwen4 上，八个请求不会因此变快；在 Flash-Next 上，只有单个请求明显变快。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/kinds-dark.svg">
  <img src="assets/kinds-light.svg" alt="三个模型在一个、四个和八个请求下生成文章、Python 模块、虚构的 JSON 记录和固定模式 JSON 时每秒的 token 数">
</picture>

### 同时读取和生成

长提示词会占用大部分 GPU，但正在生成的回复不会停下；读取完成后，四个请求重新共享全部速度。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/mixed-dark.svg">
  <img src="assets/mixed-light.svg" alt="64K 提示词在三个回复生成期间到达时，三个模型每秒 token 数随时间的变化">
</picture>

### 图片和视频

使用生成的随机图形图片和生成的一分钟视频。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/vision-dark.svg">
  <img src="assets/vision-light.svg" alt="三种尺寸的新图片和一分钟视频的首个 token 时间，以及下一个问题的首个 token 时间">
</picture>

### n-gram 表：SSD 还是内存

Flash-Next 可以把 27 GiB 的 n-gram 表留在 SSD 上，上面的图表就是这样测得的。使用 PCIe 3.0 时，与表在内存中相比，提示词读取最多慢 17 %，
回复速度相同，差别在各次运行的波动范围内。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ngram-dark.svg">
  <img src="assets/ngram-light.svg" alt="n-gram 表在 SSD 上和在内存中时，Flash-Next 的预填充与解码速度">
</picture>

> **早期开发阶段。**推理只在这一台电脑上测试过。Linux 版本可用 GCC 13 和 CUDA 13.0 编译，CPU 和 GPU 测试在容器中通过，但 Linux、
> 其他 Windows 版本和其他 GPU 上的推理尚未测试。Ada 上的质量测量尚未完成。[Ada 平台的执行与验证](docs/zh/precision/ada.md)
>
> 维护者没有其他硬件，时间也有限，因此欢迎提交在其他系统上的构建报告、正确性验证结果、基准测试结果和补丁。
> [如何提供帮助](CONTRIBUTING.zh-CN.md#其他贡献方式)

## 环境要求

- 支持 AVX2、FMA 和 F16C 的 x86-64 CPU。具备所需的 AVX-512 扩展时，引擎会使用相应的内核。
- NVIDIA Ada Lovelace（计算能力 8.9）或 Ampere（8.6）GPU，以及与构建 QwAda 时所用 CUDA 版本兼容的 NVIDIA 驱动。Ampere 是构建目标，在此分支上仍待运行验证。
- 从源码构建需要 CUDA Toolkit 13.0 或更新版本、CMake 3.24 或更新版本和 Ninja；Linux 使用 GCC 13 或更新版本，Windows 使用与 CUDA 兼容的 MSVC 工具集。CUTLASS 头文件是可选的，可加快 Qwen4 的提示词读取和图片编码。
- 服务器和 Python 工具需要 Python 3.10 或更新版本。系统内存须足以容纳放不进显存的专家权重。视频输入还需要 ffmpeg。

[平台与工具链详情](docs/zh/platforms.md)

## 快速开始

### 获取 QwAda

解压[发布归档](https://github.com/furluk/qwada/releases)，进入解压后的顶层目录，直接从[安装 Python 依赖](#安装-python-依赖)开始。运行要求见[发布归档](docs/zh/platforms.md#发布归档)。

若从源码构建，请按[安装指南](docs/zh/installation.md)操作。其中列出了 Ubuntu 24.04 和 Windows 11 所需的全部依赖及相应命令。可执行文件输出到 `bin/`。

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

### 设置模型

`qwada setup` 会打开一个页面，为你的机器写出配置文件。选择模型、槽位和上下文，查看它们占用多少 RAM 和 VRAM，然后让它下载模型并调优引擎。
最后它会给出启动服务器的命令。[设置向导](docs/zh/setup.md)

```sh
bin/qwada setup
```

接下来的两节是手动完成同样步骤的方法。

### 构建 Qwen4 模型包

下载 UD-IQ4_XS GGUF 分片和 BF16 视觉投影器。获取 BF16 张量及 MTP 草稿模型，然后构建 `.basalt` 模型包。请为下载文件和输出模型包留出磁盘空间。[模型文件指南](docs/zh/model-file.md#qwen4-35b-a3b-pack)

```
hf download unsloth/Qwen4-35B-A3B-GGUF UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf mmproj-BF16.gguf --local-dir models/qwen4-gguf
python tools/convert/mtp_fetch.py fetch --model qwen4-35b-a3b --part form --out models/qwen4-form
python tools/convert/mtp_fetch.py fetch --model qwen4-35b-a3b --part mtp --out models/qwen4-mtp
python tools/convert/convert.py --gguf models/qwen4-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mmproj models/qwen4-gguf/mmproj-BF16.gguf --form-source models/qwen4-form --mtp-source models/qwen4-mtp --out models/Qwen4-35B-A3B-UD-IQ4_XS-vl.basalt
```

### 启动服务器

两份配置都使用 GPU 0，模型路径相对于配置文件。标准配置运行 Qwen4-35B-A3B。

- **标准配置**使用默认的 8,192 token 上下文和平台内存设置。要启用图像输入，请在模型条目中添加 `"vision": "dynamic"`。[qwada_config.json](qwada_config.json)
- **调优配置**是维护者在 Windows 上为专用 RTX 4090 准备的配置：包含全部三个模型，四个并行槽位（每个最多 256K token，Mistral 为 1M）、动态视觉和 int8 KV。它采用负值显存预留，并启用会修改 NVIDIA 驱动全局设置的 `exclusive-cuda`。[example_tuned_qwada_config.json](example_tuned_qwada_config.json) · [内存与 GPU 共享](docs/zh/running.md#内存下限)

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
| 网页界面 | [http://127.0.0.1:8080/](http://127.0.0.1:8080/) | 服务器统计信息和设置 |
| OpenAI 兼容 API | `http://127.0.0.1:8080/v1` | `POST /v1/chat/completions`、`POST /v1/responses`、`GET /v1/models` |
| Anthropic 兼容 API | `http://127.0.0.1:8080` | `POST /v1/messages`、`POST /v1/messages/count_tokens` |

在 API 请求中使用 `"model": "qwen4-35b-a3b"`。`GET /v1/models` 会列出已配置的模型别名及其加载状态。
[配置参考](docs/zh/configuration/index.md) · [模型与路由](docs/zh/configuration/models.md)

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

- **运行：**[设置向导](docs/zh/setup.md)、[运行](docs/zh/running.md)、[速度测试](docs/zh/speedtest.md)、[配置](docs/zh/configuration/index.md)、[模型与路由](docs/zh/configuration/models.md)、
  [采样](docs/zh/configuration/sampling.md)、[图像来源](docs/zh/configuration/image-sources.md)、
  [诊断](docs/zh/configuration/diagnostics.md)、[qwada-probe](docs/zh/probe.md)、[平台](docs/zh/platforms.md)。
- **模型：**[模型](docs/zh/models/index.md)、[Flash-Next](docs/zh/models/qwen38-flash-next.md)、[Mistral 5 Nano](docs/zh/models/mistral5-nano.md)、
  [`.basalt` 文件](docs/zh/model-file.md)、[文件格式变更](docs/zh/basalt-file-changelog.md)。
- **速度：**[服务速度](docs/zh/benchmarks/serving.md)、[长上下文预填充与解码](docs/zh/benchmarks/long-context.md)。
- **质量：**[精度](docs/zh/precision/index.md)、[方法](docs/zh/precision/quality.md)。
- **构建与开发：**[安装](docs/zh/installation.md)、[构建与测试](docs/zh/building.md)、[新增模型](docs/zh/adding-a-model.md)、[社区实测](docs/zh/community.md)、
  [更新日志](docs/zh/changelog/index.md)、[贡献指南](CONTRIBUTING.zh-CN.md)。

## 致谢

我从 Adamant 创建了这个分支，希望提升自己那台较老工作站上的推理性能。Adamant 源自 Basalt，Basalt 则源自 Strata。
[Adamant](https://github.com/nixcat-dev/adamant) · [Basalt](https://github.com/jesdga95/basalt) · [Strata](https://github.com/Niko1221/Strata)

衷心感谢 Qwen、Mistral AI、Strata、Adamant、Basalt 和 Unsloth 的开发者。感谢你们出色的工作，也感谢你们以允许他人继续开发和使用的许可分享成果，让 QwAda 这样的项目成为可能。

- 两个 Qwen 模型均由 Qwen 团队发布。[Qwen3.8-Flash-Next（Qwen Community License 1.0）](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE) · [Qwen4-35B-A3B（Apache 2.0）](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE)
- Mistral AI 发布了 NemoChonk Nano 95B-A7B Preview，采用附带商业条款的修改版 MIT 许可证；Basalt 发布了该模型包，以及本移植所改编的引擎代码。[检查点](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) · [模型包](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt)
- Unsloth 发布了测试模型包所用的 UD-IQ4_XS GGUF。[Unsloth 的 Hugging Face 页面](https://huggingface.co/unsloth)
- [ggml 和 llama.cpp](https://github.com/ggml-org/llama.cpp)：被提取到 `src/` 中的量化格式与 kernel（MIT，见 [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)）。

## 许可证

引擎采用 [MIT 许可证](LICENSE)。随附组件包含采用 Apache 2.0 许可证的代码，详见 [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)。
