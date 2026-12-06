# QwAda

[English](README.md)

QwAda 是一个在单台工作站上运行 Qwen 混合专家模型的本地推理引擎。它新增了对 **Qwen4-35B-A3B** 的支持，并针对 Ada Lovelace GPU 优化了推理。
QwAda 源自 [Adamant](https://github.com/nixcat-dev/adamant)，Adamant 源自 [Basalt](https://github.com/jesdga95/basalt)，
而 QwAda 源自 [Strata](https://github.com/Niko1221/Strata)。QwAda 也支持 **Qwen3.8-Flash-Next**。

开发和优化主要基于维护者的电脑，配置为 **NVIDIA GeForce RTX 4090**、**AMD Ryzen 9 3950X** 和 **128 GB DDR4 内存**。
维护者能接触到的其他硬件有限，用于测试的时间也有限。欢迎提交在其他系统上的构建报告、正确性验证结果、基准测试结果和补丁。
详见[贡献指南](CONTRIBUTING.zh-CN.md#其他贡献方式)。

> **状态：早期开发阶段。** Ada 移植可以构建，并在一块 RTX 4090 上通过其 Linux 测试套件，但数值质量和整体性能仍是未关闭的关口——见 [Ada 平台的执行与验证](docs/zh/precision/ada.md)。下面的性能数字是在一块卡上的开发性测试，不是维护者的官方基准数字。可能出现故障；标志、默认值和 pack 布局仍可能变化。保留 Linux 和 Windows 平台支持是一项移植要求。

放不进 VRAM 的专家驻留在系统 RAM 中，并且可以可选地使用第二块 GPU 作为对等专家层。
一台工作站就能运行大型 MoE 模型，对外提供 OpenAI 和 Anthropic 兼容的 API。

## 环境要求

- 支持 AVX2 的 Linux x86-64（存在 AVX-512 时会使用它），或 Windows 10 1903+ x64（[平台](docs/zh/platforms.md)）。
- 一块带 CUDA 13 的 NVIDIA Ada Lovelace（compute capability 8.9）或 Ampere（8.6）GPU。Ampere 尚未经过验证：sm_86 构建可以编译，但 Ampere 上的一致性、质量与性能仍待测量。
- CMake 3.24 或更新版本、GCC 13 或更新版本（Linux）、Python 3.10 或更新版本，以及足够的系统 RAM，用来存放放不进 VRAM 的专家。

## 快速开始

```sh
git clone <repository-url> qwada && cd qwada
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j                  # bin/qwada, bin/qwada-bench, bin/qwada-probe, bin/qwada-vision
pip install -r requirements.txt huggingface_hub
```

构建默认面向 sm_89，也支持 sm_86；`-DCMAKE_CUDA_ARCHITECTURES` 接受 `86`、`89` 或 `86;89`，其他值会被拒绝。下面结果所使用的工具链和测试调用方式记录在 [Ada 平台的执行与验证](docs/zh/precision/ada.md) 中，该页同时列出 Ampere 上仍未完成的工作。

**Flash-Next 测试模型包。** 下载可直接使用的 UD-IQ4_XS `.basalt` 文件。

```sh
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-UD-IQ4_XS.basalt --local-dir models
```

**Qwen4 测试模型包。** 下载 UD-IQ4_XS 分片和 BF16 视觉投影器，获取检查点张量及 MTP 草稿模型，再构建 `.basalt` 模型包。
详见[模型文件](docs/zh/model-file.md#qwen4-35b-a3b-pack)。

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" "mmproj-BF16.gguf" --local-dir models/qwen4-gguf
python tools/convert/mtp_fetch.py fetch --model qwen4-35b-a3b --part form --out models/qwen4-form
python tools/convert/mtp_fetch.py fetch --model qwen4-35b-a3b --part mtp --out models/qwen4-mtp
python tools/convert/convert.py --gguf models/qwen4-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    --mmproj models/qwen4-gguf/mmproj-BF16.gguf --form-source models/qwen4-form --mtp-source models/qwen4-mtp \
    --out models/Qwen4-35B-A3B-UD-IQ4_XS-vl.basalt
```

将以下示例保存为 `qwada_config.json`，保留已经获取的模型包对应的条目。两个条目都使用 GPU `0`，服务器每次加载一个模型。
详见[模型与路由](docs/zh/configuration/models.md)。

```json
{
  "version": 2,
  "models": [
    { "alias": "Qwen3.8-Flash-Next", "model": "models/Qwen3.8-FN-UD-IQ4_XS.basalt", "gpu": "0", "kv": "int8", "max-context": 262144 },
    { "alias": "Qwen4-35B-A3B", "model": "models/Qwen4-35B-A3B-UD-IQ4_XS-vl.basalt", "gpu": "0", "kv": "int8", "max-context": 1048576 }
  ],
  "engine": { "expert-cache": "auto", "prefill": "auto", "resident-experts": true, "ple-io": "ram" },
  "server": { "port": 8080 }
}
```

```sh
bin/qwada serve --config qwada_config.json
```

服务器默认监听 127.0.0.1。每一项设置：[配置](docs/zh/configuration/index.md)。更多示例：
[示例配置](docs/zh/configuration/examples.md)。

## Ada 上的实测

### 长上下文预填充与解码

开发性测试使用 Windows x64 Release 构建，测试机配备一块功耗限制为 **450 W** 的 RTX 4090、Ryzen 9 3950X 和
128 GB DDR4 内存。RTX 4090 专用于推理，关闭了 ECC。显示器由另一块小型 GPU 驱动，RTX 4090 的全部可用显存均留给推理。

**本地测试模型包的 Hugging Face 来源**

- `Qwen3.8-FN-UD-IQ4_XS.basalt` 由 Unsloth 的四个 UD-IQ4_XS GGUF 分片构建。[Qwen3.8-Flash-Next UD-IQ4_XS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-IQ4_XS)
- `Qwen4-35B-A3B-UD-IQ4_XS-vl.basalt` 由 Unsloth 的 UD-IQ4_XS GGUF 和 BF16 视觉投影器构建，并使用了 Qwen 原始检查点中的 BF16 张量及 MTP 草稿模型。[Qwen4-35B-A3B UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) · [视觉投影器](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/mmproj-BF16.gguf) · [Qwen 检查点](https://huggingface.co/Qwen/Qwen4-35B-A3B)

两种测试方法均使用 `qwada_config.json` 的 `engine` 部分：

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

### 早期开发实测

开发性测试，不是维护者的官方基准：一块功耗限制设为 **450 W** 的 RTX 4090，用 `tools/convert` 转换的 GSQ-RCO IQ3_S pack，int8 KV，expert cache auto——全部专家驻留在 17.4 GiB VRAM 和 29.4 GiB 页锁定 RAM 中，均不读自 SSD。

一项跨三个 fixture、两种提示词长度的 QwAda 对 Strata 实测开发对比记录在[对比报告](docs/zh/benchmarks/strata-comparison.md)中。

`qwada-bench` fixtures，MTP drafter 关 → 开：conv 115 → 190、struct 116 → 372、prose 116 → 169 tok/s（draft 接受率 69%、94%、60%）。这一差距来自不同内容的 drafting 接受率，而不是引擎速度。没有启用任何降低精度的选项（`--route-tail-skip`、`--route-prior`、`--relaxed-drafting` 均为关闭）。

## 模型

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| Packs | 默认 `Qwen3.8-FN-NVFP4-DQ6_K`，[Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | 由 Unsloth 的 GGUF 构建（[模型文件](docs/zh/model-file.md#qwen4-35b-a3b-pack)） |
| Context | 默认 8,192；`--max-context` 可设置 | 相同 |
| Drafting | pack 内置的 MTP drafter，开启；`--spec` 默认 8 | 相同 |
| Images | 支持 | 支持 |
| 指南 | [指南](docs/zh/models/qwen38-flash-next.md) | [指南](docs/zh/models/qwen4-35b-a3b.md) |
| 精度 | [精度](docs/zh/precision/qwen38-flash-next.md) | [精度](docs/zh/precision/qwen4-35b-a3b.md) |

所有模型对比：[模型](docs/zh/models/index.md)。

在 Ada 上，NVFP4 pack 经由整数 MMQ 路径运行，而不是原生 FP4 张量指令，因此其数值与 Blackwell 上的运行不同；IQ3_S、Q4_K 和 Q5_K 格式使用相同的 kernel。`Qwen3.8-FN-GSQ-RCO-IQ3_S` 是上述测量所用的量化，也是 24 GB 显卡的推荐起点。可以从 GGUF 在本地构建 pack，包括 drafter（[模型文件](docs/zh/model-file.md)、[Ada 上的精度](docs/zh/precision/ada.md)）。

## 文档

- **运行：**[运行](docs/zh/running.md)、[配置](docs/zh/configuration/index.md)、[模型与路由](docs/zh/configuration/models.md)、
  [采样](docs/zh/configuration/sampling.md)、[图像来源](docs/zh/configuration/image-sources.md)、
  [诊断](docs/zh/configuration/diagnostics.md)、[qwada-probe](docs/zh/probe.md)、[平台](docs/zh/platforms.md)。
- **模型：**[模型](docs/zh/models/index.md)、[Flash-Next](docs/zh/models/qwen38-flash-next.md)、
  [`.basalt` 文件](docs/zh/model-file.md)、[文件格式变更](docs/zh/basalt-file-changelog.md)。
- **质量：**[精度](docs/zh/precision/index.md)、[方法](docs/zh/precision/quality.md)。
- **构建与开发：**[构建与测试](docs/zh/building.md)、[新增模型](docs/zh/adding-a-model.md)、[社区实测](docs/zh/community.md)、
  [更新日志](docs/zh/changelog/index.md)、[贡献指南](CONTRIBUTING.zh-CN.md)。

## 致谢

- [Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)：模型本身。pack 依据 [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE) 发布，而非 QwAda 的 MIT 许可证。
- [unsloth](https://huggingface.co/unsloth)：pack 构建所基于的 UD 和 Q8_0 GGUF。
- IST Austria DAS Lab：GSQ-RCO 量化；请引用 [GSQ](https://arxiv.org/abs/2604.18556) 和 [RCO](https://arxiv.org/abs/2605.00649)。
- [NVIDIA](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4)：NVFP4 专家。
- [ggml 和 llama.cpp](https://github.com/ggml-org/llama.cpp)：被提取到 `src/` 中的量化格式与 kernel（MIT，见 [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)）。

## 许可证

引擎采用 [MIT 许可证](LICENSE)。随附组件包含采用 Apache 2.0 许可证的代码，详见 [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)。
