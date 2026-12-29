# 长上下文预填充与解码

[English](../../benchmarks/long-context.md)

开发性测试使用 Windows x64 Release 构建，测试机配备一块功耗限制为 **450 W** 的 RTX 4090、Ryzen 9 3950X 和
128 GB DDR4 内存。RTX 4090 专用于推理，关闭了 ECC。显示器由另一块小型 GPU 驱动，RTX 4090 的全部可用显存均留给推理。

这些测试每次只处理一个请求，引擎设置见下文。服务器处理一个和四个请求时的速度见[服务速度](serving.md)。

## 模型包

- `Qwen3.8-FN-UD-IQ4_XS.basalt` 由 Unsloth 的四个 UD-IQ4_XS GGUF 分片构建。[Qwen3.8-Flash-Next UD-IQ4_XS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-IQ4_XS)
- `Qwen4-35B-A3B-UD-IQ4_XS-vl.basalt` 由 Unsloth 的 UD-IQ4_XS GGUF 和 BF16 视觉投影器构建，并使用了 Qwen 原始检查点中的 BF16 张量及 MTP 草稿模型。[Qwen4-35B-A3B UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) · [视觉投影器](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/mmproj-BF16.gguf) · [Qwen 检查点](https://huggingface.co/Qwen/Qwen4-35B-A3B)

## 设置

两种测试方法均使用以下设置。

```text
--vram-reserve-mib -550 --exclusive-cuda --prefill auto
--conversation-cache-mib 8192 --conversation-cache-slots 4 --resident-experts
--prefill-cpu-share 0.45 --pool-workers 16 --pool-affinity auto
--adapt-every 1 --adapt-swaps 160 --adapt-decay 0.85
```

两种方法均额外使用 `--gpu 0 --kv int8 --spec 8 --ple-io ram --prompt-cache 0`，启用弹性 KV 和自动专家缓存容量。
每行是在同一个已加载模型的进程中测得的三次平均值，测试期间启用专家缓存自适应。
速率根据引擎的预填充和解码计时计算，模型加载和预热时间不计入。

## 引擎直接计时

每个会话先用 16,384 个 token 的提示词预热，再生成 32 个 token。首次计时请求前，GPU 的 SM 时钟
达到 2,730–2,745 MHz。计时提示词通过重复该模型的 `prefill.ids` 测试样本正文构成，随后贪心解码 128 个 token，
并通过 `--eos-ids 2147483647` 关闭遇到序列结束符时的停止行为。

| 模型 | 上下文上限 | 提示词 token 数 | 预填充（秒） | 预填充（token/秒） | 长提示词后解码（token/秒） |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next | 256K | 261,888 | 34.26 | 7,646 | 158.3 |
| Qwen4-35B-A3B | 256K | 261,888 | 18.53 | 14,131 | 279.4 |
| Qwen4-35B-A3B | 512K | 524,032 | 39.62 | 13,230 | 238.2 |
| Qwen4-35B-A3B | 1M | 1,048,320 | 89.06 | 11,782 | 150.3 |

## `qwada-bench`

内置基准测试使用 `-t conv,struct,prose -r 4 --seed 1`，第一轮用于 GPU 预热，取第 2–4 轮的平均值。
按表格顺序，`-p` 分别设为 `257722`、`257711`、`515714` 和 `1031719`，以匹配上表的实际长提示词长度。
解码列测量各上下文上限下 `conv`、`struct` 和 `prose` 测试样本各自的独立提示词。

| 模型 | 上下文上限 | 预填充（token/秒） | Conv 解码（token/秒） | Struct 解码（token/秒） | Prose 解码（token/秒） |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next | 256K | 7,512 | 109.0 | 203.6 | 114.0 |
| Qwen4-35B-A3B | 256K | 14,073 | 323.8 | 472.0 | 292.5 |
| Qwen4-35B-A3B | 512K | 13,148 | 295.1 | 429.6 | 259.0 |
| Qwen4-35B-A3B | 1M | 11,750 | 292.9 | 432.4 | 259.4 |
