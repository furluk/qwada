# 质量如何测量

[English](../../precision/quality.md)

QwAda 在同一段文本上把模型对照一个全精度参考打分，走的是生成 token 的 decode 路径。
[Qwen3.8-Flash-Next](qwen38-flash-next.md) 就是这样打分的。

## 门槛

`qwada-bench --quality` 运行门槛。`tools/ppl_gate.py` 对照构建好的 engine 离线运行它（[命令](#复现参考基准)）。

- **文本：** wikitext-2，每个 chunk 512 个 token。每个 chunk 的前 256 个 token 做 prefill。
- **打分的行：** 第 256 到 510 行，经 decode 路径、按 `--quality-t`（默认 3）的验证窗口进行。窗口的 token 就是参考文本，
  所以不使用草稿的输出。
- **参考：** llama.cpp 的 KL 散度基准文件（`--kl-divergence-base`）。
- **KLD** 是在全词表上计算的 KL(base || test)，取自 fp32 log-softmax，以 double 求和。基准 log 概率为 -16 或更低的项
  被跳过，会略微低估。
- **报告：** PPL、平均 KLD（表中另外给出中位数与 p99）以及 top-1 一致率。
- **长度：** 快速检查用 20 个 chunk。改动了数值就需要 100 个。
- **覆盖：** 256-token 的 prefill 半段走 MMQ prompt 路径。门槛既不到达长 chunk 的 prompt 路径，也不到达跨卡切分的
  prompt；两者单独测量（[Flash-Next prefill](qwen38-flash-next.md#prefill)）。
- **确定性：** 固定专家层级并关闭 PCIe 动态调整后，同一构建的两次运行逐行一致（见[贪心一致性](#贪心一致性)）。

### 对照整段对话

`--kld-base` 也接受 safetensors 格式的对话参考，例如
[jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2) 中的文件。[Mistral 5 Nano](mistral5-nano.md) 就是这样打分的。

```sh
qwada-bench --model PACK.basalt --quality 417 --quality-t 16 --kld-base ref_assistant.safetensors
```

- **文本：** `--quality N` 从文件中均匀选取 N 个对话。每个对话 prefill 到第一个助手行为止。上下文按最长的对话设定，除非在 `--` 之后
  给出 `--max-context`。
- **打分的行：** 助手所写 token 对应的行。对话的其余部分会解码，但不打分。
- **KLD** 涵盖参考为该行保存的 token，其他所有 token 合并为一项。
- **PPL** 涵盖下一个 token 在已保存 token 之中的行。

KLD、top-1 一致率和 ln(PPL / 基准) 的误差来自对整个 chunk 或对话重复抽样 2,000 次。

## BF16 参考基准

每个分数都对照原始模型的 BF16：

| 模型 | 基准 | 基准 PPL |
| --- | --- | --- |
| Qwen3.8-Flash-Next | unsloth 的 BF16 GGUF 经 `llama-perplexity`（llama.cpp 提交 436f6f89e），100 个 512 chunk，`-b 8192 -ub 8192` | 3.2749（在被打分的行上是 3.2733） |
| Qwen4-35B-A3B | unsloth 的 BF16 GGUF 经 `llama-perplexity`（llama.cpp 提交 0a06981），100 个 512 chunk，`-b 8192 -ub 8192` | 7.5364（在被打分的行上是 7.5257） |

官方 Flash-Next pack 对照这个基准的分数列在其
[Hugging Face 页面](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt#quality) 上。该门槛是 100 个 chunk、T 3、
int8 KV、专家常驻、层级固定。

量化过的基准不是参考。llama.cpp 自己的 Q8_0 GGUF 会带上它自己的舍入，所以每个 pack 对照 Q8_0 基准都比对照 BF16 高
0.003 到 0.010 KLD（见 [Flash-Next](qwen38-flash-next.md#摘要)）。

数值改动：与上一构建并列报告 PPL、平均 KLD 与 top-1。逐位中性的改动：展示贪心一致性。

## 专家分配与质量

随着 KV 缓存增长或引擎将专家调入显存，GPU 驻留情况可能发生变化。内存中的专家
也可以流式传输到 GPU 上计算。对于相同的权重和输入，CPU 和 GPU 内核的舍入可能
不同。对某一行而言，任一方都可能更接近 BF16。仅凭贪心续写发生变化很难判断质量。

- 调度改动若保持专家分配和算术不变，固定各层级并检查贪心一致性。
- 在已验证的实现之间重新分配计算时，用配对输入将两种分配方案分别与 BF16 比较。
  报告 PPL、KLD、top-1 一致率及其差异的不确定性。测试有代表性的缓存大小和
  受影响的提示长度。在质量相当的方案中优化吞吐率。结果不明确时无法据此认定等效。
- 若改变了量化或算术，运行内核一致性测试和完整的 100 个 chunk 质量门槛。
  长提示预填的执行方式发生变化时，另行测试该路径。

测试[不同的 QKV 归约顺序](../benchmarks/gdn-reductions.md)时，固定专家分配并确认
实际运行的内核。让两条路径使用相同的后续文本。首选 token 发生变化反映预测分歧。
困惑度衡量对文本的预测能力，相对于 BF16 的 KL 散度衡量与参考分布的接近程度。
在等效性测试前确定可接受的质量损失。

[配置调优工具](../probe.md#调优服务配置)可以扩大 Flash-Next 单分块使用混合预填的范围。
原本由融合 GPU 路径处理的行改用现有 CPU 和分组 GPU 内核，权重格式保持不变。
配对文本评分见[长提示对比](../benchmarks/hybrid-prefill.md#专家分配与质量)。
专家分配和自适应交换也可能改变解码期间的舍入。调优工具的贪心检查和
耗时阈值无法证明与 BF16 参考的质量一致。

## 贪心一致性

先固定放置，否则在 CPU 池与 GPU 之间移动的专家会舍入不同：`--adapt-swaps 0 --peer-adapt-swaps 0`、固定的
`--expert-cache N`，以及固定的对等层级。使用 `--exp pcie_balance=0` 关闭根据耗时调整 PCIe 分配比例的功能。

强制窗口一致性（同样的窗口宽度必须给出同样的行）：

```sh
for width in 1 3 7; do
    python3 tools/ppl_gate.py --model PACK.basalt --engine-bin bin/qwada --base flashnext-bf16-base.kld \
        --chunks 20 --t "$width" --out "gate-t$width" --spec 8 --expert-cache N \
        --kv int8 --resident-experts --prefill auto --gpu 0 --exp pcie_balance=0
done
python3 tools/ppl_gate.py --diff gate-t1/rows.tsv gate-t7/rows.tsv
```

MTP 开与关，逐 token：每种配置一个 engine 会话，通过 `--serve`：

```sh
spec=0  # repeat with spec=7
bin/qwada --serve --model MODEL.basalt --spec "$spec" --expert-cache N --prefill auto --kv int8 \
    --vram-reserve-mib 700 --resident-experts --gpu 0 --max-context 8192 \
    --adapt-swaps 0 --peer-adapt-swaps 0 --exp pcie_balance=0,concur9_logit_hash=1
```

`READY` 之后，stdin 上的 `GEN 256 temperature=0 ID,ID,...` 返回 `T ID` 行，并以 `DONE` 结束；`QUIT` 结束会话。
stderr 上的 `LH` 行是哈希行。按位置比较，并按位置匹配行。

### DFlash2 对话恢复

为了单独检查草稿模型，恢复同一个目标模型检查点，按关、开、开、关的顺序切换草稿恢复，重复两轮。
对照组跳过草稿缓存上传。比较贪心解码输出的 token ID 和相同位置上目标模型的 logits 哈希值。
开发测试使用功率上限为 450 W 的 RTX 4090，将 n-gram 表放在内存中，固定专家分布，每次生成 96 个 token。
Qwen4 的提示词长度为 106,496，Flash-Next 为 40,960。每个提示词的八次输出完全一致，
所有共有位置的哈希值也一致。这项检查仅覆盖恢复后的解码。

另一次测试中，切换对话后从内存恢复 Flash-Next，与重新预填相比，24 个输出 token 中最后两个不同。
禁用草稿恢复后也出现了相同差异。两个版本在这六次请求中生成的 144 个 token 逐一相同。

### DMTP 对话恢复

开发测试使用功率上限为 450 W 的 RTX 4090 和 32,768 个 token 的 Qwen4 文本提示词，
将 n-gram 表放在内存中，固定专家分布。预热后，按上文的顺序交替使用原生 MTP 和恢复的 DMTP，
从同一检查点恢复八次。每次贪心解码的 96 个输出 token 以及 100 个共有位置的目标模型 logits 哈希值均一致。
另一次测试使用 40,989 个 token 的提示词，切换对话并从内存恢复后，24 个输出 token 和 28 个目标模型
logits 哈希值也与切换前完全一致。

### 专家镜像检查

在 450 W 的 RTX 4090 上进行的开发对比使用 20 个 WikiText-2 分块、每次验证 3 个 token、
INT8 KV、常驻 RAM 的 n-gram 表和自适应专家交换。每个模型对 5,100 个目标 token 打分。
在以下条件下，[`expert-mirror`](../configuration/index.md) 的 compact 和 full 模式生成了完全相同的评分文件。

- Qwen4 UD-IQ4_XS 使用 4,615 个 GPU 专家槽位，通过 `--exp pcie_balance=0` 固定 CPU/GPU 分工。
  PPL 为 7.4568，平均 KL 散度为 0.06250，与 BF16 的 top-1 一致率为 89.84%。
- Flash-Next UD-IQ4_XS 使用 7,587 个 GPU 专家槽位。文本 PPL 为 2.267426。由于缺少 Flash-Next 的 BF16 logits，
  仅比较目标 token 的对数概率和首选预测。

开启自动 PCIe 均衡后，测得的带宽会影响专家在哪个设备上计算。不同设备的舍入方式不同，
因此即使权重字节完全相同，贪心生成的结果也可能有所不同。

## 复现参考基准

Flash-Next 基准（模型放不进 RAM 与 VRAM，所以专家从磁盘流式读取）：

```sh
llama-perplexity -m Qwen3.8-Flash-Next-BF16-00001-of-00008.gguf -f wikitext-2-raw/wiki.test.raw \
    --kl-divergence-base flashnext-bf16-base.kld -c 512 -b 8192 -ub 8192 --chunks 100 -ngl 99 --n-cpu-moe 99 -t 16
```

对照它给 pack 打分：用同一条命令再加上 `-m PACK.gguf --kl-divergence`。
