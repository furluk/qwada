# Qwen4-35B-A3B 精度

[English](../../precision/qwen4-35b-a3b.md)

Qwen4-35B-A3B 在哪里舍入。方法与参考基准：[质量](quality.md)。指南：[Qwen4-35B-A3B](../models/qwen4-35b-a3b.md)。

它以自己的宽度运行 Flash-Next 的 kernel：每个阶段的舍入与 [Flash-Next](qwen38-flash-next.md#各阶段的舍入) 相同，
本页只说明不同之处。下文数据来自 Qwen4 在 Adamant 中初次适配时的测量，使用功耗限制为 450 W 的 RTX 4090。模型的隐藏宽度为 2048，包含 4 条超连接流，40 层（30 层 GDN，10 层 QSA），
256 个专家，top-8。

## 质量

对照 [BF16 参考基准](quality.md#bf16-参考基准)：100 个 chunk，T 3，int8 KV，常驻专家，经 decode 路径。
被打分的行上基准 PPL 为 7.5257。

| 相同的 UD-IQ4_XS 权重 | PPL | 平均 KLD | top-1 一致 |
|---|---|---|---|
| llama.cpp（`llama-perplexity --kl-divergence`） | 7.5792 | 0.0666 | 89.84% |
| Adamant 模型包 | 7.5865 | 0.0637 | 89.91% |

prefill 与长上下文检查尚未完成。

## Prompt 专家

每 chunk 6,144 token 起，路由专家改走融合 int8 kernel（v2）而不是 MMQ：激活与 H 每 32 值 int8，与
[Flash-Next](qwen38-flash-next.md#各阶段的舍入) 相同。Q4_K 的 min 在每 32 值多出一项：min 乘以该处的 d_x 与 H 码值之和。
相对 FP64 参考，`prefill_fused_iq_test` 给出与 MMQ 相同的相对 RMS 误差 1.442e-2；融合与 MMQ 的输出相差 3.4e-4。更短的
chunk 仍走 MMQ。bench fixture 上的贪心输出不变；在 16K 与 40K 的读取上从第五个 token 起改变，两种都连贯。BF16 质量对比
待完成。

## UD-IQ4_XS pack

| Tensor | 格式 |
|---|---|
| 路由专家 | gate 与 up 为 IQ4_XS，down 为 Q4_K，逐字节沿用 GGUF 的块 |
| 共享专家、QSA 投影、GDN out | Q8_0 |
| GDN qkv 与 gate | Q5_K，由 GGUF 合并的 `attn_qkv_gate` 拆出 |
| 路由器、共享专家的 gate | BF16：GGUF 的 F32 值，每个都恰好是一个 BF16 值 |
| Indexer、PLE key 与 value | 按存储的 BF16 |
| 超连接矩阵、GDN alpha 与 beta | BF16：checkpoint 的原始值（`--form-source`），在 GGUF 的 Q8_0 与 Q6_K 值与其一致时采用 |
| Token embedding、输出头 | Q5_K、Q6_K |
| N-gram 表 | IQ4_NL，按下载所附 |

没有 `--form-source` 时，转换器会拒绝 GGUF 中量化的超连接与 GDN alpha、beta tensor，除非给出 `--compat-bf16`；那样会改为
转换它们的量化值。

## 头

- **验证头：** 精确。筛选 Flash-Next Q6_K 头的 2-bit 副本只为 2560 宽的行构建，因此近似尾部
  （[Flash-Next](qwen38-flash-next.md#两阶段验证头)）不适用。
- **MTP 头：** 主头中 MTP 草稿词表的对应行，精确打分，同样不用 2-bit 副本。

## 目标模型验证

目标验证器决定保留哪些提议。在初次验证的提示词上，贪心输出与 `--spec 0` 一致。使用 UD-IQ4_XS 模型包和 FP16 KV 复测时，
MTP 和 DFlash2 在结构化样本和 16K 样本上与单 token 解码一致，对话和散文样本则出现差异。验证窗口宽度不同可能改变目标模型的舍入结果。

DFlash2 的服务策略可在连续拒绝期间使用单 token 验证。每个保留行仍会更新草稿 KV，使恢复探测使用当前上下文。
使用 INT8 目标模型 KV 时，策略的变化若改变了验证宽度，可能导致对话样本的贪心输出出现差异。

DFlash2 在第 20、24、28、32 和 36 层（从零开始编号）的输入处采集注意力超连接的混合结果。
草稿模型的权重、中间结果和 KV 使用 BF16，累加使用 FP32。每个草稿位置会对目标输出头得分最高的 16 个候选重新排序。
每个候选都必须与目标验证器的选择一致。提交验证窗口时，只有保留行会写入草稿 KV。恢复目标模型快照时，草稿上下文由后续的目标模型行重建。
整个草稿窗口按草稿数量分别捕获到一个 CUDA 图中：位置和锚点是设备标量，滑动注意力使用固定的分块数，因此启动图不会改变任何算术运算。
草稿投影使用每个输出通道一个 warp 的核，以 FP32 累加并只在写回时舍入为 BF16，因此其归约顺序与库矩阵乘法不同。

在 RTX 4090（450 W）上，使用 UD-IQ4_XS 权重和 INT8 目标模型 KV，以 BF16 为基准进行 100 个分块的教师强制解码评测。
MTP 和 DFlash2 的逐行结果完全一致，PPL 为 7.59926（BF16 基准为 7.52568），平均 KLD 为 0.064408，top-1 一致率为 89.92%。
