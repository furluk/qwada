# Qwen4-35B-A3B

[English](../../models/qwen4-35b-a3b.md)

与任何模型一样用同一条命令运行：`basalt serve PACK`。它支持什么：[模型](index.md)。舍入：
[精度](../precision/qwen4-35b-a3b.md)。

架构是 Flash-Next 的（`qwen4exp`），宽 2048，共 40 层、每层 256 个专家，top-8。
[Flash-Next 指南](qwen38-flash-next.md)同样适用；本页只说明不同之处。

## Pack

没有发布的 pack。一个 pack 由 Unsloth 的 UD-IQ4_XS GGUF、它的视觉 projector、checkpoint 的 BF16 原始值及其 drafter 构建：
[模型文件](../model-file.md#qwen4-35b-a3b-pack)。pack 为 31.5 GiB，其中路由专家 16.3 GiB，n-gram 表 10.7 GiB。

## 内存

在 24 GB 的卡上，专家缓存能容纳全部路由专家，直到长上下文的 KV 占用其中一部分（弹性 KV）；此后自适应层把被路由最多的
专家搬回。n-gram 表从文件或内存读取（`--ple-io`），与 Flash-Next 相同。

## Chat 格式

提示词由 Qwen 自己的 chat encoder（`serve/models/qwen4_encoding.py`）生成；当 pack 的模板把关闭思考写成 `<think></think>`
时选用它。`--chat-template` 则改为渲染 Jinja 模板。推理力度与思考开关：[采样](../configuration/sampling.md#思考)。

## Drafting

drafter 来自 checkpoint：专家为 Q2_0，draft head 覆盖 106,056 个 token 的 draft 词表。输出与普通解码完全相同。`--spec` 与
`--draft-threshold-scale` 的作用与 Flash-Next 相同。

## 图像

编码器是 Flash-Next 的，输出宽 2048，两个模型的图像处理器也相同。默认每张图像占 64 到 4096 个图像 token；
`--vision-max-tokens` 可提高上限（处理器自身的上限是 16,384）。
