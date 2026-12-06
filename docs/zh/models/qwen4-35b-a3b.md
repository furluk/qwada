# Qwen4-35B-A3B

[English](../../models/qwen4-35b-a3b.md)

与任何模型一样用同一条命令运行：`qwada serve PACK`。它支持什么：[模型](index.md)。舍入：
[精度](../precision/qwen4-35b-a3b.md)。

架构是 Flash-Next 的（`qwen4exp`），宽 2048，共 40 层、每层 256 个专家，top-8。
[Flash-Next 指南](qwen38-flash-next.md)同样适用；本页只说明不同之处。

## Pack

快速开始中的基准测试模型包在本地构建，使用 Unsloth 的 UD-IQ4_XS GGUF 和视觉投影器，以及检查点的 BF16 原始张量和草稿模型。
模型包约为 31.5 GiB，其中路由专家占 16.3 GiB，n-gram 表占 10.7 GiB。[构建模型包](../model-file.md#qwen4-35b-a3b-pack)

## 内存

KV 缓存增长时，弹性 KV 可借用专家槽位，自适应缓存会优先保留路由次数最多的专家。
GPU 可容纳的专家数量取决于模型包、上下文和可用显存。n-gram 表可从磁盘读取，也可用 `--ple-io ram` 预加载到内存。

## Chat 格式

提示词由 Qwen 自己的 chat encoder（`serve/models/qwen4_encoding.py`）生成；当 pack 的模板把关闭思考写成 `<think></think>`
时选用它。`--chat-template` 则改为渲染 Jinja 模板。推理力度与思考开关：[采样](../configuration/sampling.md#思考)。

## Drafting

drafter 来自 checkpoint：专家为 Q2_0，draft head 覆盖 106,056 个 token 的 draft 词表。输出与普通解码完全相同。`--spec` 与
`--draft-threshold-scale` 的作用与 Flash-Next 相同。

## 图像

QwAda 尚未实现 Qwen4-35B-A3B 的视频输入。

编码器是 Flash-Next 的，输出宽 2048，两个模型的图像处理器也相同。默认每张图像占 64 到 4096 个图像 token；
`--vision-max-tokens` 可提高上限（处理器自身的上限是 16,384）。
