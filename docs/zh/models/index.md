# 模型

[English](../../models/index.md)

一个模型就是一个 `.basalt` 文件。两个 Qwen 模型使用同一个引擎适配器，并由模型包中的聊天模板选择各自的聊天格式。
多个模型条目可共用一个服务地址。[模型与路由](../configuration/models.md)

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
| --- | --- | --- | --- |
| 架构 id | `qwen4exp` | `qwen4exp` | `mistral5` |
| QwAda 基准测试所用模型包 | [Basalt 模型包仓库](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt)中的 `Qwen3.8-FN-UD-IQ4_XS.basalt` | `Qwen4-35B-A3B-UD-IQ4_XS-vl.basalt`，由 Unsloth 的 GGUF 和 Qwen 检查点张量构建（[模型文件](../model-file.md#qwen4-35b-a3b-pack)） | [Basalt 模型包仓库](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt)中的 `Mistral-5-Nano-Preview-MXFP4.basalt` |
| 层、专家 | 48 层（36 层 GDN，12 层 QSA）；每层 512 个专家，top-10 | 40 层（30 层 GDN，10 层 QSA）；每层 256 个专家，top-8 | 72 个子层（32 个 DeltaProduct，8 个稀疏注意力，28 个专家层，4 个稠密层）；每个专家层 512 个专家，top-10 |
| 上下文 | 默认 8,192；用 `--max-context` 设置 | 默认 8,192；用 `--max-context` 设置 | 默认 8,192；用 `--max-context` 设置 |
| Drafting | pack 内的 MTP drafter，默认开启；`--spec` 默认 8 | pack 内的 MTP drafter，默认开启；`--spec` 默认 8 | pack 内的 MTP drafter，默认开启；`--spec` 默认 4 |
| Chat、工具、思考 | 支持；`<tool_call>` 工具 | 支持；`<tool_call>` 工具；提示词由 Qwen 自己的 chat encoder 生成 | 支持；`[TOOL_CALLS]` 工具；提示词由服务器自己的编码器生成 |
| 推理力度 | `none`、`low`、`medium`、`high`、`max`（`high` = `max`）；数字会被拒绝 | `none`、`low`、`medium`、`high`、`max`（`medium` = `high`）；数字会被拒绝 | `low`、`high`、`max`（`none` = `low`，`medium` = `high`）；数字会被拒绝 |
| 图像 | `--vision dynamic`、GPU 编号或 `cpu` | `--vision dynamic`、GPU 编号或 `cpu` | `--vision dynamic` |
| 视频输入 | [支持](../configuration/video.md)，需要 ffmpeg | 支持，需要 ffmpeg | 不支持 |
| `--kv` | fp16（默认）、int8、q4_0、k8v4 | fp16（默认）、int8、q4_0、k8v4 | fp8（默认）、int8 |
| 卡 | 主卡加最多三张专家层卡 | 主卡；专家层卡未测试 | 仅主卡 |
| 层拆分 | 支持，需要匹配的卡，启动时定价 | 未测试 | 不支持 |
| 并行槽位 | 支持；每个槽位都会 drafting | 支持；每个槽位都会 drafting | 支持；每个槽位都会 drafting |
| 有损标志 | `--relaxed-drafting`、`--route-prior`、`--route-tail-skip`（关闭） | 相同的标志（关闭），未测试 | 无 |
| 空闲睡眠与唤醒 | 支持 | 支持；已在 Windows 上测试 | 支持；已在 Windows 上测试 |
| `qwada-bench --quality` | 支持 | 支持 | 不支持（[评分方式](../precision/mistral5-nano.md#与参考基准相比的质量)） |
| 指南 | [指南](qwen38-flash-next.md) | [指南](qwen4-35b-a3b.md) | [指南](mistral5-nano.md) |
| 精度 | [精度](../precision/qwen38-flash-next.md) | [精度](../precision/qwen4-35b-a3b.md) | [精度](../precision/mistral5-nano.md) |

此表描述引擎功能。维护者的推理测试使用 Windows 11 和一张 RTX 4090。多 GPU 和原生 Linux 的测试范围另见[平台指南](../platforms.md)。

`src/models/builtin.cpp` 里的 adapter 注册表就是引擎能运行的架构清单；模型自己的代码放在 `src/models/<model>` 下
（[新增模型](../adding-a-model.md)）。
