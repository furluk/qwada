# Mistral 5 Nano

[English](../../models/mistral5-nano.md)

Mistral 的 [NemoChonk Nano 95B-A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) 与任何模型一样用同一条命令运行：
`qwada serve PACK`。它支持什么：[模型](index.md)。舍入：[精度](../precision/mistral5-nano.md)。

## Pack

引擎直接读取 Basalt 发布的模型包，大小为 55.15 GiB：[jesdga/Mistral-5-Nano-Basalt](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt)。
QwAda 没有该模型的转换器。

```sh
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
```

权重采用 Mistral 修改版 MIT 许可证。商业使用条款请阅读检查点中的 `LICENSE.md`。

## 架构

架构 id 为 `mistral5`；代码位于 `src/models/mistral5`，改编自 Basalt。

- **残差：** 三个流，宽 3,072。每个子层读取它们归一化后的混合，再把更新写回。
- **子层：** 共 72 个，其中 32 个 DeltaProduct 混合层、8 个稀疏注意力层、28 个专家层和 4 个稠密 MLP。
- **DeltaProduct：** 线性注意力，每个 token 三次 Householder 步。其状态不随上下文增长。
- **稀疏注意力：** 索引器为之前的每个位置评分，注意力读取得分最高的 2,048 个。
- **专家：** 每层 512 个，top-10，没有 gate 矩阵，在 768 维的潜空间中计算。
- **草稿模型：** 官方发布的 MTP 块，最多连续生成三个草稿 token。它从编号最小的 65,536 个 token 以及对话最近用到的 4,096 个其他 token 中选择。
  每个草稿都由模型在整个词表上校验。

## 内存

- **系统内存：** 所有专家都留在锁页内存中，连同草稿模型的专家共 46.2 GiB。若 `--ram-reserve-mib` 之上没有这么多空闲内存，引擎会拒绝启动。
- **CPU 用的副本：** 若启动时另有 22.3 GiB 空闲内存，CPU 会得到专家输出矩阵的第二份副本，按列存放。大多数隐藏值为零，
  因此 CPU 只需读取用到的列。空间不足时 CPU 按行读取，速度较慢，但结果相同。
- **显存：** 先放 4.3 GiB 稠密权重和对话状态，剩余空间存放路由次数最多的专家的副本。`--expert-cache N` 设置副本数量，
  `--vram-reserve-mib` 调整留空的显存。没有副本的专家由 CPU 计算。
- **副本跟随对话：** 不超过 4,096 个 token 的读取会把复制进来的专家留在未使用专家的位置上，每个解码窗口旁最多再交换 16 个专家。
  专家的价值取决于近期的使用次数，以随附的排名为起点。草稿模型的专家始终保留。
- **上下文：** 每个注意力层每个位置占 528 字节注意力缓存和 132 字节索引键。`--kv` 可取 `fp8`（默认）或 `int8`，两者大小相同。

## 提示词

- **新增不超过 32 个 token** 时以解码窗口运行，部分专家由 CPU 计算。
- **33 到 4,096 个 token** 作为一块读取。每层只复制提示词选中的专家，同时由 CPU 计算只被少数 token 选中的专家。
- **更长的提示词**完全在 GPU 上读取：每块最多 4,096 个 token，每遍最多八块。每遍通过 PCIe 将所有没有显存副本的专家复制一次，
  约 32 GiB，因此这类读取至少需要这次复制的时间。
- **显存：** 分块读取会从专家的显存副本中借用空间，长读取最多 5 GiB，并在回复期间重新填满。若可借用的副本太少（`--expert-cache`），
  所有提示词都以解码窗口运行。

## 多个请求

使用 `--parallel` 时，正在生成的回复共用解码窗口，每个窗口最多 16 行。每个请求占一行；其余的行分给草稿 token，
条件是其被接受的概率抵得上多一行所增加的时间，该时间在服务器运行中测量。一行的结果与同一窗口中的其他行无关。
提示词逐个读取，期间其他回复会等待。

若请求重复、延续或修改了另一个槽位持有的对话，公共部分在显存内复制，只读取其余部分。修改过的对话从修改处之前的最后一个检查点继续（`--prompt-cache`）。

## 图像

`--vision dynamic` 在引擎内运行官方发布的图像编码器。其他 `--vision` 模式会被拒绝。

- **尺寸：** 图片保持宽高比，并缩小到每边最多 1,540 像素。每个 28 x 28 像素的单元格占一个 token，每行单元格另占一个：
  448 x 336 像素占 204 个，最多 3,080 个。`--vision-max-tokens` 可降低上限。
- **内存：** 编码器权重占用 3.1 GiB 锁页内存。运行时从专家的显存副本中借用最多 0.85 GiB，之后重新填满。
- **时间：** 每张图片都要通过 PCIe 传输一次权重，这决定了所需的最短时间。期间正在生成的回复会等待。
- **透明图片**按白色背景读取。

## Chat 格式

服务器自行生成 Mistral 的 v15 instruct 格式（`serve/models/mistral5.py`）；模型包中没有聊天模板。

- **思考：** 模型总是以 `[THINK]` 块开头。推理力度为 `low`、`high`（默认）或 `max`；`medium` 等同于 `high`，`none` 等同于 `low`。
  以 `reasoning_content` 传回的推理内容会保留在提示词中。
- **工具：** 调用格式为 `[TOOL_CALLS]name[ARGS]{json}`，一次回复可包含多个。强制的 `tool_choice` 会在思考结束后打开调用。
- **结构化输出：** `json_schema` 响应格式也会写入提示词的设置部分。

## 尚未实现

- 第二块 GPU。
