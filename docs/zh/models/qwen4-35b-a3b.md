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

模型包自带的 MTP 草稿模型来自检查点。它的专家使用 Q2_0，草稿输出头覆盖 106,056 个 token。
`--spec` 与 `--draft-threshold-scale` 的作用与 Flash-Next 相同。

要使用 DFlash2，请将 RadixArk 检查点的 `config.json` 和 `model.safetensors` 下载到同一目录，并将该目录传给服务器。[RadixArk Qwen4-35B-A3B-DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

```sh
qwada serve PACK --dflash2 /path/to/checkpoint
```

用 `--exp dflash_quant=N` 选择加载时要打包成 Q4_K 的草稿权重。所有模式都读取同一个 BF16 检查点。

| N | Q4_K 权重 |
| --- | --- |
| 0 | 无 |
| 1（默认） | FFN 的 gate、up 和 down |
| 2 | 模式 1 加上上下文投影、Q/K/V、注意力输出和卷积系数投影 |
| 3 | 模式 2 加上候选选择器的两个码本 |

所有模式的草稿 KV 和选择器隐层投影都保留 BF16。目标模型验证每个提案。此选项不影响 DMTP。

DFlash2 使用一个目标模型阶段，并支持[并行槽位](../running.md#并发请求--parallel-n)。`--spec` 将验证窗口宽度的上限设为 2 到 8，默认为 8。
每轮草稿提议整个块，受上限以及回复和上下文剩余长度的限制。每个提议带有一个置信度：它在选择器候选分数中所占的份额。
DFlash2 和 DMTP 按置信度学习接受率，只要前缀的联合接受概率达到阈值，就继续验证该前缀。
阈值为近期窗口中每毫秒提交的 token 数与每多验证一个 token 所增加的毫秒数之积，上限为 0.7，
防止一次耗时过长的宽窗口使所有草稿都失去验证机会。近期窗口宽度变化太小而无法估算开销或估算值非正时，阈值为 0.3。
连续 5 个含草稿窗口的首个提议被拒后，在单 token 解码与草稿之间交替，直到某个含草稿窗口被接受。
目标模型验证每个保留的提议。窗口宽度可能影响[舍入结果](../precision/qwen4-35b-a3b.md)。
草稿模型使用 2,048 个 token 的 BF16 KV 窗口，并共享目标模型的嵌入。它只计算目标输出头中的以下行：MTP 草稿词表的 40,282 个基础行；
其 65,774 个新增行，仅在出现其中某个 token 后的 32 个窗口内计算；以及请求中不在该词表内的 token 的最多 512 行，先取提示词中最近的 384 个，
再按回复中出现的顺序添加。n-gram 表在磁盘上时，下一次验证要等待读取提议 token 的行；`--ple-io ram` 可避免这一等待。
目标模型沿用 `--kv` 设定的格式。

要试用 DMTP 文本解码，请将其 `config.json` 和 `model.safetensors` 下载到单独的目录，并通过 `--dflash2` 指定该目录。
目标模型包须包含原生 MTP。MTP 提议第一个 token，DMTP 检查点再并行提议最多六个 token。
[Piggy12 Qwen4-35B-A3B DMTP](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp)

```sh
qwada serve PACK --dflash2 /path/to/dmtp-checkpoint
```

DMTP 也支持[并行槽位](../running.md#并发请求--parallel-n)。每个槽位保留自己的文本前缀，每个 token 占 4 KiB 显存；
前缀放不下的槽位单独回退到原生 MTP。DMTP 在加载时将大投影矩阵量化为 Q4_K，并与 DFlash2 计算相同的输出头行。窗口规则按 MTP 提议的概率评估它，其接受率与块内提议分开学习。

可设置 `--exp dmtp_min_prob=0.9`，尝试在首个提议概率较低时跳过 DMTP 的并行提议。
原生 MTP 给出的概率低于该阈值时，窗口只保留原生提议供验证。默认值为 0（关闭）。
这可能节省散文生成时的草稿耗时，但也可能错过一些原本能被接受的较长前缀。

目标模型的 `--max-context` 可以超过 DMTP 的位置上限。DMTP 的八行查询块必须全部落在检查点的
`max_position_embeddings` 和引擎支持的 262,144 个位置之内。超出范围、缓存恢复后缺少完整前缀或请求包含图片时，
引擎每个窗口只使用一个原生 MTP 提议。支持 CUDA 虚拟内存管理时，全注意力层的 KV 和临时缓冲区按需扩展，
较短的后续请求会释放多余的显存。
如需在切换对话时保留完整文本前缀，请启用 [`--exp dmtp_cache=1`](../running.md)。

## 图像和视频

编码器是 Flash-Next 的，输出宽 2048，两个模型的图像处理器也相同。默认每张图像占 64 到 4096 个图像 token；
`--vision-max-tokens` 可提高上限（处理器自身的上限是 16,384）。
视频见[视频](../configuration/video.md)。
