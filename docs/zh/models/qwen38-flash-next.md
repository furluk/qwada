# Qwen3.8-Flash-Next

[English](../../models/qwen38-flash-next.md)

用与任何模型相同的命令运行：`qwada serve PACK`。它支持什么：[模型](index.md)。舍入与质量：
[精度](../precision/qwen38-flash-next.md)。

## Pack

QwAda 基准测试使用 `Qwen3.8-FN-UD-IQ4_XS.basalt`。[上游模型包仓库](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt)也提供使用下列 `Qwen3.8-FN-` 后缀的模型包。

- `NVFP4-DQ6_K` 和 `NVFP4-DQ8` 都使用 NVIDIA 的 NVFP4 专家，稠密投影分别采用 Q6_K 和 Q8_0。
  上游实测中，DQ8 的 KLD 更低，解码速度也更慢。[精度实测](../precision/qwen38-flash-next.md#6-bit-稠密投影)
- `UD-IQ1_S`、`UD-IQ1_M`、`UD-IQ2_XS`、`UD-IQ3_XXS`、`UD-IQ4_XS`、`UD-Q4_K_XL`、`UD-Q5_K_XL`、`UD-Q6_K_XL` 和 `Q8_0`：Unsloth 的 GGUF 类型。
- Unsloth 的 `UD-IQ1_S` GGUF 按原样转换（70.4 GB）。其中一层的 gate 行是 IQ2_S、up 行是 IQ2_XXS；每一层都与其他
  UD pack 跑相同的快速 kernel。

大小以卡上为准。布局以及如何自己构建 pack：[模型文件](../model-file.md)。

## 内存

- **上下文：** `--max-context`，默认 8,192。KV 缓存随它增长。`--kv fp16`（默认）、`int8`（VRAM 减半）、`q4_0`
  和 `k8v4` 用精度换 VRAM（[精度](../precision/qwen38-flash-next.md#实测成本)）。
- **专家：** 主卡的缓存持有被路由最多的那部分，其余在系统 RAM，自适应层随会话变化搬动它们
  （[自适应层](../configuration/adaptive.md)）。
- **RAM：** 在 RAM 副本之前，每个槽位的 checkpoint 块被分配，页锁定提示词缓冲的 RAM 被留出：最大块上的 PLE 行、
  一层拆分的交接、提示词拆分的权重、交接和 staging，以及每轮 checkpoint 复制所经过的缓冲。每个缓冲创建时就占住自己的
  RAM；没有缓冲占用的部分在补充之前先还回去。副本之后在驱动页跟踪之外留出 `--ram-reserve-mib`（专家留在 SSD 时打印
  `RAM floor X GiB of N GiB free`）。
- **卡：** 主卡之后的每张卡都是专家层，最多三张。匹配的卡可以改为拆分各层（[GPU](../configuration/gpus.md)）。
- **弹性 KV：** `--max-context` 超过 32,768 时（且未使用 `--vram-elastic` 或层拆分），每个会话
  在启动时为它的前 32,768 个 cell 提供后端。请求需要更多 cell 时从专家缓存借，不需要时还回。被它们挤出的专家在 RAM
  中保有副本：出借槽位自己的副本，或在读 prompt 的同时从文件复制的一份。空闲会话的 KV 在 15 秒后移到 RAM。启动行
  `elastic KV: ...` 给出具体数字。使用 `--kv-resident N` 时，会话的 K/V 占用到 N 个 cell 后不再增加 VRAM，其余从 RAM
  读取；索引键仍随会话增长。`--kv-resident auto` 让 N 随负载变化：每个工作中的会话 20,480 个 cell，专家留有空闲 VRAM
  时更多。VRAM 不足时最大的 K/V 先缩小，无需复制。全部 K/V 同时保存在 pinned RAM 中。
  因此空闲会话只需复制索引键即可让出 VRAM：在 Qwen4 上，1M token 需要 1.6 GiB RAM。会话保留自己的槽位；如果
  `--conversation-cache-min-free-mib` 之上没有这么多 RAM，它就留在 VRAM 中。
  使用 `--kv-ram-mib N` 时，这部分 RAM 由所有槽位共用，共 N MiB：会话只在 K/V 放不进 VRAM 时才占用（以链路速度复制一次），
  空闲会话先让出，放不下的会话整个留在 VRAM 中。

## 长提示词

- `--prefill auto` 每块最多读 16,384 个 token（NVFP4 为 32,768）。在单卡上不足 6,144 个 token 的块中，CPU 最多计算流式专家中的
  0.6，取行数最少的那些（`--prefill-cpu-share`）；更长的块把它们全部流式传输。
- 32 个 token 以内的新增部分走 decode 窗口（`--short-read`）。
- 有多张卡时，长提示词可以在它们之上作为流水线读取（[GPU](../configuration/gpus.md#跨卡的长提示词)）。
- 与解码槽位并行的提示词：[运行](../running.md#与解码槽位并行的提示词)。

## Drafting

pack 带 MTP drafter 时开启。`--spec N` 设置窗口（默认 8：最后一个被接受的 token 加最多 7 个 draft）。`--spec 0`
关闭。`--suffix-draft`（默认 3）还会用上下文里更早的一处重复来填满窗口。输出与纯解码完全一致
（[精度](../precision/qwen38-flash-next.md#起草不改变输出)）。结构化输出 draft 得最好，散文最差。`--draft-threshold-scale`（默认
1.75）设定 draft 需要多有把握：越高 draft 越少，CPU 从较慢的 RAM 读取专家时更划算。`qwada-probe` 会测量其他取值
（[probe](../probe.md#建议值)）。

要试用 DFlash2，将 [IncoAI 的 Flash-Next 草稿模型](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) 中的 `config.json` 和 `model.safetensors` 放在同一目录下。它使用单个目标模型阶段，并支持[并行槽位](#并行槽位)。

```sh
qwada serve PACK --dflash2 /path/to/checkpoint --spec 8 --exp dflash_quant=1
```

用 `--exp dflash_quant=N` 选择加载时要打包成 Q4_K 的草稿权重。所有模式都读取同一个 BF16 检查点。

| N | Q4_K 权重 |
| --- | --- |
| 0 | 无 |
| 1（默认） | FFN 的 gate、up 和 down |
| 2 | 模式 1 加上上下文投影、Q/K/V、注意力输出和卷积系数投影 |
| 3 | 模式 2 加上候选选择器的两个码本 |

所有模式的草稿 KV 和选择器隐层投影都保留 BF16。目标模型验证每个提案。此选项不影响 DMTP。

## 并行槽位

`--parallel N`（1 到 8）同时服务 N 个请求（[运行](../running.md#并发请求--parallel-n)）。

## 有损标志

默认关闭。`--relaxed-drafting`、`--route-prior` 和 `--route-tail-skip` 各自改变输出，并各自在启动时给出一条警告。
它们做什么、代价是什么：[精度](../precision/qwen38-flash-next.md#宽松起草)。

## 限制

- **双卡空闲睡眠** 可能让第二张卡的专家丢失直到重启（在 8,192 上下文、不开弹性 KV 时出现过，64K 或 262,144 时没有）。
