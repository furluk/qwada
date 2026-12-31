# 配置参考

[English](../../configuration/index.md)

全部设置：服务器选项、引擎标志和采样字段。[设置向导](../setup.md)会写出适合本机的配置文件，[网页界面](../running.md#网页界面中的设置)可在服务器运行时更改常用设置。对速度与精度的影响见[运行](../running.md)和[精度](../precision/index.md)。

- [设置如何给出](#设置如何给出) · [自动设置](#自动设置) · [服务器](#服务器) · [模型与 GPU](#模型与-gpu)
- [上下文与 KV](#上下文与-kv-缓存) · [专家缓存](#专家缓存与内存) · [提示词](#提示词处理) · [drafting](#drafting)
- [槽位](#并行槽位) · [会话缓存](#会话缓存) · [视觉](#视觉) · [控制向量](#控制向量)
- 页面：[模型与路由](models.md)、[采样](sampling.md)、[自适应层](adaptive.md)、[视频](video.md)、[示例](examples.md)、[诊断](diagnostics.md)

## 设置如何给出

```sh
bin/qwada serve --config qwada_config.json [--model NAME] [options]
bin/qwada serve MODEL.basalt [--python PY] [options]
```

- **服务器选项**（Python 服务器）：模型、地址、端口、槽位、视觉、日志。命令行上写作 `--name value`。
- **引擎标志**（`bin/qwada --help`）：上下文、KV、专家缓存、prefill、speculation。像任何标志一样给出；服务器按顺序传递，并询问引擎接受哪些。

配置文件是一个 JSON 对象。`models` 列出模型；`engine` 对所有接受它的模型生效；`server` 是共享的：

```json
{ "version": 2, "models": [{ "model": "model.basalt", "kv": "int8" }],
  "engine": { "resident-experts": true }, "server": { "port": 8080 } }
```

- 设置写在配置文件的哪里：`server` 指 `server` 块，`entry` 指一个模型条目或顶层 `engine`，`engine`（引擎标志）同样这两处，
  `model entry` 只指模型条目。
- 更改在运行中的服务器里何时生效：`server` 设置在重启服务器后；采样、空闲和回答长度设置以及 `exclusive-cuda` 立即生效；其余设置在重新加载模型后。
- [网页界面](../running.md#网页界面中的设置)显示 `parallel`、`max-context`、`vision-max-tokens`、`video-max-tokens`、`ple-io`、`dflash2`、`kv`、
  `kv-ram-mib`、`temperature`、`top-p`、`top-k`、`min-p`、各项惩罚、`max-tokens`、`reasoning-budget-tokens`、`thinking-loop-tokens`、
  `fit-max-tokens`、`gpu`、`idle-sleep`、`idle-unload`、`exclusive-cuda`、`conversation-cache-mib`、`conversation-cache-disk-mib`、
  `conversation-cache-slots`、`vram-reserve-mib`、`ram-reserve-mib`、`host`、`port`、`allowed-host`、`lazy` 以及 PermiVox 设置。其余设置保持
  文件中的原样。
- 键名是去掉短横线的标志名。开关写 `true`。可重复的选项（`allowed-host`、`cors-origin`、`image-url-host`、`image-dir`）取一个列表。
  `model` 和 `dflash2` 路径相对于配置文件。
- 两个 Qwen 模型共用 `qwen4exp` 引擎选项。部分选项还取决于模型包、平台或 GPU 布局。配置文件中的引擎标志会在启动时检查。[启动时的检查](models.md#启动时的检查)
- 命令行设置优先于配置文件和默认值。使用 `--config` 时，`--model NAME` [选择启动时加载的模型](models.md)，`--alias` 应写在模型条目中。块写错或名字未知会让启动停止。
  `api-key` 不能写进文件。
- 默认值是不需要了解机器的最快设置。会改变输出或内存的键（8,192 上下文、fp16 KV）留给你自己设置。

## 自动设置

未给出时，引擎自行选择 `peer-exclusive`、`resident`（`resident-budget-gib`）、`pool-affinity` 和 `pool-workers`。给出的值总是优先。
它会打印一行 `[server] auto`，其中的 `ram-experts` 就是 `resident` 的值（放在 RAM 里的专家，不是整个模型）：

| 设置 | 规则 |
| --- | --- |
| `peer-exclusive` | 只在有对等卡、完整专家集放不进空闲 RAM 而去掉对等卡那份能放下时开启 |
| `resident` | 安全下限之上的空闲 RAM，上限是 GPU 不持有的专家 |
| `pool-affinity` | `auto` |
| `pool-workers` | 物理核心数减去主机线程；混合 CPU 上是 P 核减一加 E 核的一半 |

## 服务器

命令行 `--name`；"位置"列说明哪个配置块接受它。

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `model` | 模型条目 | 路径 | 必填 | `.basalt` 文件：权重、分词器、chat 模板、drafter、vision projector 和默认采样。 |
| `alias` | 模型条目 | 字符串 | 文件中的名字 | API 报告的模型名。 |
| `chat-template` | 服务器 | 路径 | 无 | 用此 Jinja 文件渲染提示，代替模型自带的聊天模板。 |
| `host` | server | 地址 | `127.0.0.1` | 监听地址。`0.0.0.0` 对外服务。设置 `--api-key` 可要求 API 请求进行身份验证。 |
| `port` | server | 整数 | `8080` | TCP 端口。 |
| `api-key` | 命令行 | 字符串 | 无 | 要求 `/v1/*` 带上这个 key（`Authorization: Bearer` 或 `x-api-key`）。仅命令行。 |
| `allowed-host` | server | 字符串，可重复 | 无 | 也回应这个 `Host` 名；`"*"` 关闭该检查。 |
| `cors-origin` | server | 字符串，可重复 | 无 | 允许来自该来源的网页调用 `/v1/*`。 |
| `fit-max-tokens` | 条目 | 开关 | 关闭 | 把 `max_tokens` 压到剩余上下文内，而不是回 400。 |
| `max-tokens` | 条目 | 整数 | `0`（剩余上下文） | 请求未指定 `max_tokens`、`max_completion_tokens` 或 `max_output_tokens` 时的默认输出 token 上限。请求明确指定的值优先。 |
| `open` | server | 开关 | 关闭 | 就绪后打开网页。 |
| `lazy` | server | 开关 | 关闭 | 首次请求时加载模型。单模型配置在此模式下关闭独立图像编码器，动态视觉仍可用。多模型配置会在加载目标模型时启动其独立编码器。 |
| `idle-unload` | 条目 | 秒 | 关闭 | 空闲这么久后卸载。为其他程序让出 VRAM。 |
| `idle-sleep` | 条目 | 秒 | 关闭 | 空闲这么久后睡眠：VRAM 释放（Windows 上为专家缓存的部分）、RAM 保留，几秒内唤醒。[运行](../running.md#睡眠--idle-sleep) |
| `min-free-vram-mib` | 条目 | 整数 | 关闭 | 只有空闲 VRAM 达到这个量才加载未加载的模型；否则 503。 |
| `grammar` | 条目 | 开关（`--no-grammar`） | 开启 | 在引擎内把工具调用和 JSON 格式（`json_object`、`json_schema`）约束到 schema。关闭时其他 JSON 格式以 400 拒绝。 |
| `max-payload-mib` | server | MiB | `256` | 服务器读取的最大请求体；更大的得到 413。 |
| `video-max-mib` | server | MiB | `8192` | 从 URL 或 `image-dir` 读取的最大视频。[视频](video.md#在请求中) |
| `local-tool-review` | server | 开关 | 关闭 | Anthropic Messages 的实验性[本地工具审核](tool-review.md)。 |
| `permivox-backend` | server | 选择 | auto | 根据环境变量选择审核器（`auto`）、使用本地偏好（`embedded`）或使用无状态审核器（`classic`）。 |
| `permivox-dashboard` | server | 开关 | 关闭 | 嵌入式审核时启动或复用[桌面控制面板](tool-review.md#桌面控制面板)。 |
| `debug` | server | 开关 | 关闭 | 每个请求一行日志，并输出模型的原始文本。 |
| `request-lines` | server | 开关 | 关闭 | 在 stdout 回显逐请求摘要。 |
| `log-keep-months` | server | 月数或 `0` | 6 | 删除归档时间早于此的引擎日志。0 保留全部。正在使用的日志始终保留。[运行](../running.md#控制台日志) |
| `temperature`、`top-p`、`top-k`、`min-p`、`presence-penalty`、`frequency-penalty`、`repetition-penalty`、`penalty-last-n`、`seed` | 条目 | 数字（`top-k`、`penalty-last-n`、`seed` 为整数） | 模型文件的 `sampling`，否则引擎的 | 请求未给出该字段时的默认值。见[采样](sampling.md)。 |
| `reasoning-budget-tokens` | 条目 | 整数 | `0` | 请求未指定时用于思考的预算。请求自己的值优先。 |
| `thinking-loop-tokens` | 条目 | 整数 | `256` | 同一个 token 连续重复这么多次时结束思考；`0` 关闭。 |
| `answer-room` | 条目 | 开关（`--no-answer-room`） | 开启 | 为收束思考和给出答案预留空间（上限 1,024 token 或更多）。 |
| `config` | 命令行 | 路径 | 无 | 配置文件。仅命令行。 |

## 模型与 GPU

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `gpu` | 条目、`qwada`、`qwada-bench`、`qwada-probe` | `"0"`、`"0,1"`、`"auto"` | 仅 GPU 0 | 按 `nvidia-smi` 编号的卡。第一张是主卡。`auto` 取每一块 Ada（sm_89）或 Ampere（sm_86）卡，并把最快的一张作为主卡。[GPU](gpus.md) |
| `exclusive-cuda` | engine | 开关 | 关闭 | 仅 Windows。引擎运行期间启动的 CUDA 程序看不到它的 GPU（WSL2 或容器中的除外）：即 NVIDIA 驱动的全局 "CUDA - GPUs" 设置，在引擎启动 CUDA 之后设置，结束时恢复（[运行](../running.md#gpu-上的其他程序--exclusive-cuda)）。 |
| `peer-reserve-mib` | engine | MiB | 600 | 第二张卡在其专家和提示词缓冲之外保留的空闲 VRAM。启动信息提示对等卡缓冲放不下时调高它。[GPU](gpus.md#两张-16-gb-卡) |

## 上下文与 KV 缓存

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `max-context` | engine | token | 8192 | 最长上下文。由 `parallel` 个槽位共享。KV 缓存随它增长。 |
| `kv` | engine | `fp16`、`int8`、`q4_0`、`k8v4` | `fp16` | KV 存储。`int8` 让 VRAM 减半。`q4_0` 是旋转后的 4-bit；`k8v4` 让 K 用 int8、V 用 4-bit（每个 cell 816 字节，`int8` 是 1,056）。不与 `kv-resident` 同用。其他取值会被拒绝。 |
| `kv-resident` | engine | `auto`、cell（至少 20,480）或 `0` | 0 | 在 VRAM 中最多保留 N 个 cell 的 KV，全部 KV 都在 pinned RAM 中。配合 `parallel` 且 `kv` 为 `int8` 时，每个槽位都这样流送自己的 K/V。启用弹性 KV 时，会话只占用其 cell 所需的 VRAM，上限为 N。`auto`（仅限弹性 KV）自行决定 N：每个工作中的会话超过 20,480 个 cell 的 K/V 只使用专家留下的空闲 VRAM，并由各会话分享。会话超出这部分 VRAM 时，短消息只复制其词元要读取的 K/V。Mistral 5 Nano：会话中留在 VRAM 的最新位置数，可取任意值（[内存](../models/mistral5-nano.md#内存)）。 |
| `kv-ram-mib` | engine | MiB 或 `0` | 0 | 配合 `kv-resident` `auto`：所有会话共享的 pinned RAM，加载时一次取得。K/V 放得进 VRAM 的会话不使用它；RAM 放不下的会话整个留在 VRAM 中。两处都放不下时，请求等待另一个请求结束。0 表示为每个槽位的完整上下文固定 RAM。在 Flash-Next 上，256K token 的 `int8` K/V 占 3,168 MiB，在 Mistral 5 Nano 上占 1,312 MiB。 |
| `rope-scaling` | engine | `none`、`linear`、`yarn` | 模型的，否则 `none` | 超出训练长度扩展上下文。运行期间固定。 |
| `rope-scale` | engine | 数字 | 模型的，否则 1 | `linear` 与 `yarn` 的倍数。 |
| `rope-freq-base`、`rope-freq-scale` | engine | 数字 | 0（用模型自己的） | 原始 RoPE 值。除非了解含义，保持 0。 |
| `yarn-orig-ctx`、`yarn-ext-factor`、`yarn-attn-factor`、`yarn-beta-fast`、`yarn-beta-slow` | engine | 数字 | 0（262144）、auto、1、32、1 | 与 llama.cpp 相同的 YaRN 参数。 |

## 专家缓存与内存

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `vram-reserve-mib` | engine | MiB：`0`、至少 256（Linux 上 128），或负数（Windows，单 GPU） | 700（卡上槽位太少时降到 300） | 主卡上除引擎自身分配外保留的空闲 VRAM。`0` 不额外保留空闲 VRAM；缓存定容仍计入随后发生的分配。负值让专家缓存的定容超出驱动报告的空闲 VRAM 那么多 MiB（[运行](../running.md)）。卡已满时，其他程序的分配会让引擎内存被移到系统 RAM，直到重启。 |
| `resident-experts` | engine | 开关 | 有 profile 时开启 | 把 GPU 不持有的专家放进页锁定 RAM。RAM 不够时退回文件映射。 |
| `expert-mirror` | engine | 模式 | `compact` | `compact` 使用常规 RAM 层。`full` 要求在 CUDA 页锁定内存中保存每个专家的副本，GPU 淘汰专家时无需回写。`auto` 在加载时尝试 `full`，如果内存预算、专家布局或页锁定条件不允许，则退回 `compact`。两者均启用 `resident-experts`，并在计算完整镜像的内存需求时为配置的会话缓存和 RAM 保留量留出空间。 |
| `resident-budget-gib` | engine | GiB | auto | 最多 N GiB 的专家放进 RAM，最热的优先。 |
| `mmap-experts` | engine | 开关 | 关闭 | 用文件映射代替 RAM 副本。 |
| `shared-expert-arena` | engine | 文件路径 | 关闭 | 让多个进程共用一份常驻 arena 文件（放在 `/dev/shm`）。 |
| `expert-profile` | engine | 文件 | `data/profiles/<arch>-<layers>x<experts>.prof` | 哪些专家起步就驻留 VRAM。 |
| `expert-profile-save` | engine | 文件 | 关闭 | 退出时和定期保存学到的放置；启动时据此放置。需要自适应层。 |
| `expert-profile-save-every` | engine | 分钟 | 10（`0` 表示只在退出时） | 保存周期。 |
| `resident-cpu-experts` | engine | 开关 | 关闭（`resident-experts` 隐含开启） | 配合 `mmap-experts`：把常驻 RAM 的专家放在普通 RAM 中。 |
| `vram-elastic` | engine | 开关 | 关闭 | 把专家缓存分成段，让 `POST /v1/vram` 能在请求之间出借 VRAM。 |
| `vram-segment-mib` | engine | MiB，至少 64 | 512 | `vram-elastic` 的段大小。 |
| `expert-cache` | engine | `auto` 或数量 | `auto` | 保留在 VRAM 中的专家块数。`auto` 取权重、会话和保留量之后能装下的部分。 |
| `ram-reserve-mib` | engine | MiB | 2048 | 留给系统其余部分的空闲 RAM。专家层取引擎自身主机缓冲之上的部分，服务的 RAM 守卫守住它。`0` 不保留任何东西并关闭守卫。[内存下限](../running.md#内存下限) |
| `adapt-every` | engine | 窗口数 | 服务器上 1，层拆分时 4（`0` 关闭） | 每 N 个窗口做一次自适应轮。[自适应层](adaptive.md) |
| `adapt-swaps` | engine | 整数 | 96（`0` 关闭） | 一轮最多换入主 GPU 的专家数。[自适应层](adaptive.md) |
| `peer-adapt-swaps` | engine | 整数 | `adapt-swaps` | 一轮最多换入对等卡的专家数。 |
| `adapt-decay` | engine | 数字 | 0.85（层拆分时 0.7） | 每轮之后对路由计数施加的系数。[自适应层](adaptive.md) |

## 提示词处理

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `prefill` | engine | `auto`、`auto:N`（N = 8192、16384 或 32768），或 token 数 | `auto` | 提示词块大小。 |
| `prefill-cpu-share` | engine | 0 到 1 | 0.6 | 提示词块的流式专家中由 CPU 计算的比例：行数最少的那些（至多 8 行），仅限单卡上不足 6,144 个 token 的块。固定值，所以输出逐次运行一致。 |
| `short-read` | engine | token | 32（`0` 关闭） | 至多 N 个 token 的新增部分走 decode 窗口读取。 |
| `no-peer-prefill` | engine | 开关 | 关闭 | 对等卡不计算任何提示词行；提示词留在主卡。 |
| `read-beside` | engine | 开关 | 关闭 | 配合 `batch`：短到可以独占 GPU 的提示词读取（16,384 token 以下）在自己的线程上与解码槽位同时进行，而不是在层与层之间停下、每次让它们运行一个窗口。没有槽位在解码时走独占路径，所以单流的行为与以前完全一致。与槽位并行时，该读取只出借有 RAM 副本的缓存槽位（有 RAM 副本时没有别的上限），并且因为与窗口共享 GPU 仍比独占读取慢；这样一次读取中的会话 checkpoint 仍会暂停窗口。 |
| `read-decode-share` | engine | 数字 0..1 | 0.5 | 配合 `batch`：与槽位窗口交错进行的提示词块读取中，窗口在下一块之前获得该块时间的比例。`0` 表示把这样的读取整块跑完（窗口随后等待它）。 |
| `read-live-chunk` | engine | 整数 token，256 的倍数 | 1024 | 配合 `batch`：槽位解码时提示词读取每次取的块，因此长提示词每次只挡住窗口一小块。受本次运行自身的块大小限制。 |

## Drafting

使用精确验证时，引擎以目标模型校验草稿 token。与普通解码比较时，请固定专家放置方式和数值设置。`relaxed-drafting`、`route-tail-skip` 和 `route-prior` 都可能改变输出。

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `spec` | engine | 整数 | 8（MTP），否则 0 | 至多 N 个 token 的校验窗口。`0` 或 `1` 关闭。 |
| `suffix-draft` | engine | token | 3（`0` 表示只做 MTP） | 提示词查重：用至少 N 个 token 的更早重复填充窗口。 |
| `mtp-max-t` | engine | 整数 | 0（= `spec`） | 限制 MTP 自身的窗口。 |
| `mtp-window` | engine | cell | 32768（`0` 表示全部） | drafter 只看最后 N 个 cell。 |
| `draft-threshold-scale` | engine | 数字，0 或更大 | 1.75 | 窗口在 draft 的联合接受概率不低于 0.35 乘以此值（GPU 持有全部专家时再乘以 0.5，留在 RAM 的专家字节越多，升至 1.5）时保留它们。越高则校验的 draft 越少，CPU 从较慢的 RAM 读取专家时更划算；`0` 让每个窗口都填满。启动行 `draft threshold` 显示结果；[qwada-probe](../probe.md#建议值) 会测量其他取值。 |
| `relaxed-drafting` | engine（`[P]`） | `true` 或 0 到 1 | 关闭 | **影响采样分布。** 采样时保留模型给出概率不低于 P 的草稿 token。贪婪解码、`logit_bias`、JSON 和工具调用会禁用宽松验证。[精度](../precision/qwen38-flash-next.md#宽松起草) |
| `route-tail-skip` | engine（`[R]`） | `true` 或 1 到 9 | 关闭 | **改变输出。** 若某专家在每个窗口条目里排在 R 或更后且没有 GPU 持有它，就跳过它。需要设备端 MoE tail。[精度](../precision/qwen38-flash-next.md#有损路由标志) |
| `route-prior` | engine（`[LAMBDA]`） | `true` 或 0 到 16 | 关闭 | **改变输出。** 给已持有的专家的路由 logit 加上 LAMBDA。需要设备端 MoE tail。[精度](../precision/qwen38-flash-next.md#有损路由标志) |

## 并行槽位

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `parallel` | 条目 | 1..8 | 1 | 同时服务 N 个请求。设置引擎的 `batch`。配合 `kv-resident` 时，每个槽位在 VRAM 中最多保留那些 cell；使用 `auto` 时各槽位分享空闲部分。 |
| `slot-full-context` | 条目 | 开关 | 关闭 | 给每个槽位完整的 `max-context`，全部填满时代价是 N 倍的 KV。 |

## 会话缓存

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `prompt-cache` | engine | 整数 | 6 | 保留的会话 checkpoint 数，每个约占 118 MB RAM。`0` 表示每次都从头读提示词。 |
| `prompt-cache-every` | engine | token | 16384（`0` 关闭） | 每新读 N 个 token 也做一次 checkpoint（只占 RAM）。 |
| `prompt-cache-root` | engine | token | 2048（`0` 表示从不） | 系统提示词达到这个长度时在它末尾做 checkpoint。 |
| `turn-token` | engine | token id | 248045 | 开启一轮对话的 token；checkpoint 落在最后一个它的位置。 |
| `tail-role-token` | engine | token id | -1（关闭） | 以此 token 开头的尾随短轮会把 checkpoint 留在它之前。 |
| `conversation-cache-mib` | engine | MiB | 0（关闭） | 停放会话的 RAM 预算。已停放会话的另一个版本（最后一条消息被编辑或取消）若只有很短的结尾不同，则不再重复存储。 |
| `conversation-cache-dynamic` | engine | 布尔值 | 关闭 | 将 RAM 预算用作上限。根据可用内存调整会话缓存，并允许大快照分块读写磁盘。 |
| `conversation-cache-slots` | engine | 整数 | 4 | 最多停放的会话数。 |
| `conversation-cache-min-free-mib` | engine | MiB | 2560 | 停放时保留的物理 RAM。 |
| `conversation-cache-min-tokens` | engine | token | 0 | 只停放 token 数不少于这个值的会话。 |
| `conversation-cache-disk-mib` | engine | MiB | 0（关闭） | 停放会话的磁盘预算。[运行](../running.md#磁盘上的会话--conversation-cache-disk-mib) |
| `conversation-cache-dir` | engine | 目录 | 模型缓存目录 | 磁盘层使用另一个目录。 |

## 视觉

这些设置适用于图像和[视频](video.md)。

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `vision` | 条目 | `off`、`dynamic`、`cpu`、GPU 编号 | `off` | 图像输入。给 GPU 编号会在那张卡上跑 sidecar（占用其专家缓存约 1.5 GiB）。`cpu` 很慢。需要带 vision projector 的模型。每张图 32 MiB、64 百万像素。[运行](../running.md#视觉--vision) |
| `vision-max-tokens` | 条目 | ≥ 8 的整数 | `4096` | `dynamic`、`cpu` 或 GPU sidecar 每张图最多使用的图像 token 数。较小的值会进一步缩小大图。 |
| `video-max-tokens` | 条目 | ≥ 2048 的整数 | `64000`（`cpu`：`12288`） | 每个视频最多使用的图像 token 数。[视频](video.md#模型看到什么) |
| `image-url-host` | server | `HOST` 或 `HOST:PORT`，可重复 | 无 | 允许其他机器使用该主机上的 `http(s)` 图像 URL。[图像来源](image-sources.md) |
| `image-dir` | server | 目录，可重复 | 无 | 允许其他机器使用该目录下的图像文件。[图像来源](image-sources.md) |
| `image-remote-only` | server | 开关 | 关闭 | 把本机请求也当作远程请求。[图像来源](image-sources.md) |

诊断标志：[诊断](diagnostics.md)。

## 控制向量

加到残差流上的 GGUF 控制向量。请求用 `experimental_speed_projection` 切换它。

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `control-vector` | engine | 文件 | 关闭 | 缩放为 1 的向量。 |
| `control-vector-scaled` | engine | `FILE:SCALE[,...]` | 关闭 | 带各自缩放的向量。 |
| `control-vector-layer-range` | engine | `A B` | 1 到最后一层 | 生效的层，含两端。 |
| `cvec-mode` | engine | `add`、`project` | `add` | `add`：h += s v。`project`：h -= s (h.v) v。 |
| `cvec-dir` | engine | `per-layer`、`single:L` | `per-layer` | 每层用自己的方向，或处处用第 L 层的方向。 |
