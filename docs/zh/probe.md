# basalt-probe

[English](../probe.md)

`bin/basalt-probe` 把引擎作为子进程启动（`--serve`，与 `basalt-bench` 相同），向它索取本机的速率，在三个标准 fixture 上测量冷启动 decode 速度，并打印一份带建议值的简短报告。它是手动的：不保存任何东西（`--expert-profile-save` 文件只被比较，从不写入）。它是一个独立的程序，不是 `basalt` 的子命令。

```
basalt-probe --model PACK.basalt -- ENGINE FLAGS...
```

| 选项 | 含义 |
|---|---|
| `--model FILE` | 模型文件 |
| `--engine BIN`、`--fixtures DIR`、`--logs DIR` | 与 `basalt-bench` 相同 |
| `--gpu A,B` 或 `auto` | 选卡，与服务器相同；默认 GPU 0 |
| `-- ARGS` | 引擎 flag，与 `basalt-bench` 相同；报告会打印它用到的 flag。`--expert-profile-save FILE` 只被比较，从不写入 |

## 它做什么

1. 启动引擎，用 `PROBE rates` 读取速率：GPU 拷贝与链路速率、主机读取速率，以及每个工作线程数下的 CPU 专家耗时。
2. 各跑一次 `conv`、`struct` 与 `prose`，贪心，各 400 token。这些是**冷**速度：加载后的第一个请求就计数。
3. 测量它的建议值（见下）。

token 预算也是"冷"的一部分：tier 会持续适应，更长的请求会越读越快。

## 建议值

只有当某个取值比内置默认值好出超过实测噪声时才打印：

- **`--pool-workers N`**：与实测最快 CPU 专家耗时相差 2% 以内的最少工作线程数。
- **`--adapt-every`、`--adapt-swaps`、`--adapt-decay`**：从起始放置开始、以先 prose 后 struct 的切换来尝试（`PROBE adapt`）。把 `64 / 256 / 0.7`、`1 / 160` 以及一个小轮次（swaps 12，沿用引擎自身的节奏与 decay）与引擎自身的设置对比；引擎自身跑两次以确定噪声带。
- **`--prefill-cpu-share F`**：2048-token chunk，短到份额能起作用（从 6,144 个 token 起所有专家都流式传到 GPU），每个 chunk 都像对话一样以某个 fixture 的 assistant 头结尾；在份额 0、1 与平衡点下运行，平衡点与引擎自身的份额各跑两次。至少快 8% 且每个 chunk 都更快时才打印：干扰只会让 chunk 变慢。
- **`--draft-threshold-scale F`**：把 1.0、1.5 与 2.0 与引擎自身的取值对比，引擎自身跑两次以确定噪声带；每次运行都解码 conv、struct 与 prose，tier 自适应时从起始放置开始。它是测出来的，而不是由第一行的 RAM 速率推算：最佳值还取决于 GPU 每层的耗时，以及 pack 有多少留在 RAM 中。
- **`--expert-profile-save FILE`**：当保存的 profile 快得超出噪声带时建议。

## 引擎命令：`PROBE rates`

在 `--serve` 模式下，在请求之间向 stdin 发送 `PROBE rates`，一到两秒后返回 `PROBE begin rates v1`、若干 `PROBE <section> key=value` 行（section 有 `wake`、`gpu`、`host`、`pack`、`link`、`gpu_mem`、`host_mem`、`cpu_expert`、`peer`、`copy`）以及 `PROBE end ms=`。它先让每张卡持续拷贝，直到 NVML 报告其链路处于最高代数、显存频率接近最大值（最多 2 秒）：空闲卡较慢的链路与显存会左右这些数值。它不改变引擎状态。`PROBE set workers=K share=F draft=F` 设定池的工作线程数、prompt CPU 份额与 draft 阈值的缩放；`PROBE adapt [every=N] [swaps=N] [decay=F] [profile=FILE]` 重置 tier 并为下一个请求设定自适应设置。
