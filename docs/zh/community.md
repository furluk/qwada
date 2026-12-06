# 社区实测

[English](../community.md)

`runs` 列表包含社区提交的记录，其中也有从 Basalt 继承的历史结果，包括 Blackwell 测试。解读每条记录时，请结合其中的引擎修订版本、模型、预设、硬件和功耗限制。[基准测试数据](../community/benchmarks.json)

`development_runs` 列表记录维护者在预热后测得的长上下文结果。它以 token 为单位记录提示词长度和上下文长度，并提供引擎直接计时，以及 `qwada-bench` 测得的预填充和各测试样本的解码速率。[开发基准测试方法](../../README.zh-CN.md#ada-上的实测)

## 添加你的运行

1. 释放 GPU 资源后，运行 `qwada-bench --community --model PACK --submitter NAME`。它为解码测试启动一个引擎，并为每种预填充长度各启动一个引擎，通过 stderr 显示加载进度，然后打印并保存结果。它会使用进程可见的受支持 Ada 和 Ampere 显卡。要测试单卡，请用 `CUDA_VISIBLE_DEVICES` 只让进程看到目标显卡。
2. 将 `NAME` 替换为你希望记录中显示的名字（不含空格，最多 40 个字符）。可以手动在 `notes` 中添加最多 200 个字符的说明。
3. 检查 `docs/community/benchmarks.json` 中的这一行，提交它并开一个 pull request。如果 bench 无法写入文件，它会打印这一行并说明粘贴到哪里。

这一行记录 `model`（`Qwen3.8-Flash-Next` 或 `Qwen4-35B-A3B`，即模型的 adapter 为该 pack 报告的名字，而不是文件名）和 `kv`，即这次运行使用的 KV 缓存格式：预设传入 `--kv int8`。

你需要足够的空闲 RAM，保证没有任何专家从 SSD 读取；bench 会检查这一点，否则拒绝打印结果行。

可选字段，由 `--community` 在引擎启动前采集（单独打印这些项请用 `qwada-bench --hardware`）：

- `cpu`：处理器及其物理核心数，例如 "AMD Ryzen 9 9950X, 16 cores"。
- `ram_gbps`：宿主 RAM 读取速度，GB/s，每个物理核心一个线程流式读取一个 2 GiB 缓冲区，多轮取最佳。
- 每块 GPU 的 `pcie`：驱动报告的链路，例如 "5.0 x16"：最大世代（当前世代在空闲时会降档）和当前宽度（最大宽度取决于卡而不是插槽，因此两个卡共享一个插槽时读作 x8）。
- 每块 GPU 的 `h2d_gbps`：pinned 内存的 host-to-device 拷贝速度，GB/s，多次 256 MiB 拷贝取最佳。

bench 按统一格式写这个文件。手动修改后，运行 `python3 tools/check_benchmarks.py --fix docs/community/benchmarks.json`；它会按统一格式重写文件并做校验。CI 运行同一个检查器但不带 `--fix`，任何其他格式都会导致失败。纯 benchmark 的 pull request 会跳过完整构建。
