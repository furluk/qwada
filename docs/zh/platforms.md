# 平台

[English](../platforms.md)

QwAda 面向 x86-64 的 Linux 和 Windows，支持构建 NVIDIA Ada Lovelace（`sm_89`）和 Ampere（`sm_86`）目标。
维护者在 Windows 11 x64 和 RTX 4090 上进行了端到端推理测试和基准测试，Linux 版本在同一台机器的
WSL2 Ubuntu 24.04 容器中以 GCC 13.3、CUDA 13.0 和 CI 的设置完成编译，CPU 和 GPU 测试均在其中通过。Qwen4 也在同一环境中用发布归档回答了文本和图像请求。
CI 工作流配置为在 Ubuntu 24.04 和 Windows Server 2022 上构建两种 GPU 架构的版本并运行 CPU 测试。原生 Linux 推理、其他 Windows 版本
和其他 GPU 尚不在维护者目前的验证范围内。[Ada 平台的执行与验证](precision/ada.md)

## 系统要求

| | Linux | Windows |
| --- | --- | --- |
| 操作系统 | Linux x86-64（构建目标） | Windows 11 x64（已在维护者的机器上测试） |
| CPU | AVX2、FMA 和 F16C | AVX2、FMA 和 F16C |
| 编译器、构建 | GCC 13+、CMake 3.24+，快速开始使用 Ninja | 与 CUDA 兼容的 MSVC、CMake 3.24+，快速开始使用 Ninja |
| CUDA、Python | CUDA 13.0+，服务器与工具需要 Python 3.10+ | CUDA 13.0+，服务器与工具需要 Python 3.10+ |
| GPU | NVIDIA Ada Lovelace（sm_89）或 Ampere（sm_86）；可选第二张 GPU 作为对等专家层（`gpu 0,1`） | NVIDIA Ada Lovelace（sm_89）或 Ampere（sm_86）；可选第二张 GPU 作为对等专家层（`gpu 0,1`） |

两个系统的步骤见[安装](installation.md)。本机 Windows 构建使用 CUDA 13.3 和 Visual Studio 2026 生成工具中的 MSVC 14.51 工具集。NVIDIA 将 Windows 10 22H2 列为 CUDA 13.3
支持的系统。维护者是在 Windows 11 上测试 QwAda 的。[NVIDIA CUDA 13.3 Windows 安装指南](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-installation-guide-microsoft-windows/index.html#system-requirements)

## 编译器的选择

更新的 CUDA Toolkit 不会让引擎更快。以下是在 Windows 上与 CUDA 13.3 进行的开发阶段 A/B 对比，RTX 4090，450 W：

| | CUDA 13.5 Update 1 | CUDA 13.5 Update 1，新 LLVM 后端 |
| --- | --- | --- |
| Qwen4，每个草稿步骤的耗时 | 相同（±0.5%） | 慢约 5% |
| Flash-Next 和 Mistral 5 Nano | 测不出差异 | 没有明显差异 |
| CPU 和 GPU 测试 | 通过 | `dec_gdn_parity`、`qsa_cutlass_parity` 和 `gdn_head_split_parity` 失败 |
| Qwen4 贪心回复 | 一致 | 不同 |

- **新 LLVM 后端：**不要使用。对于 Ada，`nvcc` 13.5 仍默认使用 LLVM 7 后端。新后端需要通过未写入文档的
  `-nvvm-version=nvvm-latest` 启用；libNVVM 和 nvlink 接受的 `-nvvm-latest` 会被 `nvcc` 拒绝。它在同一内核的各个变体中舍入方式不同，
  因此结果取决于一个步骤验证多少个 token，使用草稿时的贪心回复在多次运行之间也会变化。
- **MSVC 14.52：**CUDA 13.3 遇到它会崩溃。CUDA 13.5 Update 1 可以用它构建引擎，但编译器自身在处理 `dflash2_parity.cpp` 时出错
  （`C1001`），因此包含测试的构建需要 14.51。
- **CUTLASS 4.9.1：**C++ 头文件除版本号外与 4.9.0 相同。其速度修复位于 Python 的 CuTe DSL 中，QwAda 不使用该部分。

## 发布归档

[发布页面](https://github.com/furluk/qwada/releases)提供 `qwada-vX.Y.Z-linux-x64.tar.gz` 和 `qwada-vX.Y.Z-windows-x64.zip`。
每份归档包含可执行文件及其加载的 cuBLAS 和 CUDA 运行时库、服务器、Python 模型转换和迁移工具、配置文件、专家配置数据、基准测试样本，以及双语文档及其资源。
不需要 CUDA Toolkit。请另外下载模型权重。

- 与构建归档时使用的 CUDA 版本兼容的 NVIDIA 驱动。发布工作流使用 CUDA 13.0.x。NVIDIA 为 CUDA 13.0.2 列出的对应 Linux 驱动版本为
  580.95.05。在 Windows 上需单独安装适用的 NVIDIA 驱动。[CUDA 13.0.2 驱动说明](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/index.html#cuda-driver)
- Windows 还需要 x64 Microsoft Visual C++ Redistributable。[Microsoft 下载](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
- Python 3.10 或更新版本。快速开始会安装 Python 依赖，其中包括用于下载模型的 Hugging Face 命令行工具。

解压归档并进入顶层目录，然后按快速开始中的[安装 Python 依赖](../../README.zh-CN.md#安装-python-依赖)及后续步骤操作。
请在该目录运行 `qwada-bench`，以便它找到 `data/bench`。

## 平台代码

与操作系统相关的代码只存在于 `src/platform/`、`include/qwada/platform/` 以及 CMake 的 `if(WIN32)` 块中。其他任何
地方都不得出现 `_WIN32`、`_MSC_VER`、`__linux__`、`<windows.h>`、`<sys/mman.h>`、`<unistd.h>` 或裸 OS 调用
（mmap、madvise、pread、pthread/affinity、fork/exec/pipe、dlopen、读 /proc 或 /sys）。`tools/check_platform_boundary.sh`
会强制执行这一点。每个接缝都有 Linux 与 Windows 两份实现，Linux 实现就是你本来会写的那段代码，并在 `tests/platform/`
中有一个两边都运行的测试。路径一律 UTF-8，并经过平台的文件调用。

## Windows 限制

- WDDM 下 pinned memory 受驱动上限约束：整个 arena 无法注册时，pinned 切片被限制在 `RAM/2 - 8 GiB`。
- 大页需要"锁定内存页"特权（Administrators）。没有该特权时 engine 使用 4 KiB 页，并在启动时说明。
- 没有共享 arena 文件，也没有 cgroup 配额。`--ple-io direct` 经由文件缓存成批预取页面。
- `qwada serve` 把 Python 服务器作为子进程运行。
- 连接了显示器的 GPU 可能触发驱动的超时恢复（TDR）。请调高
  `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers` 下的 `TdrDelay`。
- 同时驱动桌面的卡，其空闲 VRAM 会在不同次启动间浮动，贪心输出可能因运行而异。要可复现的输出，请固定
  `expert-cache` 并调高 `vram-reserve-mib`。
- CUDA 报告的空闲 VRAM 是 Windows 给每个程序的预算，低于卡上实际拥有的，因此自动专家缓存停在卡的容量之前。负的
  `vram-reserve-mib` 会超出这个预算（[运行](running.md)）。
- 另一个程序在已满的卡上分配内存，会让 Windows 把引擎内存移到系统 RAM，直到引擎重启。`exclusive-cuda` 让之后启动的 CUDA
  程序不使用引擎的 GPU，WSL2 或容器中的除外（[运行](running.md#gpu-上的其他程序--exclusive-cuda)）。
- 当前版本的 Windows 结果属于开发测试，发布前的全面质量验证仍待完成。报告 Windows 问题时请加上 `windows` 标签。[Qwen4 初次适配的质量测量结果](precision/qwen4-35b-a3b.md#质量)

## 早期跨平台测试结果

据 Adamant 记录，在同一修订版本中，`expert_parity` 和 `pool_test` 在使用 MSVC 的 Windows 与使用 GCC 的 Linux 上均通过。
线程池的输出与串行运行的输出逐位一致。

在上述早期构建中，固定专家层并关闭自适应换入换出时，两个平台的 `struct` 贪心输出有 300 多个 token 一致，`conv` 在第 23 个 token 出现差异，
`prose` 在第 44 个 token 出现差异。同一个构建重复运行时，输出一致。[数值质量](precision/quality.md)
