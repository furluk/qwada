# 平台

[English](../platforms.md)

QwAda 面向 x86-64 的 Linux 和 Windows，支持构建 NVIDIA Ada Lovelace（`sm_89`）和 Ampere（`sm_86`）目标。
维护者在 Windows 11 x64 和 RTX 4090 上进行了端到端推理测试和基准测试，并在同一台机器的 WSL2 中运行了部分 Linux CPU 测试。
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

本机 Windows 构建使用 CUDA 13.3 和 Visual Studio 2026 生成工具中的 MSVC 19.51 工具集。NVIDIA 将 Windows 10 22H2 列为 CUDA 13.3
支持的系统。维护者是在 Windows 11 上测试 QwAda 的。[NVIDIA CUDA 13.3 Windows 安装指南](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-installation-guide-microsoft-windows/index.html#system-requirements)

## 发布归档

`tools/package_release.py` 把已构建的目录树打包成 `qwada-vX.Y.Z-linux-x64.tar.gz` 或 `qwada-vX.Y.Z-windows-x64.zip`：
`bin/`（`qwada`、`qwada-bench`、`qwada-probe`、`qwada-vision`）、`serve/`、`tools/`（服务器导入的部分）、`data/`、`docs/`、
`requirements.txt` 和许可证。归档里不含 CUDA 库，也不含 Python 环境。需要：

- 与构建归档时使用的 CUDA 版本兼容的 NVIDIA 驱动。发布工作流使用 CUDA 13.0.x。NVIDIA 为 CUDA 13.0.2 列出的对应 Linux 驱动版本为
  580.95.05。在 Windows 上需单独安装适用的 NVIDIA 驱动。[CUDA 13.0.2 驱动说明](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/index.html#cuda-driver)
- 库路径上的 CUDA 13 运行时库（cudart、cuBLAS）（Windows 上在 `PATH` 中）。
- Python 3.10+，并在归档顶层目录的 `.venv` 中装好依赖；`bin/qwada serve` 在它存在时会使用它：

```sh
cd qwada-vX.Y.Z-linux-x64                   # tar xzf the archive first; on Windows unzip it
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Windows 上：`py -3 -m venv .venv`，然后 `.venv\Scripts\pip install -r requirements.txt`。之后从模型下载那一步起照 README 的
快速开始做：`bin/qwada serve --config qwada_config.json`。请在顶层目录运行 `qwada-bench`（它读取 `data/bench`）。

## 平台代码

与操作系统相关的代码只存在于 `src/platform/`、`include/qwada/platform/` 以及 CMake 的 `if(WIN32)` 块中。其他任何
地方都不得出现 `_WIN32`、`_MSC_VER`、`__linux__`、`<windows.h>`、`<sys/mman.h>`、`<unistd.h>` 或裸 OS 调用
（mmap、madvise、pread、pthread/affinity、fork/exec/pipe、dlopen、读 /proc 或 /sys）。`tools/check_platform_boundary.sh`
会强制执行这一点。每个接缝都有 Linux 与 Windows 两份实现，Linux 实现就是你本来会写的那段代码，并在 `tests/platform/`
中有一个两边都运行的测试。路径一律 UTF-8，并经过平台的文件调用。

## Windows 限制

- WDDM 下 pinned memory 受驱动上限约束：整个 arena 无法注册时，pinned 切片被限制在 `RAM/2 - 8 GiB`。
- 大页需要"锁定内存页"特权（Administrators）。没有该特权时 engine 使用 4 KiB 页，并在启动时说明。
- 没有共享 arena 文件，也没有 cgroup 配额。`--ple-io direct` 经由文件缓存读取。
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

## 在 Windows 上构建

在 Developer 命令提示符中运行（或先调用 `vcvarsall.bat x64`）：

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build -j
ctest --test-dir build -L cpu -j 8 --output-on-failure
```

若测试创建 fixture 失败，把 `TEMP` 与 `TMP` 指向构建目录树内。CUDA 13.2+ 的头文件需要 `/Zc:preprocessor`；CMakeLists
会给 nvcc 的主机编译器传这个 flag。

## 早期跨平台测试结果

据 Adamant 记录，在同一修订版本中，`expert_parity` 和 `pool_test` 在使用 MSVC 的 Windows 与使用 GCC 的 Linux 上均通过。
线程池的输出与串行运行的输出逐位一致。

在上述早期构建中，固定专家层并关闭自适应换入换出时，两个平台的 `struct` 贪心输出有 300 多个 token 一致，`conv` 在第 23 个 token 出现差异，
`prose` 在第 44 个 token 出现差异。同一个构建重复运行时，输出一致。[数值质量](precision/quality.md)
