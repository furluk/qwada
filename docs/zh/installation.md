# 安装

[English](../installation.md)

本页介绍如何在 Ubuntu 24.04 或 Windows 11 x64 上从源码构建 QwAda。若使用预构建的归档，请改为安装其
[运行时](platforms.md#发布归档)。

## 需要安装什么

| | Ubuntu 24.04 | Windows 11 | 用途 |
|---|---|---|---|
| NVIDIA 驱动 | 580 或更新版本 | 当前版本 | 运行 |
| CUDA Toolkit | 13.0 | 13.3 | 构建；其运行时库也用于运行 |
| C++ 编译器 | GCC 13 | MSVC 14.51 | 构建 |
| CMake、Ninja、Git | 来自 Ubuntu | winget | 构建 |
| CUTLASS 头文件 | 4.9.0 | 4.9.0 | 以最快速度读取提示词和编码图片 |
| Python | 3.12 | 3.13 | 服务器和模型工具 |
| ffmpeg（可选） | 来自 Ubuntu | winget | 视频输入 |

以上是下文步骤所用的版本。最低版本和支持的 GPU 见[系统要求](platforms.md#系统要求)。

## Ubuntu 24.04

安装构建工具、Python 和 ffmpeg：

```sh
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build git wget python3 python3-venv ffmpeg
```

从 NVIDIA 的软件源安装 QwAda 用到的 CUDA Toolkit 组件：

```sh
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-crt-13-0 cuda-cccl-13-0 cuda-nvrtc-dev-13-0 libcublas-dev-13-0
export PATH=/usr/local/cuda-13.0/bin:$PATH
```

把 `export` 这一行加入 `~/.bashrc`，新的 shell 才会保留该设置。如果 `nvidia-smi` 没有列出 GPU，请用
`sudo ubuntu-drivers install` 安装驱动并重启。

获取源码和 CUTLASS 头文件，然后构建：

```sh
git clone https://github.com/furluk/qwada.git
cd qwada
git clone --depth 1 --branch v4.9.0 https://github.com/NVIDIA/cutlass.git third_party/cutlass
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Windows 11

1. 安装当前版本的 [NVIDIA 驱动](https://www.nvidia.com/Download/index.aspx)。
2. 安装 [Visual Studio 2026 生成工具](https://visualstudio.microsoft.com/downloads/)，选择工作负载
   **使用 C++ 的桌面开发**，并在**单个组件**中另外选择适用于 x64/x86 的 **MSVC v14.51**。
3. 在命令提示符中安装其余软件。请在安装 Visual Studio 之后再安装 CUDA。

```bat
winget install --id Nvidia.CUDA --version 13.3
winget install --id Kitware.CMake
winget install --id Ninja-build.Ninja
winget install --id Git.Git
winget install --id Python.Python.3.13
winget install --id Gyan.FFmpeg
```

打开新的命令提示符并选择编译器。版本号很重要：Visual Studio 默认使用最新的编译器，而 CUDA 13.3 遇到 14.52 会崩溃
（`'cudafe++' died with status 0xC0000005`）。

```bat
"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64 -vcvars_ver=14.51
```

在同一窗口中获取源码和 CUTLASS 头文件，然后构建：

```bat
git clone https://github.com/furluk/qwada.git
cd qwada
git clone --depth 1 --branch v4.9.0 https://github.com/NVIDIA/cutlass.git third_party/cutlass
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## 检查构建结果

程序位于 `bin/`。`bin/qwada --help` 列出所有选项，不需要 GPU。

- **CUTLASS：**第一条 `cmake` 命令找到头文件时会输出 `Fused prefill: CUTLASS`。没有这些头文件也能完成构建，但会改用分开的内核：
  Qwen4 读取提示词慢 3–5%，编码图片慢 10%；Flash-Next 读取提示词的速度不变（开发阶段 A/B 对比，RTX 4090，450 W）。
  头文件在其他目录时，请加上 `-DQWADA_CUTLASS_ROOT=/path/to/cutlass`。
- **GPU 架构：**默认面向 Ada（`sm_89`）构建。Ampere 请加上 `-DCMAKE_CUDA_ARCHITECTURES=86`，同时构建两种架构请加上
  `-DCMAKE_CUDA_ARCHITECTURES="86;89"`。[Ada 和 Ampere 的验证情况](precision/ada.md)
- **内存：**`-j` 会为每个 CPU 线程运行一个编译器。如果构建时内存不足，请指定较小的数字，例如 `-j 8`。
- **测试：**见[构建与测试](building.md#测试)。

接下来按 README 安装 [Python 依赖](../../README.zh-CN.md#安装-python-依赖)，然后运行[设置向导](setup.md)。
