# Installation

[简体中文](zh/installation.md)

This page builds QwAda from source on Ubuntu 24.04 or Windows 11 x64. For a prebuilt archive, install its
[runtimes](platforms.md#release-archives) instead.

## What gets installed

| | Ubuntu 24.04 | Windows 11 | Needed for |
|---|---|---|---|
| NVIDIA driver | 580 or newer | current | Running |
| CUDA Toolkit | 13.0 | 13.3 | Building, and its runtime libraries for running |
| C++ compiler | GCC 13 | MSVC 14.51 | Building |
| CMake, Ninja, Git | from Ubuntu | winget | Building |
| CUTLASS headers | 4.9.0 | 4.9.0 | Fastest prompt reading and image encoding |
| Python | 3.12 | 3.13 | Server and model tools |
| ffmpeg, optional | from Ubuntu | winget | Video input |

These are the versions the steps below use. [Requirements](platforms.md#requirements) has the minimum versions and the
supported GPUs.

## Ubuntu 24.04

Install the build tools, Python and ffmpeg:

```sh
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build git wget python3 python3-venv ffmpeg
```

Install the parts of the CUDA Toolkit that QwAda uses, from NVIDIA's repository:

```sh
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-crt-13-0 cuda-cccl-13-0 cuda-nvrtc-dev-13-0 libcublas-dev-13-0
export PATH=/usr/local/cuda-13.0/bin:$PATH
```

Add the `export` line to `~/.bashrc` to keep it for new shells. If `nvidia-smi` does not list the GPU, install the driver
with `sudo ubuntu-drivers install` and restart.

Get the source and the CUTLASS headers, then build:

```sh
git clone https://github.com/furluk/qwada.git
cd qwada
git clone --depth 1 --branch v4.9.0 https://github.com/NVIDIA/cutlass.git third_party/cutlass
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Windows 11

1. Install the current [NVIDIA driver](https://www.nvidia.com/Download/index.aspx).
2. Install [Build Tools for Visual Studio 2026](https://visualstudio.microsoft.com/downloads/) with the workload
   **Desktop development with C++**. Under **Individual components**, also select **MSVC v14.51** for x64/x86.
3. Install the rest from a Command Prompt. Install CUDA after Visual Studio.

```bat
winget install --id Nvidia.CUDA --version 13.3
winget install --id Kitware.CMake
winget install --id Ninja-build.Ninja
winget install --id Git.Git
winget install --id Python.Python.3.13
winget install --id Gyan.FFmpeg
```

Open a new Command Prompt and select the compiler. The number matters: Visual Studio picks its newest compiler by default,
and CUDA 13.3 crashes with 14.52 (`'cudafe++' died with status 0xC0000005`).

```bat
"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64 -vcvars_ver=14.51
```

In the same window, get the source and the CUTLASS headers, then build:

```bat
git clone https://github.com/furluk/qwada.git
cd qwada
git clone --depth 1 --branch v4.9.0 https://github.com/NVIDIA/cutlass.git third_party/cutlass
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Check the build

The programs are in `bin/`. `bin/qwada --help` lists the options and needs no GPU.

- **CUTLASS:** the first `cmake` command prints `Fused prefill: CUTLASS` when it found the headers. Without them the build
  still works, with separate kernels: Qwen4 reads prompts 3–5% slower and encodes images 10% slower, and Flash-Next reads
  prompts at the same speed (development A/B, RTX 4090 at 450 W). For headers in another folder, add
  `-DQWADA_CUTLASS_ROOT=/path/to/cutlass`.
- **GPU generation:** the build targets Ada (`sm_89`). Add `-DCMAKE_CUDA_ARCHITECTURES=86` for Ampere, or
  `-DCMAKE_CUDA_ARCHITECTURES="86;89"` for both. [Ada and Ampere validation](precision/ada.md)
- **Memory:** `-j` runs one compiler per CPU thread. If the build runs out of RAM, give a lower number, such as `-j 8`.
- **Tests:** see [building and testing](building.md#tests).

Continue with the [Python dependencies](../README.md#install-python-dependencies) in the README, then run the [setup](setup.md).
