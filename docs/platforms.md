# Platforms

[简体中文](zh/platforms.md)

QwAda targets Linux and Windows on x86-64, with NVIDIA Ada Lovelace (`sm_89`) and Ampere (`sm_86`) build targets.
The maintainer's end-to-end inference tests and benchmarks use Windows 11 x64 and an RTX 4090. The Linux
build compiles in an Ubuntu 24.04 container in WSL2 on the same machine with GCC 13.3, CUDA 13.0 and the CI's settings, and its CPU and
GPU tests pass there. Qwen4 answers text and image requests from the release archive in the same place. The CI workflow is configured to build both architectures and run CPU tests on Ubuntu 24.04
and Windows Server 2022. Native Linux inference, other Windows versions, and other GPUs are outside the maintainer's current
validation coverage. [Ada execution and validation](precision/ada.md)

## Requirements

| | Linux | Windows |
| --- | --- | --- |
| OS | Linux x86-64 (build target) | Windows 11 x64 (tested on the maintainer's machine) |
| CPU | AVX2, FMA, and F16C | AVX2, FMA, and F16C |
| Compiler, build | GCC 13+, CMake 3.24+, Ninja for Quick Start | CUDA-compatible MSVC, CMake 3.24+, Ninja for Quick Start |
| CUDA, Python | CUDA 13.0+, Python 3.10+ for server and tools | CUDA 13.0+, Python 3.10+ for server and tools |
| GPU | NVIDIA Ada Lovelace (sm_89) or Ampere (sm_86); optional second GPU as a peer expert tier (`gpu 0,1`) | NVIDIA Ada Lovelace (sm_89) or Ampere (sm_86); optional second GPU as a peer expert tier (`gpu 0,1`) |

[Installation](installation.md) has the steps for both systems. The local Windows build uses CUDA 13.3 and the MSVC 14.51 toolset from Build Tools for Visual Studio 2026. NVIDIA lists Windows
10 22H2 for CUDA 13.3. The maintainer has tested QwAda on Windows 11. [NVIDIA CUDA 13.3 Windows guide](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-installation-guide-microsoft-windows/index.html#system-requirements)

## Compiler choice

A newer CUDA Toolkit does not make the engine faster. Windows development A/B against CUDA 13.3, RTX 4090 at 450 W:

| | CUDA 13.5 Update 1 | CUDA 13.5 Update 1, new LLVM backend |
| --- | --- | --- |
| Qwen4, time per drafting step | same (±0.5%) | about 5% slower |
| Flash-Next and Mistral 5 Nano | no measurable difference | no clear difference |
| CPU and GPU tests | pass | `dec_gdn_parity`, `qsa_cutlass_parity` and `gdn_head_split_parity` fail |
| Qwen4 greedy replies | identical | different |

- **New LLVM backend:** do not use it. `nvcc` 13.5 keeps the LLVM 7 backend as the default for Ada. The newer one is behind the
  undocumented `-nvvm-version=nvvm-latest`; `nvcc` rejects the `-nvvm-latest` that libNVVM and nvlink accept. It rounds
  differently in each variant of a kernel, so a result depends on how many tokens a step verifies, and drafted greedy replies change
  between runs.
- **MSVC 14.52:** CUDA 13.3 crashes with it. CUDA 13.5 Update 1 builds the engine with it, but the compiler itself fails on
  `dflash2_parity.cpp` (`C1001`), so a build with tests needs 14.51.
- **CUTLASS 4.9.1:** the C++ headers match 4.9.0 except for the version number. Its speed fixes are in the Python CuTe DSL, which
  QwAda does not use.

## Release archives

The [release page](https://github.com/furluk/qwada/releases) offers `qwada-vX.Y.Z-linux-x64.tar.gz` and `qwada-vX.Y.Z-windows-x64.zip`.
Each archive contains the executables with the cuBLAS and CUDA runtime libraries they load, server, Python model conversion and migration tools, configurations, profiles, benchmark fixtures,
and bilingual documentation with its assets. The CUDA Toolkit is not needed. Download model weights separately.

- An NVIDIA driver compatible with the CUDA version used to build the archive. The release workflow uses CUDA 13.0.x. NVIDIA lists
  580.95.05 as the corresponding Linux driver for CUDA 13.0.2. Windows users install the appropriate NVIDIA driver separately.
  [CUDA 13.0.2 driver notes](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/index.html#cuda-driver)
- On Windows, the x64 Microsoft Visual C++ Redistributable. [Microsoft download](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
- Python 3.10 or newer. The Quick Start installs the Python dependencies, including the Hugging Face CLI for model downloads.

Extract the archive, open its top directory, and follow the Quick Start from [Install Python dependencies](../README.md#install-python-dependencies).
Run `qwada-bench` from that directory so it can find `data/bench`.

## Platform code

OS code lives only in `src/platform/` and `include/qwada/platform/`, and CMake `if(WIN32)` blocks. Anywhere else there is no `_WIN32`,
`_MSC_VER`, `__linux__`, `<windows.h>`, `<sys/mman.h>`, `<unistd.h>` or raw OS call (mmap, madvise, pread, pthread/affinity,
fork/exec/pipe, dlopen, /proc or /sys reads). `tools/check_platform_boundary.sh` enforces it. Each seam has a Linux and a Windows body,
the Linux body being the code you would have written anyway, and a test in `tests/platform/` that runs on both. Paths are UTF-8 and go
through the platform file calls.

## Windows limitations

- Pinned memory is capped under WDDM: the pinned slices are limited to `RAM/2 - 8 GiB` when the whole arena cannot be registered.
- Large pages need "Lock pages in memory" (Administrators). Without it the engine uses 4 KiB pages and says so at start.
- No shared arena files and no cgroup limits. `--ple-io direct` prefetches pages in batches through the file cache.
- `qwada serve` runs the Python server as a child.
- A display-attached GPU can hit the driver's timeout (TDR). Raise `TdrDelay` under `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers`.
- A card that drives the desktop has VRAM that moves between starts, so greedy output can differ run to run. Pin `expert-cache` and raise
  `vram-reserve-mib` for reproducible output.
- The free VRAM CUDA reports is the budget Windows gives each program, below what the card has, so the auto expert cache stops short
  of the card. A negative `vram-reserve-mib` goes past the budget ([running](running.md)).
- Another program that allocates on a full card makes Windows move engine memory to system RAM until the engine restarts.
  `exclusive-cuda` keeps CUDA programs started later off the engine's GPUs, except in WSL2 or containers ([running](running.md#other-programs-on-the-gpu---exclusive-cuda)).
- Windows results for this checkout are development measurements. The release-wide quality gate remains open. Report Windows problems with the `windows` label. [Qwen4 bring-up quality results](precision/qwen4-35b-a3b.md#quality)

## Earlier cross-platform results

Adamant recorded that `expert_parity` and `pool_test` passed on the same revision with MSVC on Windows and GCC on Linux.
The pool output matched the serial run bit for bit.

In those earlier builds, with tiers pinned and adaptive swaps off, greedy `struct` output matched over 300 tokens, while `conv` diverged
at token 23 and `prose` at token 44. Each build reproduced its own output across runs. [Numerical quality](precision/quality.md)
