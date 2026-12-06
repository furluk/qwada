# Platforms

[简体中文](zh/platforms.md)

QwAda targets Linux and Windows on x86-64, with NVIDIA Ada Lovelace (`sm_89`) and Ampere (`sm_86`) build targets.
The maintainer's end-to-end inference tests and benchmarks use Windows 11 x64 and an RTX 4090. Selected Linux CPU tests
have run in WSL2 on the same machine. The CI workflow is configured to build both architectures and run CPU tests on Ubuntu 24.04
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

The local Windows build uses CUDA 13.3 and the MSVC 19.51 toolset from Build Tools for Visual Studio 2026. NVIDIA lists Windows
10 22H2 for CUDA 13.3. The maintainer has tested QwAda on Windows 11. [NVIDIA CUDA 13.3 Windows guide](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-installation-guide-microsoft-windows/index.html#system-requirements)

## Release archives

`tools/package_release.py` packs a built tree into `qwada-vX.Y.Z-linux-x64.tar.gz` or `qwada-vX.Y.Z-windows-x64.zip`: `bin/` (`qwada`, `qwada-bench`,
`qwada-probe`, `qwada-vision`), `serve/`, `tools/` (what the server imports), `data/`, `docs/`, `requirements.txt` and the licences.
They hold no CUDA libraries and no Python environment. Needs:

- An NVIDIA driver compatible with the CUDA version used to build the archive. The release workflow uses CUDA 13.0.x. NVIDIA lists
  580.95.05 as the corresponding Linux driver for CUDA 13.0.2. Windows users install the appropriate NVIDIA driver separately.
  [CUDA 13.0.2 driver notes](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/index.html#cuda-driver)
- The CUDA 13 runtime libraries (cudart, cuBLAS) on the library path (`PATH` on Windows).
- Python 3.10+ with the requirements in a `.venv` at the archive's top directory, which `bin/qwada serve` uses when it is there:

```sh
cd qwada-vX.Y.Z-linux-x64                   # tar xzf the archive first; on Windows unzip it
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

On Windows: `py -3 -m venv .venv` then `.venv\Scripts\pip install -r requirements.txt`. Then follow the README's quick start from the
model download on: `bin/qwada serve --config qwada_config.json`. Run `qwada-bench` from the top directory (it reads `data/bench`).

## Platform code

OS code lives only in `src/platform/` and `include/qwada/platform/`, and CMake `if(WIN32)` blocks. Anywhere else there is no `_WIN32`,
`_MSC_VER`, `__linux__`, `<windows.h>`, `<sys/mman.h>`, `<unistd.h>` or raw OS call (mmap, madvise, pread, pthread/affinity,
fork/exec/pipe, dlopen, /proc or /sys reads). `tools/check_platform_boundary.sh` enforces it. Each seam has a Linux and a Windows body,
the Linux body being the code you would have written anyway, and a test in `tests/platform/` that runs on both. Paths are UTF-8 and go
through the platform file calls.

## Windows limitations

- Pinned memory is capped under WDDM: the pinned slices are limited to `RAM/2 - 8 GiB` when the whole arena cannot be registered.
- Large pages need "Lock pages in memory" (Administrators). Without it the engine uses 4 KiB pages and says so at start.
- No shared arena files and no cgroup limits. `--ple-io direct` reads through the file cache.
- `qwada serve` runs the Python server as a child.
- A display-attached GPU can hit the driver's timeout (TDR). Raise `TdrDelay` under `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers`.
- A card that drives the desktop has VRAM that moves between starts, so greedy output can differ run to run. Pin `expert-cache` and raise
  `vram-reserve-mib` for reproducible output.
- The free VRAM CUDA reports is the budget Windows gives each program, below what the card has, so the auto expert cache stops short
  of the card. A negative `vram-reserve-mib` goes past the budget ([running](running.md)).
- Another program that allocates on a full card makes Windows move engine memory to system RAM until the engine restarts.
  `exclusive-cuda` keeps CUDA programs started later off the engine's GPUs, except in WSL2 or containers ([running](running.md#other-programs-on-the-gpu---exclusive-cuda)).
- Windows results for this checkout are development measurements. The release-wide quality gate remains open. Report Windows problems with the `windows` label. [Qwen4 bring-up quality results](precision/qwen4-35b-a3b.md#quality)

## Building on Windows

From a Developer command prompt (or after `vcvarsall.bat x64`):

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build -j
ctest --test-dir build -L cpu -j 8 --output-on-failure
```

If tests fail to create fixtures, point `TEMP` and `TMP` into the build tree. CUDA 13.2+ headers need `/Zc:preprocessor`; the CMakeLists
passes it to nvcc's host compiler.

## Earlier cross-platform results

Adamant recorded that `expert_parity` and `pool_test` passed on the same revision with MSVC on Windows and GCC on Linux.
The pool output matched the serial run bit for bit.

In those earlier builds, with tiers pinned and adaptive swaps off, greedy `struct` output matched over 300 tokens, while `conv` diverged
at token 23 and `prose` at token 44. Each build reproduced its own output across runs. [Numerical quality](precision/quality.md)
