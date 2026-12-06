# Contributing to QwAda

[简体中文](CONTRIBUTING.zh-CN.md)

QwAda runs Qwen4-35B-A3B and Qwen3.8-Flash-Next. Development focuses on NVIDIA Ada Lovelace (`sm_89`), and Ampere (`sm_86`) is also in scope. Apply the validation rules below to changes to the engine. [Ada execution and validation](docs/precision/ada.md)

## Scope

- **CUDA on Ada (sm_89) and Ampere (sm_86) only.** No ROCm/HIP, AMD, Intel/SYCL/oneAPI, Apple/Metal, or CPU-only main path (CPU experts held in RAM and `--vision cpu` remain supported). Other NVIDIA architectures are out of scope. Each supported architecture runs validated paths of its own; how Ada and Ampere share code is settled when the Ampere work is reviewed. Unsupported instructions must be replaced with validated implementations for that architecture, not hidden behind launchable empty kernels or trap stubs. Preserve model-format coverage unless a scope change is explicitly approved.
- **Linux and Windows x86-64 are build targets.** CI is configured to build and run CPU tests on both. The maintainer's end-to-end tests and development benchmarks use Windows 11 and an RTX 4090. Selected Linux CPU tests have run in WSL2. Keep the platform implementations in `src/platform/` and the CMake `if(WIN32)` branches. Use the `windows` label for Windows-only issues. [Platform guide](docs/platforms.md)
- **Engine code is platform-neutral.** Outside `src/platform/` and `include/qwada/platform/` there is no `_WIN32`, `_MSC_VER`, `__linux__`, `<windows.h>`, `<sys/mman.h>`, `<unistd.h>` or raw OS call (mmap, madvise, pread, pthread/affinity, fork/exec/pipe, dlopen, /proc or /sys reads). Call the platform layer; when a seam is missing, add it there with a Linux body and a Windows body, the Linux body being the code you would have written anyway, and a test in `tests/platform/` that runs on both. Paths are UTF-8 and go through the platform file calls. `tools/check_platform_boundary.sh` enforces this.
- **Engine log lines carry their level.** A line to stderr goes through `include/qwada/log.hpp` (`qwada::log::info`, `warn` or `error`), which writes `qwada <area>: [warning: |error: ]<text>`; the server and the terminal read the level from that marker and never from the words. A warning is a fallback or a lost function, an error is a failure or a refusal, everything else is info. `tools/check_stderr_logging.sh` fails when engine code names stderr anywhere else.
- **No `.bat` or PowerShell scripts** are added to the tree. A documented build recipe that calls the toolchain's own scripts (`vcvarsall.bat`, say) from a shell is not one.
- **One fast path.** No per-user tuning flags or alternative kernels selected at run time. A change that wins replaces the old path; a change that doesn't win isn't merged. A/B and diagnostic flags are off by default and are not documented as settings. User-facing settings are limited to model, context, multi-GPU and serving options.
- **No shims and no dead code.** A removed or renamed flag, option, field or code path is simply gone: no alias, no fallback, no "was retired" message. The normal unknown-flag error covers it. Code nothing uses is deleted in its own commit.
- **Defaults are measured.** A default, or an automatic pick that replaces one, changes only after a measured run on hardware where it is picked.
- **No environment-variable knobs.** Everything the engine reads is a command-line flag or a config entry; diagnostics (profiling, timing, logs) are flags too, off by default.
- **Decode comes first.** A prefill gain never costs decode speed; every prefill change shows a decode number too.

## Code structure

- **Shared code is model-agnostic.** It sees a model only through the adapter, a model's own code stays in `src/models/<model>`, and a change for one model leaves the others' output and speed as they were. See [adding a model](docs/adding-a-model.md).
- **Logic exists once.** What two models need lives in shared code and takes each model's numbers as parameters. Follow the existing pattern before adding a new one.
- **One serving loop** runs every request of every model; a model plugs into it and never forks it. See [persistent serving](src/program/serve/README.md).
- **The engine does the work, the server serves.** Tokenizing and per-request work run in C++. `serve/` parses, routes and streams, names no model, and never repairs model output; constrained decoding (grammar) handles structure.
- **Build structure: no slow TU.** A clean Release build must finish in under 10 minutes on 32 threads, and nvcc compiles a translation unit on one core, so the build takes as long as its slowest `.cu`. Keep every `.cu` to about a minute or two alone: a kernel that is instantiated in several variants (like `dm_peer_kernel`) gets one `.cu` per variant, behind a getter that returns its address (no relocatable device code), and shared device code goes in a header with no kernel in it. A `.cu` does not include another `.cu` (`tools/check_cu_includes.sh` fails on a new one; `tools/cu_includes.allow` lists the few that must inline). Time a new or changed `.cu` alone (`nvcc --time`) and report it with the change.

## What every change must include

Verify the behavior affected by the change. For documentation edits, check the affected commands and links and update the matching translation. Changes to engine execution use the checks below as applicable.

1. **A parity test** for every new or changed kernel: random inputs plus the real model geometry, compared against (a) the current QwAda kernel it replaces and (b) the plain CPU reference for that operation (dequantize, then accumulate in double precision). Report the max absolute and relative error against both. A kernel meant to be bitwise-neutral must match the frozen output hashes of the current kernels. The output for a token must not depend on the batch/window width or the token's position in it; the test must check that.
2. **A profile.** Give a microbench line for the kernel: µs per call and achieved GB/s (or TFLOP/s) against the bytes or FLOPs it must move. Give an end-to-end number from `qwada-bench`: ms per decode window and passes/s, not only tok/s, which drafting luck moves.
3. **A quality check:**
   - Bitwise-identical output: show the greedy-identity check against the previous build. Pin the expert tiers, since changes in GPU module size move the auto-sized tiers and change rounding.
   - Changed numerics (new reduction order, precision, quantization): run the perplexity/KLD gate against the BF16 reference ([docs/precision/quality.md](docs/precision/quality.md#the-bf16-reference)) through the decode path. Report PPL, mean KLD and top-1 agreement next to the previous build's. Large changes need the full 100-chunk run, not just the 20-chunk quick gate. The `docs/precision/` page that covers the change is updated in the same change, with fresh numbers where it quotes them.
4. **Benchmark hygiene:**
   - Headline benchmark results come from the maintainer's own runs. Label agent-run A/B tests as development results.
   - Every performance number states the enforced GPU power limit, and A/B runs match it.
   - A/B comparisons alternate the two builds in the same session (ABBA), with the expert tiers pinned to the same placement in both. Numbers taken in different sessions drift and aren't comparable.
   - Run the real engine with a representative expert placement. Headline and community results use cold first runs with experts off the SSD. For development comparisons, state the warm-up, repetition count, and which runs you measured.
   - A claim that something can't get faster comes with a per-step breakdown against the measured hardware limit.
   - Keep warm-up and fixture order as `qwada-bench` defines them.

## Code style

- Kernels are `__device__` stage functions that take their block/warp index as an argument, with thin `__global__` wrappers, so they can be fused into persistent kernels.
- Comments are brief and stateless: what the code does and why. No hardware names, measured numbers, dates or history in comments. Those belong in the commit message or the PR.
- Do not use TMA, distributed shared memory, thread-block clusters, programmatic dependent launch, or native FP4 instructions: the target does not support them.
- Keep adapted third-party code's license headers intact (ggml/llama.cpp is MIT).

## Commits and pull requests

- Small, logical commits with the message style `area: what it does`. Each commit must build. A small change across areas is one commit.
- No personal names or serving configurations in commit messages, comments or docs.
- Ported or adapted work keeps its original authors as `Co-Authored-By` lines.
- Never amend or force-push shared branches; add new commits.
- No notes, scratch files or generated reports in the repo.
- Docs: no file over 300 lines; split a longer topic into a folder of files; keep docs short, stateless and free of duplication. Web UI text uses proper casing ("QwAda") and no em dashes.
- Docs are bilingual: every English doc file has a Simplified Chinese counterpart (`docs/` mirrored under `docs/zh/`, `README.zh-CN.md`, `CONTRIBUTING.zh-CN.md`), cross-linked at the top. Change both files of a pair in the same commit. See `AGENTS.md` for the full rule.
- Describe what changed and how you verified it. For engine changes, include the applicable parity and quality results and before-and-after measurements from the microbenchmark and `qwada-bench`. Include the GPU power limit with benchmark results.

## Other ways to help

- Cannot contribute code? Add a benchmark run from your hardware to the community table (details in [community runs](docs/community.md)):
  1. Run `qwada-bench --community --model PACK --submitter YourName`. It adds the row to `docs/community/benchmarks.json` ([building](docs/building.md)).
  2. Review the row. After a hand edit, format and check it with `python3 tools/check_benchmarks.py --fix docs/community/benchmarks.json`.
  3. Commit it.
  4. Open a pull request; the `pages` workflow runs the same check.
  5. Where GitHub Pages is enabled, the workflow publishes merged rows to the runs page.
- Build and inference reports from native Linux, other Windows setups, and other Ada or Ampere GPUs help extend test coverage. Include your OS, CPU, GPU, NVIDIA driver, CUDA version, model pack, command, and relevant logs. Tests on multi-GPU systems help cover peer expert execution.

## License

QwAda is MIT licensed and is based on Strata (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors). By contributing you agree your contribution is licensed under the same terms. See `LICENSE` and `THIRD_PARTY_LICENSES`.
