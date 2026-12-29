# 构建与测试

[English](../building.md)

依赖和构建命令见[安装指南](installation.md)。本页是其余内容。

## 仓库里有什么

- `src/`、`include/`：引擎（`qwada`、`qwada-bench`、`qwada-probe`、`qwada-vision`）。
- `serve/`：带 OpenAI 与 Anthropic API 以及统计页面的 Python 服务器。
- `tools/`：转换器（`tools/convert/convert.py`）、`.basalt` 读写器（`model_file.py`）、质量关卡（`ppl_gate.py`）、贪心一致性检查和分词器。
- `tests/`：一致性与单元测试。`data/`：专家 profile（`data/profiles`）和基准 fixture（`data/bench`）。

构建不拉取任何东西；可选的 CUTLASS 头文件需[事先克隆](installation.md)。QwAda 用到的 ggml 与 llama.cpp 部分（量化格式、CPU 点积、MMQ）位于 `src/` 和 `include/qwada/ggml/`，以 `THIRD_PARTY_LICENSES` 中的 MIT 许可证发布。

`-DWERROR=ON` 会把项目警告变成错误（CI 在 Linux 上开启）。

## 测试

用 `-DBUILD_TESTING=ON` 配置、构建，然后运行 `ctest --test-dir build`。若 Windows 上的测试创建 fixture 失败，把 `TEMP` 与 `TMP` 指向构建目录树内。

- 使用 `ctest --test-dir build -L cpu` 运行 CPU 测试，使用 `ctest --test-dir build -L gpu` 运行 GPU 测试。`pool_native_test` 对照串行参考验证 CPU 线程池输出。`native_expert_parity --experts PACK.basalt` 检查实际的 NVFP4 专家权重。
- 服务器测试：先 `pip install -r requirements-test.txt`，再运行 `python -m unittest discover -s serve/tests -t .`。
- 分词器一致性：用 `-DQWADA_TOKENIZER_DIR=<pack 的 tokenizer/ 目录>` 注册 `tokenizer_parity`。

用全部标志运行已构建引擎的那个测试需要 `bin/qwada`。两个分词器测试读取 pack 的词表，没有 pack 时跳过；同样的检查会在同一文件里用合成词表运行。

引擎自己完成请求文本的分词（`GENT`）。使用 `--parallel` 时，服务器需要 token id 来选择槽位，因此通过 `bin/qwada-tokenizer`（`.so` 或 `.dll`，随 `qwada` 一起构建）调用同一个 C++ 分词器；没有这个文件时它用 Python 分词，得到的 id 相同。`tokenizer_test` 在合成词表上检查 C++ 分词器；`tokenizer_parity` 在一个语料库上把它产生的 id 与 `tools/tokenizer.py` 比较（需要 python3 和 `regex` 包；`-DQWADA_TOKENIZER_BIG` 给语料库加上 `--big FILE...`）。`tokenizer_bench DIR FILE...` 对一次冷编码和一次热编码计时。

`qwada-bench` 从 `data/bench` 读取预分词的提示词（Qwen3.8-Flash-Next 的分词器与模板下的 token id：三个 decode 提示词和一个 prefill 填充文本），或从其中该模型自己的文件夹读取（`data/bench/Qwen4-35B-A3B`、`data/bench/Mistral-5-Nano`）；请在仓库根目录运行它，或传 `--fixtures DIR`。`qwada-bench --help` 会说明这些文件的制作方法。

`qwada-bench --community` 使用固定预设 `community-1`，为[社区实测](community.md)提供结果。它使用 int8 KV 和引擎的其他默认设置，对三个解码样本和两种预填充长度（16,384 和 65,536 个 token）各测试一次。解码样本共用一个新启动的引擎进程，两种预填充长度各启动一个引擎进程。测试不预热，也不重复运行。工具会打印表格，并把结果保存到源码目录的 `docs/community/benchmarks.json`。可用 `--community-file PATH` 指定其他位置。检查记录后，请提交并创建 pull request。

```sh
bin/qwada-bench --community --model Qwen3.8-FN-UD-IQ4_XS.basalt --submitter YourName
```

`prefill_16k_tps` 和 `prefill_64k_tps` 是这两个提示词的引擎每秒 token 数；`decode_tps` 是 conv、struct、prose 的生成 token 数除以其 decode 时间之和（按 token 加权）。该行记录引擎 commit、引擎用到的 GPU（主卡在前）及其来自 NVML 的 VRAM 和强制功耗限制、系统 RAM、操作系统（`Linux`、`Windows` 或 `WSL2`）、pack 的量化标签。每个专家都必须位于 VRAM、对等 GPU 或 RAM 中：若引擎会从 SSD 读取任何专家，bench 会在测量前停止，说明会溢出多少 GiB、大约还需要多少空闲 RAM，以非零退出码结束且不打印行。必须有 NVML；没有它、或不是 git 构建时，运行会带着提示停止。只接受 `--model`、`--submitter`、`--fixtures`（仓库的 `data/bench`）、`--logs` 和 `--print-command`：任何其他 bench 选项或引擎标志都会改变负载，会被拒绝。运行会使用每一块可见的 Ada 或 Ampere GPU（`--gpu auto`；`--gpu` 会被拒绝）；用 `CUDA_VISIBLE_DEVICES` 选卡，例如单 GPU 行用 `CUDA_VISIBLE_DEVICES=0`。负载一变，预设的版本号就会变。
