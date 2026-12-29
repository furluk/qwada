# Building and testing

[简体中文](zh/building.md)

Dependencies and the build commands are in the [installation guide](installation.md). This page has the rest.

## What is in the repository

- `src/`, `include/`: the engine (`qwada`, `qwada-bench`, `qwada-probe`, `qwada-vision`).
- `serve/`: the Python server with the OpenAI and Anthropic API and the stats page.
- `tools/`: the converter (`tools/convert/convert.py`), the `.basalt` reader (`model_file.py`), the quality gate (`ppl_gate.py`), the
  greedy-identity check and the tokenizer.
- `tests/`: parity and unit tests. `data/`: expert profiles (`data/profiles`) and benchmark fixtures (`data/bench`).

The build fetches nothing; the optional CUTLASS headers are [cloned beforehand](installation.md). The ggml and llama.cpp parts QwAda uses (quantization formats, CPU dot products, MMQ) are in `src/` and
`include/qwada/ggml/`, under the MIT licence in `THIRD_PARTY_LICENSES`.

`-DWERROR=ON` makes project warnings errors (CI sets it on Linux).

## Tests

Configure with `-DBUILD_TESTING=ON`, build, and run `ctest --test-dir build`. If tests fail to create fixtures on Windows, point `TEMP` and `TMP` into the build tree.

- Use `ctest --test-dir build -L cpu` for CPU checks and `ctest --test-dir build -L gpu` for GPU checks. `pool_native_test` compares CPU pool output with a serial reference. `native_expert_parity --experts PACK.basalt` checks real NVFP4 expert weights.
- Server tests: `python -m unittest discover -s serve/tests -t .` after `pip install -r requirements-test.txt`.
- Tokenizer parity: register `tokenizer_parity` with `-DQWADA_TOKENIZER_DIR=<a pack's tokenizer/ directory>`.

The test that runs the built engine with every flag needs `bin/qwada`. Two tokenizer tests read the pack's vocabulary and skip without a pack; the same checks run on a synthetic vocabulary in the same file.

The engine tokenizes request text itself (`GENT`). With `--parallel` the server needs the token ids to choose a slot, so it calls the same C++ tokenizer through `bin/qwada-tokenizer` (`.so` or `.dll`, built with `qwada`); without that file it tokenizes in Python, with the same ids. `tokenizer_test` checks the C++ tokenizer on a synthetic vocabulary; `tokenizer_parity` compares its ids with `tools/tokenizer.py` over a corpus (with python3 and the `regex` package; `-DQWADA_TOKENIZER_BIG` adds `--big FILE...` to the corpus). `tokenizer_bench DIR FILE...` times a cold and a warm encode.

`qwada-bench` reads its pre-tokenized prompts from `data/bench` (token ids for Qwen3.8-Flash-Next's tokenizer and template: the three decode prompts and a prefill filler), or from the model's own folder in it (`data/bench/Qwen4-35B-A3B`, `data/bench/Mistral-5-Nano`); run it from the repository root or pass `--fixtures DIR`. `qwada-bench --help` says how the files are made.

`qwada-bench --community` runs the fixed preset `community-1` for the public table in [community runs](community.md). It runs three decode fixtures and two prefill depths (16,384 and 65,536 tokens) once each, with int8 KV and the engine's other defaults. The decode fixtures share one fresh engine process, and each prefill depth starts its own. There are no warm-up passes or repetitions. The bench prints the table and saves the row in `docs/community/benchmarks.json` in the source checkout. Use `--community-file PATH` to write it elsewhere. Review the row, commit it and open a pull request.

```sh
bin/qwada-bench --community --model Qwen3.8-FN-UD-IQ4_XS.basalt --submitter YourName
```

`prefill_16k_tps` and `prefill_64k_tps` are the engine tokens per second of those two prompts; `decode_tps` is the generated tokens of conv, struct and prose over their summed decode time (token-weighted). The row records the engine commit, the GPUs the engine used (main first) with VRAM and enforced power limit from NVML, system RAM, the OS (`Linux`, `Windows` or `WSL2`), the pack's quant label. Every expert must sit in VRAM, the peer GPU or RAM: if the engine would read any from the SSD, the bench stops before measuring, says how many GiB would spill and roughly how much more free RAM is needed, exits non-zero and prints no row. NVML is required; without it, or without a git build, the run stops with a message. Only `--model`, `--submitter`, `--fixtures` (the repository's `data/bench`), `--logs` and `--print-command` are accepted: any other bench option or engine flag changes the workload and is refused. The run uses every visible Ada or Ampere GPU (`--gpu auto`; `--gpu` is refused); pick the cards with `CUDA_VISIBLE_DEVICES`, for example `CUDA_VISIBLE_DEVICES=0` for a single-GPU row. The preset's version changes whenever the workload does.
