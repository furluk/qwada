# Community runs

[简体中文](zh/community.md)

The `runs` list contains community submissions, including historical Basalt and Blackwell results inherited with the fork. Use the recorded engine revision, model, preset, hardware, and power limit when interpreting a row. [Benchmark data](community/benchmarks.json)

The `development_runs` list records the maintainer's warmed long-context measurements. It gives the prompt and context lengths in tokens and records direct engine timings alongside the prefill and per-fixture decode rates from `qwada-bench`. [Development benchmark method](../README.md#measured-on-ada)

## Add your run

1. Free the GPUs, then run `qwada-bench --community --model PACK --submitter NAME`. It starts one engine for the decode fixtures and one for each prefill depth, reports load progress on stderr, and prints and saves the row. It uses the supported Ada and Ampere cards visible to the process. For a single-card run, expose only that card with `CUDA_VISIBLE_DEVICES`.
2. Use the display name you want recorded for `NAME` (one name with no spaces, up to 40 characters). You can add up to 200 characters in `notes` by hand.
3. Review the row in `docs/community/benchmarks.json`, commit it and open a pull request. If the bench could not write the file, it prints the row and says where to paste it.

The row records `model` (`Qwen3.8-Flash-Next` or `Qwen4-35B-A3B`, the name the model's adapter reports for the pack, not its file name) and `kv`, the KV cache format the run used: the preset passes `--kv int8`.

You need enough free RAM that no expert is read from the SSD; the bench checks this and refuses to print a row otherwise.

Optional fields, recorded by `--community` before the engine starts (`qwada-bench --hardware` prints them alone):

- `cpu`: the processor and its physical core count, e.g. "AMD Ryzen 9 9950X, 16 cores".
- `ram_gbps`: host RAM read speed in GB/s, one thread per physical core streaming a 2 GiB buffer, best of several passes.
- per GPU, `pcie`: the link as the driver reports it, e.g. "5.0 x16": the maximum generation (the current one drops at idle) and the current width (the maximum width is the card's, not the slot's, so a slot shared between two cards reads x8).
- per GPU, `h2d_gbps`: pinned host-to-device copy speed in GB/s, best of several 256 MiB copies.

The bench writes the file in the house format. After a hand edit, run `python3 tools/check_benchmarks.py --fix docs/community/benchmarks.json`; it rewrites the file in the house format and validates it. CI runs the same checker without `--fix` and fails on any other format. A benchmark-only pull request skips the full build.
