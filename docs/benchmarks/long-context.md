# Long-context prefill and decode

[简体中文](../zh/benchmarks/long-context.md)

Windows x64 Release development runs on one RTX 4090 at a **450 W** power limit, with a Ryzen 9 3950X and
128 GB of DDR4 RAM. The RTX 4090 was dedicated to inference with ECC disabled. A separate small GPU drove
the monitors, leaving the RTX 4090's full usable VRAM available for inference.

These runs served one request at a time, with the engine settings listed below. For the server with one and four requests, see
[serving speed](serving.md).

## Packs

- `Qwen3.8-FN-UD-IQ4_XS.basalt` was built from Unsloth's four UD-IQ4_XS GGUF shards. [Qwen3.8-Flash-Next UD-IQ4_XS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-IQ4_XS)
- `Qwen4-35B-A3B-UD-IQ4_XS-vl.basalt` was built from Unsloth's UD-IQ4_XS GGUF and BF16 vision projector, with BF16 tensors and the MTP drafter from Qwen's original checkpoint. [Qwen4-35B-A3B UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) · [Vision projector](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/mmproj-BF16.gguf) · [Qwen checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B)

## Settings

Both methods used these settings.

```text
--vram-reserve-mib -550 --exclusive-cuda --prefill auto
--conversation-cache-mib 8192 --conversation-cache-slots 4 --resident-experts
--prefill-cpu-share 0.45 --pool-workers 16 --pool-affinity auto
--adapt-every 1 --adapt-swaps 160 --adapt-decay 0.85
```

Both also used `--gpu 0 --kv int8 --spec 8 --ple-io ram --prompt-cache 0`, with elastic KV and automatic expert cache sizing.
Each row averages three measured repetitions in the same loaded process with expert-cache adaptation enabled.
Rates use the engine's prefill and decode timers. Warm-up and model loading are excluded.

## Direct engine timing

Each session warmed up with a 16,384-token prompt and 32 generated tokens. The GPU's SM clock
reached 2,730–2,745 MHz before the first timed request. The timed prompts repeated the model's `prefill.ids` body, each
followed by 128 greedy decode tokens with end-of-sequence stopping disabled (`--eos-ids 2147483647`).

| Model | Context limit | Prompt tokens | Prefill (s) | Prefill (tok/s) | Decode after long prompt (tok/s) |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next | 256K | 261,888 | 34.26 | 7,646 | 158.3 |
| Qwen4-35B-A3B | 256K | 261,888 | 18.53 | 14,131 | 279.4 |
| Qwen4-35B-A3B | 512K | 524,032 | 39.62 | 13,230 | 238.2 |
| Qwen4-35B-A3B | 1M | 1,048,320 | 89.06 | 11,782 | 150.3 |

## `qwada-bench`

The bench used `-t conv,struct,prose -r 4 --seed 1` and averaged repetitions 2–4 after the first
repetition warmed up the GPU. In table order, `-p` used `257722`, `257711`, `515714`, and `1031719` to match the actual long
prompt lengths above. The decode columns time the separate `conv`, `struct`, and `prose` fixture prompts at each configured
context limit.

| Model | Context limit | Prefill (tok/s) | Conv decode (tok/s) | Struct decode (tok/s) | Prose decode (tok/s) |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-Flash-Next | 256K | 7,512 | 109.0 | 203.6 | 114.0 |
| Qwen4-35B-A3B | 256K | 14,073 | 323.8 | 472.0 | 292.5 |
| Qwen4-35B-A3B | 512K | 13,148 | 295.1 | 429.6 | 259.0 |
| Qwen4-35B-A3B | 1M | 11,750 | 292.9 | 432.4 | 259.4 |
