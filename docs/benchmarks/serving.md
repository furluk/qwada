# Serving speed

[简体中文](../zh/benchmarks/serving.md)

The numbers behind the diagrams in the [README](../../README.md#measured-on-an-rtx-4090), measured through the API as a client sees them.
Each request behind the tables: [serving-data.csv](serving-data.csv).

## The PC

| | |
|---|---|
| GPU | GeForce RTX 4090 24 GB, **450 W** power limit, ECC off, VRAM overclocked to 23 Gbps (stock: 21), PCIe 4.0 x16. A second card drives the monitors |
| CPU | Ryzen 9 3950X (16 cores, AVX2) |
| RAM | 4 x 32 GB DDR4-3200 |
| SSD | NVMe on PCIe 3.0 x4 |
| OS | Windows 11 x64 |

## Formats

| | Qwen4-35B-A3B | Qwen3.8-Flash-Next | Mistral 5 Nano |
|---|---|---|---|
| Quantization | UD-IQ4_XS, from Unsloth's GGUF | UD-IQ4_XS, from Unsloth's GGUF | MXFP4, as released |
| Experts, gate and up | IQ4_XS | IQ3_XXS, IQ4_XS or IQ2_S by layer | MXFP4 (no gate) |
| Experts, down | Q4_K | Q5_0, IQ4_NL or Q2_0 by layer | MXFP4 |
| Bits per expert weight, on average | 4.33 | 4.00 | 4.25 |
| Attention and shared experts | Q5_K and Q8_0 | Q6_K and Q8_0 | MXFP8 |
| N-gram table | IQ4_NL | IQ4_NL | none |
| KV cache | **int8** | **int8** | **int8** |

Rounding and quality, model by model: [precision](../precision/index.md).

## Results

Medians, for one request (1) and four sent at the same moment (4). *Prefill* and *decode* are tokens per second, for all requests together.
*First* and *last* are the seconds to the first and to the last token of a 512-token reply; of four requests, the latest counts.
*Next* is the first token of the next message in the same chats, again the latest of four.

### Qwen4-35B-A3B (DFlash2)

| Context | Prefill (1) | Decode (1) | First (1) | Last (1) | Next (1) | Prefill (4) | Decode (4) | First (4) | Last (4) | Next (4) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | 9,177 | 400 | 0.11 | 1.28 | 0.04 | 8,086 | 837 | 0.51 | 2.96 | 0.27 |
| 4K | 13,885 | 427 | 0.29 | 1.59 | 0.05 | 6,963 | 832 | 2.35 | 4.79 | 0.25 |
| 16K | 16,545 | 379 | 0.99 | 2.39 | 0.05 | 11,989 | 814 | 5.46 | 8.00 | 0.26 |
| 64K | 16,211 | 397 | 3.97 | 5.39 | 0.05 | 13,667 | 726 | 18.82 | 20.63 | 0.42 |
| 256K | 15,998 | 359 | 16.31 | 17.86 | 0.07 | 14,399 | 546 | 72.45 | 74.30 | 0.40 |
| 1M | 12,572 | 285 | 83.29 | 85.23 | 0.18 | 12,123 | 352 | 345 | 348 | 0.95 |

### Qwen3.8-Flash-Next, n-gram table on the SSD

| Context | Prefill (1) | Decode (1) | First (1) | Last (1) | Next (1) | Prefill (4) | Decode (4) | First (4) | Last (4) | Next (4) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | 1,023 | 146 | 0.96 | 4.46 | 0.35 | 1,079 | 180 | 3.64 | 14.29 | 1.61 |
| 4K | 2,695 | 156 | 1.50 | 5.00 | 0.36 | 2,283 | 168 | 7.10 | 17.13 | 1.61 |
| 16K | 6,100 | 152 | 2.67 | 5.98 | 0.37 | 5,571 | 167 | 11.73 | 22.35 | 1.71 |
| 64K | 7,906 | 143 | 8.13 | 11.64 | 0.36 | 6,992 | 164 | 36.74 | 44.74 | 1.60 |
| 256K | 8,332 | 143 | 31.30 | 35.10 | 0.41 | 7,404 | 125 | 141 | 145 | 1.81 |

### Qwen3.8-Flash-Next, n-gram table in pinned RAM

| Context | Prefill (1) | Decode (1) | First (1) | Last (1) | Next (1) |
|---:|---:|---:|---:|---:|---:|
| 1K | 1,065 | 149 | 0.92 | 4.17 | 0.34 |
| 4K | 2,941 | 162 | 1.38 | 4.76 | 0.35 |
| 16K | 7,362 | 155 | 2.22 | 5.45 | 0.36 |
| 64K | 8,463 | 144 | 7.60 | 10.92 | 0.35 |
| 256K | 8,635 | 145 | 30.20 | 33.86 | 0.38 |

### Mistral 5 Nano

| Context | Prefill (1) | Decode (1) | First (1) | Last (1) | Next (1) | Prefill (4) | Decode (4) | First (4) | Last (4) | Next (4) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | 1,585 | 181 | 0.64 | 3.72 | 0.41 | 2,436 | 325 | 1.68 | 8.23 | 1.28 |
| 4K | 4,462 | 174 | 0.92 | 3.79 | 0.43 | 4,456 | 324 | 3.67 | 9.80 | 1.17 |
| 16K | 8,190 | 179 | 2.00 | 4.99 | 0.41 | 6,185 | 312 | 10.59 | 16.11 | 1.25 |
| 64K | 8,415 | 172 | 7.64 | 10.75 | 0.44 | 6,860 | 299 | 37.49 | 42.34 | 1.34 |
| 256K | 7,272 | 166 | 35.87 | 39.02 | 0.58 | 6,614 | 252 | 158 | 162 | 1.95 |
| 1M | 4,450 | 134 | 235 | 240 | 0.23 | 2,232 | 183 | 1876 | 1881 | 2.03 |

On Mistral, chats of 1M tokens hold so much VRAM that little is left to read the next prompt with, so four of them are read at half speed.

## Kinds of text

Decode in tokens per second, with 16K tokens of context per request. Each run: [serving-kinds.csv](serving-kinds.csv).

| | Prose (1) | Code (1) | JSON (1) | Fixed pattern (1) | Prose (4) | Code (4) | JSON (4) | Fixed pattern (4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | 413 | 577 | 617 | 1,014 | 817 | 976 | 1,026 | 1,233 |
| Qwen3.8-Flash-Next | 143 | 163 | 145 | 237 | 170 | 159 | 162 | 188 |
| Mistral 5 Nano | 184 | 219 | 223 | 290 | 336 | 338 | 389 | 621 |

- **Prose:** Wikipedia text, then an essay about it. **Code:** files of Python's standard library, then a new module and unit tests.
- **JSON:** records with a title, author, tags and summary, then new ones on other subjects. **Fixed pattern:** the same context, then 200
  objects whose every value follows from a rule, such as `"value": id*7`.
- Decode is measured on the answer to the second message, without the thinking that Mistral always puts first. Medians of three. The kinds took
  turns, except the fixed pattern, which ran by itself. In a run of JSON alone, Flash-Next wrote 162 tokens per second instead of 145, probably
  because the experts on the GPU could settle.
- Reading speed changed little: with one request, Flash-Next read JSON 13 % faster than prose, the other two models within 4 %.

## Method

- **Settings:** [the tuned configuration](../../example_tuned_qwada_config.json) without `exclusive-cuda`, `prefill_hybrid_max` and the disk cache. One request ran with
  `parallel` 1, four with `parallel` 4 and `slot-full-context`. `kv-ram-mib` was 12,672 on Flash-Next and 21,504 on Mistral, enough for four full
  contexts.
- **Prompts:** English Wikipedia text (WikiText-2), up to 4 % shorter than the context named, so that the reply fits. Each request starts at
  another place; the texts of the longest ones overlap. Temperature 0, the lowest reasoning effort.
- **Prefill** is the number of prompt tokens divided by the time to the last request's first token. **Decode** is measured on the next message,
  another 512 tokens, while all replies are being written.
- **Repetitions:** three up to 64K, two at 256K, one at 1M. Loading and warm-up are not included.
- **A prompt beside replies:** three replies of up to 3,000 tokens run for 5 s before a 64K prompt arrives. The diagram shows the run with the median
  time to the first token, of three. The first run on Mistral came right after the four chats of 1M tokens and took 62 s to the first token
  instead of 11 s, because they still held the VRAM.
- **Pictures and videos:** JPEG pictures of random shapes, five of each size, and three generated one-minute videos (1080p, 30 fps, H.264), sent
  as `data:` URLs. The time includes the upload, decoding on the CPU, the vision encoder and the prompt. Mistral scales large pictures down.
