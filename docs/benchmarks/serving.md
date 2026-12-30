# Serving speed

[简体中文](../zh/benchmarks/serving.md)

The numbers behind the diagrams in the [README](../../README.md#measured-on-an-rtx-4090), measured through the API as a client sees them.
Each request behind the tables: [serving-data.csv](serving-data.csv).

## The PC

| | |
|---|---|
| GPU | GeForce RTX 4090 24 GB, **450 W** power limit, ECC off, VRAM overclocked to 23 Gbps (stock: 21), PCIe 4.0 x16. A second card drives the monitors |
| CPU | Ryzen 9 3950X (16 cores, AVX2, no AVX-512) |
| RAM | 4 x 32 GB DDR4-3200, two channels |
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
| 1K | 8,071 | 390 | 0.13 | 1.37 | 0.05 | 7,993 | 865 | 0.51 | 2.88 | 0.24 |
| 4K | 14,221 | 430 | 0.29 | 1.54 | 0.05 | 13,172 | 836 | 1.24 | 3.68 | 0.25 |
| 16K | 16,583 | 416 | 0.99 | 2.26 | 0.04 | 15,059 | 801 | 4.35 | 6.88 | 0.27 |
| 64K | 16,434 | 392 | 3.91 | 5.23 | 0.06 | 13,941 | 732 | 18.45 | 20.23 | 0.40 |
| 256K | 16,085 | 350 | 16.21 | 17.76 | 0.09 | 14,543 | 551 | 71.75 | 73.59 | 0.42 |
| 1M | 12,910 | 263 | 81.09 | 82.93 | 0.21 | 12,415 | 370 | 337 | 339 | 0.88 |

### Qwen3.8-Flash-Next, n-gram table on the SSD

| Context | Prefill (1) | Decode (1) | First (1) | Last (1) | Next (1) | Prefill (4) | Decode (4) | First (4) | Last (4) | Next (4) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | 1,124 | 144 | 0.88 | 4.23 | 0.34 | 1,105 | 187 | 3.55 | 14.32 | 1.48 |
| 4K | 2,771 | 161 | 1.46 | 4.72 | 0.34 | 2,359 | 180 | 6.87 | 17.36 | 1.62 |
| 16K | 6,369 | 152 | 2.56 | 5.75 | 0.32 | 5,712 | 173 | 11.44 | 21.62 | 1.69 |
| 64K | 8,050 | 151 | 7.98 | 11.58 | 0.36 | 7,050 | 162 | 36.46 | 44.02 | 1.55 |
| 256K | 8,534 | 136 | 30.56 | 34.23 | 0.38 | 7,495 | 119 | 139 | 144 | 1.90 |

### Qwen3.8-Flash-Next, n-gram table in pinned RAM

| Context | Prefill (1) | Decode (1) | First (1) | Last (1) | Next (1) | Prefill (4) | Decode (4) | First (4) | Last (4) | Next (4) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | 1,127 | 141 | 0.87 | 4.18 | 0.35 | 1,105 | 182 | 3.55 | 14.02 | 1.54 |
| 4K | 2,938 | 152 | 1.38 | 4.74 | 0.34 | 2,482 | 182 | 6.53 | 17.13 | 1.63 |
| 16K | 7,222 | 146 | 2.26 | 5.47 | 0.33 | 6,573 | 156 | 9.94 | 20.66 | 1.77 |
| 64K | 8,262 | 149 | 7.77 | 11.21 | 0.36 | 7,522 | 163 | 34.17 | 42.06 | 1.53 |
| 256K | 8,678 | 134 | 30.06 | 33.71 | 0.43 | 7,899 | 133 | 132 | 136 | 1.77 |

### Mistral 5 Nano

| Context | Prefill (1) | Decode (1) | First (1) | Last (1) | Next (1) | Prefill (4) | Decode (4) | First (4) | Last (4) | Next (4) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | 1,636 | 174 | 0.62 | 3.49 | 0.42 | 2,437 | 334 | 1.68 | 7.84 | 1.19 |
| 4K | 4,599 | 189 | 0.89 | 3.84 | 0.41 | 4,463 | 327 | 3.67 | 9.85 | 1.21 |
| 16K | 8,233 | 178 | 1.99 | 5.10 | 0.42 | 6,099 | 326 | 10.73 | 16.03 | 1.20 |
| 64K | 8,435 | 184 | 7.62 | 10.69 | 0.44 | 6,797 | 307 | 37.85 | 42.63 | 1.29 |
| 256K | 7,281 | 176 | 35.82 | 38.97 | 0.59 | 6,617 | 239 | 158 | 162 | 1.93 |
| 1M | 4,454 | 162 | 235 | 240 | 0.24 | 3,852 | 160 | 1,087 | 1,093 | 2.14 |

The longest chats take VRAM from the experts: four of 256K on Flash-Next or 1M on Mistral are written no faster than one.

## Kinds of text

Decode in tokens per second, with 16K tokens of context per request. Each run: [serving-kinds.csv](serving-kinds.csv).

| | Prose (1) | Code (1) | JSON (1) | Fixed pattern (1) | Prose (4) | Code (4) | JSON (4) | Fixed pattern (4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | 401 | 558 | 606 | 1,024 | 815 | 1,003 | 1,022 | 1,232 |
| Qwen3.8-Flash-Next | 153 | 176 | 154 | 238 | 184 | 154 | 164 | 191 |
| Mistral 5 Nano | 186 | 237 | 226 | 304 | 335 | 355 | 410 | 568 |

- **Prose:** Wikipedia text, then an essay about it. **Code:** files of Python's standard library, then a new module and unit tests.
- **JSON:** records with a title, author, tags and summary, then new ones on other subjects. **Fixed pattern:** the same context, then 200
  objects whose every value follows from a rule, such as `"value": id*7`.
- Decode is measured on the answer to the second message, without the thinking that Mistral always puts first. Medians of three. The kinds took
  turns, except the fixed pattern, which ran by itself.
- Reading speed changed little: with one request, Flash-Next read JSON 10 % faster than prose, the other two models within 1 %.

## Method

- **Settings:** [the tuned configuration](../../example_tuned_qwada_config.json) without `exclusive-cuda`, the disk cache and `short-read`. One request ran with
  `parallel` 1, four with `parallel` 4 and `slot-full-context`. `kv-ram-mib` was 12,672 on Flash-Next and 21,504 on Mistral, enough for four full
  contexts. With the n-gram table in RAM, four slots on Flash-Next had 6,336 and `conversation-cache-min-free-mib` 3,072 up to 64K;
  the 256K run had the full 12,672 and followed a restart of the PC, as it needs about 108 GiB of free RAM.
- **Prompts:** English Wikipedia text (WikiText-2), up to 4 % shorter than the context named, so that the reply fits. Each request starts at
  another place; the texts of the longest ones overlap. Temperature 0, the lowest reasoning effort.
- **Prefill** is the number of prompt tokens divided by the time to the last request's first token. **Decode** is measured on the next message,
  another 512 tokens, while all replies are being written.
- **Repetitions:** three up to 64K, two at 256K, one at 1M, and eleven for one request of 1K on Qwen4, where they vary most. Before each run, at
  least 40 s of requests warm up the GPU. Loading and warm-up are not included.
- **A prompt beside replies:** three replies of up to 3,000 tokens run for 5 s before a 64K prompt arrives. The diagram shows the run with the median
  time to the first token, of three. The first run on Mistral came right after the four chats of 1M tokens and took 61 s to the first token
  instead of 11 s, because they still held the VRAM. The engine now gives it back before such a read, which takes 14 s.
- **Pictures and videos:** JPEG pictures of random shapes, five of each size, and three generated one-minute videos (1080p, 30 fps, H.264), sent
  as `data:` URLs. The time includes the upload, decoding on the CPU, the vision encoder and the prompt. Mistral scales large pictures down.
