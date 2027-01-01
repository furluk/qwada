# Serving speed

[简体中文](../zh/benchmarks/serving.md)

The numbers behind the diagrams in the [README](../../README.md#measured-on-an-rtx-4090), measured through the API as a client sees them.
Each measurement behind the tables: [serving-data.csv](serving-data.csv). `qwada speedtest` [measures the same on your PC](../speedtest.md).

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

Medians, for one request (1), and for four (4) and eight (8) sent at the same moment. *Prefill* and *decode* are tokens per second, for all requests together.
*First* and *last* are the seconds to the first and to the last token of a 512-token reply; of several requests, the latest counts.
*Next* is the first token of the next message in the same chats, again the latest.

### Qwen4-35B-A3B (DFlash2)

| Context | Prefill (1) | Prefill (4) | Prefill (8) | Decode (1) | Decode (4) | Decode (8) |
|---:|---:|---:|---:|---:|---:|---:|
| 1K | 9,376 | 8,789 | 8,263 | 423 | 854 | 1,036 |
| 4K | 15,377 | 13,282 | 11,828 | 405 | 836 | 815 |
| 16K | 16,546 | 15,212 | 14,812 | 402 | 810 | 804 |
| 64K | 16,519 | 13,870 | 13,474 | 392 | 741 | 721 |
| 256K | 16,134 | 14,606 | 14,382 | 344 | 555 | 579 |
| 1M | 12,936 | 12,463 | 11,073 | 271 | 380 | 189 |

| Context | First (1) | First (4) | First (8) | Last (1) | Last (4) | Last (8) | Next (1) | Next (4) | Next (8) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | 0.11 | 0.47 | 0.99 | 1.33 | 2.88 | 4.83 | 0.04 | 0.15 | 0.36 |
| 4K | 0.27 | 1.23 | 2.77 | 1.63 | 3.78 | 7.59 | 0.03 | 0.17 | 0.65 |
| 16K | 0.99 | 4.30 | 8.84 | 2.36 | 6.77 | 13.55 | 0.05 | 0.20 | 0.68 |
| 64K | 3.96 | 18.88 | 38.88 | 5.39 | 20.58 | 41.02 | 0.06 | 0.52 | 1.73 |
| 256K | 16.24 | 71.76 | 146 | 17.85 | 73.61 | 147 | 0.20 | 0.94 | 1.96 |
| 1M | 80.92 | 336 | 756 | 82.81 | 338 | 760 | 0.74 | 3.10 | 7.67 |

### Qwen3.8-Flash-Next, n-gram table on the SSD

| Context | Prefill (1) | Prefill (4) | Prefill (8) | Decode (1) | Decode (4) | Decode (8) |
|---:|---:|---:|---:|---:|---:|---:|
| 1K | 1,112 | 1,172 | 1,191 | 166 | 183 | 164 |
| 4K | 2,861 | 2,399 | 2,195 | 158 | 174 | 161 |
| 16K | 6,233 | 5,677 | 5,363 | 154 | 174 | 137 |
| 64K | 7,997 | 6,824 | 6,022 | 152 | 159 | 128 |
| 256K | 8,439 | 7,705 | 7,111 | 141 | 148 | 101 |

| Context | First (1) | First (4) | First (8) | Last (1) | Last (4) | Last (8) | Next (1) | Next (4) | Next (8) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | 0.88 | 3.36 | 6.58 | 4.20 | 13.46 | 29.60 | 0.32 | 1.42 | 5.43 |
| 4K | 1.42 | 6.76 | 14.77 | 4.64 | 16.88 | 37.49 | 0.31 | 1.55 | 6.03 |
| 16K | 2.62 | 11.51 | 24.36 | 5.82 | 22.11 | 47.80 | 0.30 | 1.63 | 6.28 |
| 64K | 8.19 | 38.37 | 86.97 | 11.57 | 44.82 | 96.74 | 0.33 | 1.51 | 7.24 |
| 256K | 30.91 | 135 | 293 | 34.47 | 140 | 299 | 0.37 | 1.72 | 8.61 |

### Qwen3.8-Flash-Next, n-gram table in pinned RAM

| Context | Prefill (1) | Prefill (4) | Decode (1) | Decode (4) |
|---:|---:|---:|---:|---:|
| 1K | 1,127 | 1,180 | 141 | 193 |
| 4K | 2,938 | 2,593 | 152 | 198 |
| 16K | 7,222 | 6,735 | 146 | 173 |
| 64K | 8,262 | 7,487 | 149 | 166 |
| 256K | 8,678 | 8,061 | 134 | 138 |

| Context | First (1) | First (4) | Last (1) | Last (4) | Next (1) | Next (4) |
|---:|---:|---:|---:|---:|---:|---:|
| 1K | 0.87 | 3.33 | 4.18 | 13.28 | 0.35 | 1.47 |
| 4K | 1.38 | 6.25 | 4.74 | 15.71 | 0.34 | 1.44 |
| 16K | 2.26 | 9.70 | 5.47 | 20.12 | 0.33 | 1.57 |
| 64K | 7.77 | 34.34 | 11.21 | 41.44 | 0.36 | 1.51 |
| 256K | 30.06 | 129 | 33.71 | 134 | 0.43 | 1.78 |

### Mistral 5 Nano

| Context | Prefill (1) | Prefill (4) | Prefill (8) | Decode (1) | Decode (4) | Decode (8) |
|---:|---:|---:|---:|---:|---:|---:|
| 1K | 1,909 | 2,458 | 3,799 | 175 | 339 | 426 |
| 4K | 4,466 | 4,409 | 4,462 | 190 | 331 | 415 |
| 16K | 8,235 | 6,179 | 4,834 | 179 | 334 | 394 |
| 64K | 8,451 | 6,868 | 6,132 | 180 | 305 | 347 |
| 256K | 7,288 | 6,577 | 6,383 | 173 | 237 | 236 |
| 1M | 4,458 | 3,849 | 2,294 | 156 | 180 | 93 |

| Context | First (1) | First (4) | First (8) | Last (1) | Last (4) | Last (8) | Next (1) | Next (4) | Next (8) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | 0.53 | 1.66 | 2.15 | 3.39 | 7.93 | 12.20 | 0.39 | 1.21 | 1.56 |
| 4K | 0.92 | 3.71 | 7.34 | 3.79 | 9.68 | 17.20 | 0.42 | 1.22 | 1.62 |
| 16K | 1.99 | 10.60 | 27.10 | 5.05 | 15.93 | 33.89 | 0.41 | 1.21 | 1.58 |
| 64K | 7.75 | 38.14 | 85.45 | 10.96 | 42.86 | 91.00 | 0.41 | 1.21 | 1.68 |
| 256K | 35.96 | 159 | 328 | 39.17 | 164 | 333 | 0.60 | 1.94 | 3.42 |
| 1M | 235 | 1,088 | 3,650 | 240 | 1,093 | 3,660 | 0.22 | 2.61 | 5.29 |

The longest chats take VRAM from the experts. Eight of 1M tokens are written more slowly in total than one, on Qwen4 and on Mistral, and so are
eight of 16K or more on Flash-Next.

## Kinds of text

Decode in tokens per second, with 16K tokens of context per request. Each run is in the same data file.

| | Prose (1) | Prose (4) | Prose (8) | Code (1) | Code (4) | Code (8) | JSON (1) | JSON (4) | JSON (8) | Fixed pattern (1) | Fixed pattern (4) | Fixed pattern (8) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | 402 | 810 | 804 | 606 | 1,077 | 767 | 732 | 1,165 | 804 | 1,023 | 1,215 | 804 |
| Qwen3.8-Flash-Next | 154 | 174 | 137 | 155 | 140 | 112 | 183 | 156 | 131 | 241 | 199 | 170 |
| Mistral 5 Nano | 179 | 334 | 394 | 225 | 341 | 420 | 229 | 396 | 475 | 305 | 586 | 642 |

- **Prose:** Wikipedia text, then an essay about it. **Code:** files of Python's standard library, then a new module and unit tests.
- **JSON:** records with a title, author, tags and summary, then new ones on other subjects. **Fixed pattern:** the same context, then 200
  objects whose every value follows from a rule, such as `"value": id*7`.
- For code and JSON, decode is measured on the answer to the second message, without the thinking that Mistral always puts first. Medians of three.
  One run of the fixed pattern with four requests on Qwen4 has no rate, because its replies hardly overlapped.

## Method

- **Settings:** [the tuned configuration](../../example_tuned_qwada_config.json), run by `qwada speedtest`, which leaves out the disk cache and
  changes what a number of requests needs. Qwen4 with eight requests had a context of 256K, and for 1M its n-gram table on the SSD and
  more than 116 GiB of free RAM. Mistral ran on version 0.8.0, which kept a second copy of some experts in RAM where it
  fit: not with eight chats of 1M.
- **Prompts:** English Wikipedia text (WikiText-2), up to 4 % shorter than the context named, so that the reply fits. Each request starts at
  another place; the texts of the longest ones overlap. Temperature 0, the lowest reasoning effort.
- **Prefill** is the number of prompt tokens divided by the time to the last request's first token. **Decode** is measured on the next message,
  another 512 tokens, or 1,200 of code and JSON, while all replies are being written.
- **The next message** has 34 new tokens. On Qwen4 that is just over `short-read`, up to which a message is read faster. In a chat of 1M tokens,
  a shorter message has its first token after about 0.1 s.
- **Repetitions:** three up to 64K, two at 256K, one at 1M. Before the first of them, 40 s of requests warm up the GPU. Loading and warm-up are not included.
- **The n-gram table in RAM, a prompt beside replies, pictures and videos** were measured by a script of their own, without `exclusive-cuda` and
  with a `short-read` of 32. Four chats of 256K with the table in RAM need about 108 GiB of free RAM.
- **A prompt beside replies:** three replies of up to 3,000 tokens run for 5 s before a 64K prompt arrives. The diagram shows the run with the median
  time to the first token, of three. The first run on Mistral came right after the four chats of 1M tokens and took 61 s to the first token
  instead of 11 s, because they still held the VRAM. The engine now gives it back before such a read, which takes 14 s.
- **Pictures and videos:** JPEG pictures of random shapes, five of each size, and three generated one-minute videos (1080p, 30 fps, H.264), sent
  as `data:` URLs. The time includes the upload, decoding on the CPU, the vision encoder and the prompt. Mistral scales large pictures down.
