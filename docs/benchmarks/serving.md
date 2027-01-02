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
| 1K | 9,143 | 8,796 | 8,353 | 427 | 827 | 1,036 |
| 4K | 14,834 | 13,346 | 12,084 | 394 | 836 | 818 |
| 16K | 16,405 | 15,129 | 14,671 | 382 | 817 | 802 |
| 64K | 16,455 | 13,988 | 13,378 | 402 | 720 | 724 |
| 256K | 16,086 | 14,597 | 14,333 | 374 | 555 | 585 |
| 1M | 12,926 | 12,473 | 11,071 | 285 | 395 | 186 |

| Context | First (1) | First (4) | First (8) | Last (1) | Last (4) | Last (8) | Next (1) | Next (4) | Next (8) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | 0.11 | 0.47 | 0.98 | 1.24 | 2.82 | 4.87 | 0.04 | 0.15 | 0.36 |
| 4K | 0.28 | 1.23 | 2.71 | 1.61 | 3.68 | 7.43 | 0.03 | 0.16 | 0.64 |
| 16K | 1.00 | 4.33 | 8.93 | 2.33 | 6.83 | 13.70 | 0.04 | 0.20 | 0.66 |
| 64K | 3.98 | 18.73 | 39.16 | 5.32 | 20.33 | 41.17 | 0.05 | 0.38 | 0.85 |
| 256K | 16.29 | 71.79 | 146 | 17.78 | 73.54 | 148 | 0.09 | 0.58 | 1.40 |
| 1M | 80.98 | 336 | 756 | 82.86 | 338 | 760 | 0.18 | 1.58 | 3.21 |

### Qwen3.8-Flash-Next, n-gram table on the SSD

| Context | Prefill (1) | Prefill (4) | Prefill (8) | Decode (1) | Decode (4) | Decode (8) |
|---:|---:|---:|---:|---:|---:|---:|
| 1K | 1,130 | 1,210 | 1,225 | 159 | 202 | 166 |
| 4K | 2,913 | 2,472 | 2,226 | 155 | 184 | 165 |
| 16K | 6,242 | 5,640 | 5,433 | 155 | 192 | 141 |
| 64K | 8,050 | 6,912 | 5,895 | 150 | 172 | 132 |
| 256K | 8,444 | 7,809 | 7,119 | 141 | 141 | 97 |

| Context | First (1) | First (4) | First (8) | Last (1) | Last (4) | Last (8) | Next (1) | Next (4) | Next (8) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | 0.87 | 3.25 | 6.40 | 4.08 | 13.16 | 29.04 | 0.28 | 1.47 | 5.39 |
| 4K | 1.39 | 6.56 | 14.56 | 4.72 | 16.32 | 36.00 | 0.29 | 1.40 | 5.57 |
| 16K | 2.62 | 11.59 | 24.05 | 5.81 | 21.16 | 47.00 | 0.30 | 1.51 | 5.85 |
| 64K | 8.13 | 37.89 | 88.84 | 11.50 | 43.70 | 98.90 | 0.30 | 1.53 | 6.95 |
| 256K | 30.89 | 134 | 293 | 34.72 | 138 | 299 | 0.37 | 1.58 | 8.67 |

### Qwen3.8-Flash-Next, n-gram table in pinned RAM

| Context | Prefill (1) | Prefill (4) | Decode (1) | Decode (4) |
|---:|---:|---:|---:|---:|
| 1K | 1,181 | 1,203 | 155 | 197 |
| 4K | 3,056 | 2,600 | 161 | 203 |
| 16K | 7,218 | 6,807 | 155 | 182 |
| 64K | 8,209 | 7,588 | 151 | 178 |
| 256K | 8,534 | 8,103 | 137 | 146 |

| Context | First (1) | First (4) | Last (1) | Last (4) | Next (1) | Next (4) |
|---:|---:|---:|---:|---:|---:|---:|
| 1K | 0.83 | 3.26 | 4.08 | 13.01 | 0.30 | 1.33 |
| 4K | 1.32 | 6.23 | 4.43 | 15.55 | 0.29 | 1.41 |
| 16K | 2.26 | 9.60 | 5.36 | 19.07 | 0.30 | 1.51 |
| 64K | 7.83 | 33.88 | 11.12 | 40.63 | 0.31 | 1.42 |
| 256K | 30.56 | 129 | 33.98 | 133 | 0.34 | 1.64 |

### Mistral 5 Nano

| Context | Prefill (1) | Prefill (4) | Prefill (8) | Decode (1) | Decode (4) | Decode (8) |
|---:|---:|---:|---:|---:|---:|---:|
| 1K | 1,958 | 2,640 | 4,010 | 190 | 372 | 450 |
| 4K | 4,685 | 4,638 | 4,873 | 192 | 355 | 443 |
| 16K | 9,862 | 7,043 | 5,360 | 194 | 360 | 396 |
| 64K | 10,250 | 8,075 | 6,898 | 188 | 317 | 354 |
| 256K | 9,580 | 8,377 | 8,109 | 172 | 272 | 246 |
| 1M | 7,592 | 7,265 | 6,235 | 175 | 180 | 143 |

| Context | First (1) | First (4) | First (8) | Last (1) | Last (4) | Last (8) | Next (1) | Next (4) | Next (8) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | 0.52 | 1.55 | 2.04 | 3.34 | 7.31 | 11.52 | 0.37 | 1.17 | 1.50 |
| 4K | 0.87 | 3.53 | 6.72 | 3.78 | 9.26 | 15.60 | 0.36 | 1.14 | 1.50 |
| 16K | 1.66 | 9.29 | 24.44 | 4.52 | 14.37 | 31.14 | 0.40 | 1.12 | 1.51 |
| 64K | 6.39 | 32.44 | 75.95 | 9.25 | 37.25 | 81.30 | 0.42 | 1.18 | 1.70 |
| 256K | 27.35 | 125 | 258 | 30.27 | 129 | 263 | 0.53 | 1.80 | 3.24 |
| 1M | 138 | 576 | 1,343 | 142 | 582 | 1,349 | 0.68 | 2.21 | 7.87 |

The longest chats take VRAM from the experts. Eight of 1M tokens are written more slowly in total than one, on Qwen4 and on Mistral, and so are
eight of 16K or more on Flash-Next. With eight of 1M on Qwen4, the RAM was too full for the idle chats' index keys, so they stayed in VRAM:
the last one was read at 8,200 tokens per second, the others at up to 12,500.

## Kinds of text

Decode in tokens per second, with 16K tokens of context per request. Each run is in the same data file.

| | Prose (1) | Prose (4) | Prose (8) | Code (1) | Code (4) | Code (8) | JSON (1) | JSON (4) | JSON (8) | Fixed pattern (1) | Fixed pattern (4) | Fixed pattern (8) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | 382 | 817 | 802 | 608 | 1,068 | 786 | 735 | 1,162 | 822 | 1,026 | 1,240 | 799 |
| Qwen3.8-Flash-Next | 155 | 192 | 141 | 166 | 147 | 122 | 179 | 164 | 139 | 248 | 211 | 176 |
| Mistral 5 Nano | 194 | 360 | 396 | 252 | 372 | 409 | 238 | 433 | 495 | 317 | 619 | 729 |

- **Prose:** Wikipedia text, then an essay about it. **Code:** files of Python's standard library, then a new module and unit tests.
- **JSON:** records with a title, author, tags and summary, then new ones on other subjects. **Fixed pattern:** the same context, then 200
  objects whose every value follows from a rule, such as `"value": id*7`.
- For code and JSON, decode is measured on the answer to the second message, without the thinking that Mistral always puts first. Medians of three.

## Method

- **Settings:** QwAda 0.9.0 with [the tuned configuration](../../example_tuned_qwada_config.json), run by `qwada speedtest`, which leaves out
  the disk cache and changes what a number of requests needs. Qwen4 with eight requests had a context of 256K, and for 1M its n-gram table on
  the SSD.
- **RAM:** eight chats of 1M on Qwen4 started with 119 GiB free. For them, and for Flash-Next with four requests and the table in RAM,
  `conversation-cache-min-free-mib` was 2560 instead of 6144.
- **Prompts:** English Wikipedia text (WikiText-2), up to 4 % shorter than the context named, so that the reply fits. Each request starts at
  another place; the texts of the longest ones overlap. Temperature 0, the lowest reasoning effort.
- **Prefill** is the number of prompt tokens divided by the time to the last request's first token. **Decode** is measured on the next message,
  another 512 tokens, or 1,200 of code and JSON, while all replies are being written.
- **The next message** has 34 new tokens. On Qwen4 that is just over `short-read`, up to which a message is read faster. On Mistral, the
  reply before it is read again with it.
- **Repetitions:** three up to 64K, two at 256K, one at 1M. Before the first of them, 40 s of requests warm up the GPU. Loading and warm-up are not included.
- **The n-gram table in RAM, a prompt beside replies, pictures and videos** were measured by a script of their own, without `exclusive-cuda`.
  Four requests with the table in RAM had a `short-read` of 32, and with the configuration's 6 GiB kept free, 256K each needs about 108 GiB of free RAM.
- **A prompt beside replies:** three replies of up to 3,000 tokens run for 5 s before a 64K prompt arrives. The diagram shows the run with the median
  time to the first token, of three.
- **Pictures and videos:** JPEG pictures of random shapes, five of each size, and three generated one-minute videos (1080p, 30 fps, H.264), sent
  as `data:` URLs. The time includes the upload, decoding on the CPU, the vision encoder and the prompt. Mistral scales large pictures down.
