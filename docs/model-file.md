# `.basalt` model file

[简体中文](zh/model-file.md)

A model is one file. It holds everything the engine, the server and the vision sidecar load: the weights, the
tokenizer and chat template, the MTP drafter, the 8-bit hyper-connection copies, the vision projector, and the GGUF
metadata with the default sampling. It carries nothing that is engine policy: no flags (those come from `--config` or
the command line) and no expert profile (the engine's own).

- **Layout:** a 64 KiB header (magic `BASALTMF`, version 2, up to 511 named sections with offset, size and SHA-256), then sections aligned
  to 2 MiB. Authoritative: [model_format.hpp](../include/qwada/core/model_format.hpp).
- **Versions:** the engine reads version 2 only. Version 1 files convert with
  [tools/migrations/qwada_v1_to_v2.py](../tools/migrations/README.md), without a download. What changed:
  [file format changes](basalt-file-changelog.md).

## Build a pack from a GGUF

```sh
python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --mmproj MMPROJ.gguf --out MODEL.basalt \
    [--mtp-source DIR [--mtp-dense FILE]] [--draft-vocab FILE] [--form-source DIR] [--compat-bf16] [--name NAME]
```

`--help` describes every input. `--compat-bf16` converts GGUF projections stored as BF16 in another type. A pack built this way
without the official tuned drafter is slower than the official file.

A GGUF from llama.cpp's converter may hold a merged weight (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`):
each is split back into its two tensors. Draft (nextn) layers it counts in `block_count` are left out.

A single file cut out of a split download keeps that download's `split.count` and `split.tensors.count`, which describe
the model it came from rather than the file. It opens as a whole model when every tensor it declares lies inside it,
and is refused as cut short otherwise; the shards of a split model are still checked against those keys.

## Packs

- `dense`: F32 and BF16 tensors. `gguf`: quantized non-expert tensors. `experts`: routed experts per layer.
- `engram`: the n-gram table, aligned to 2 MiB. Row width and storage format come from the pack's metadata.
- `vision/mmproj`: present only when built with `--mmproj`; the engine and `qwada-vision --model FILE.basalt` read it in place.

## Qwen4-35B-A3B pack

The GGUF holds the hyper-connection matrices and the GDN alpha and beta rows quantized; the engine reads them in BF16.
`mtp_fetch.py --part form` range-reads the checkpoint's BF16 originals (about 0.8 GB, at a pinned commit), and
`--form-source` takes each one only where the GGUF's values agree with it within their quantization. The drafter comes
from the same checkpoint (`--part mtp`, about 1.7 GB), not from the GGUF's draft layer; `--mtp-source` packs it with
the model's draft vocabulary ([qwen4-mtp.txt](../data/draft-vocab/qwen4-mtp.txt)):

```sh
python3 tools/convert/mtp_fetch.py fetch --model qwen4-35b-a3b --part form --out qwen4-form
python3 tools/convert/mtp_fetch.py fetch --model qwen4-35b-a3b --part mtp --out qwen4-mtp
python3 tools/convert/convert.py --gguf Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mmproj mmproj-BF16.gguf \
    --form-source qwen4-form --mtp-source qwen4-mtp --out Qwen4-35B-A3B-UD-IQ4_XS-vl.basalt
```

`mmproj-BF16.gguf` is the vision projector from the same GGUF download. The pack carries the Apache License 2.0.

## Flash-Next NVFP4 pack

The official file is NVIDIA's checkpoint ([nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4),
revision `fc694b54`) with dense projections as Q6_K. The converter reads the safetensors directly: experts move bit for bit, dense
tensors are quantized once from BF16.

```sh
hf download nvidia/Qwen3.8-Flash-Next-NVFP4 --revision fc694b54 --local-dir nvidia

# 6-bit dense (the official file)
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-UD-Q4_K_XL.basalt --checkpoint nvidia \
    --out Qwen3.8-FN-NVIDIA-NVFP4.basalt --name "Qwen3.8-Flash-Next NVIDIA-NVFP4"

# 8-bit dense variant
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-UD-Q4_K_XL.basalt --checkpoint nvidia --dense-q8-0 \
    --out Qwen3.8-FN-NVIDIA-NVFP4-Q8.basalt --name "Qwen3.8-Flash-Next NVIDIA-NVFP4"
```

`--mtp-dense FILE` (the `mtp/dense` bytes of an official NVFP4, UD-IQ1_M, UD-IQ2_XS or UD-IQ3_XXS pack) swaps in a tuned drafter layer; the converter
records it in `meta.mtp.dense`. Output is about 122 GiB (123 GiB for the 8-bit variant). The base's vocabulary must be NVIDIA's.
