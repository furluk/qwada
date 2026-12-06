# Models

[简体中文](../zh/models/index.md)

A model is one `.basalt` file. Both models use the same engine adapter. The server uses the pack's chat template
to select its chat dialect. Several entries can share one address. [Models and the router](../configuration/models.md)

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
| --- | --- | --- |
| Architecture id | `qwen4exp` | `qwen4exp` |
| Packs used for the QwAda benchmarks | `Qwen3.8-FN-UD-IQ4_XS.basalt` from the [Basalt pack repository](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | `Qwen4-35B-A3B-UD-IQ4_XS-vl.basalt`, built from Unsloth's GGUF and Qwen checkpoint tensors ([model file](../model-file.md#qwen4-35b-a3b-pack)) |
| Layers, experts | 48 (36 GDN, 12 QSA); 512 per layer, top-10 | 40 (30 GDN, 10 QSA); 256 per layer, top-8 |
| Context | default 8,192; `--max-context` sets it | default 8,192; `--max-context` sets it |
| Drafting | MTP drafter in the pack, on; `--spec` default 8 | MTP drafter in the pack, on; `--spec` default 8 |
| Chat, tools, thinking | yes; `<tool_call>` tools | yes; `<tool_call>` tools; prompts from Qwen's own chat encoder |
| Reasoning effort | `none`, `low`, `medium`, `high`, `max` (`high` = `max`); a number is refused | `none`, `low`, `medium`, `high`, `max` (`medium` = `high`); a number is refused |
| Images | `--vision dynamic`, a GPU number or `cpu` | `--vision dynamic`, a GPU number or `cpu` |
| Video input | not implemented | not implemented |
| `--kv` | fp16 (default), int8, q4_0, k8v4 | fp16 (default), int8, q4_0, k8v4 |
| Cards | main card plus up to three expert-tier cards | main card; expert-tier cards untested |
| Layer split | yes, matched cards, priced at start | untested |
| Parallel slots | yes; each slot drafts | yes; each slot drafts |
| Lossy flags | `--relaxed-drafting`, `--route-prior`, `--route-tail-skip` (off) | the same flags (off), untested |
| Idle sleep, wake | yes (Linux) | untested |
| `qwada-bench --quality` | yes | yes |
| Guide | [guide](qwen38-flash-next.md) | [guide](qwen4-35b-a3b.md) |
| Precision | [precision](../precision/qwen38-flash-next.md) | [precision](../precision/qwen4-35b-a3b.md) |

The table describes engine capabilities. The maintainer's inference tests used one RTX 4090 on Windows 11. Multi-GPU and native Linux test coverage is described separately. [Platform guide](../platforms.md)

The adapter registry in `src/models/builtin.cpp` is the list of architectures the engine can run; a model's own code lives in
`src/models/<model>` ([adding a model](../adding-a-model.md)).
