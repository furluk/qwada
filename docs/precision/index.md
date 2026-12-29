# Precision

[简体中文](../zh/precision/index.md)

**QwAda:** the Ada port's paths and their validation state are in [Ada execution and validation](ada.md),
which also lists the open Ampere (sm_86) work; the prompt path's block selection has its own page,
[Two-pass block scores](two-pass.md).
The Windows 11 development benchmarks are in [long-context prefill and decode](../benchmarks/long-context.md). The Flash-Next precision page
includes historical Basalt measurements on Blackwell. The Qwen4 precision page includes measurements from its Adamant bring-up.

Each model has one page for what it computes in and what each rounding costs. The method is shared.

- [Qwen3.8-Flash-Next](qwen38-flash-next.md): stages, prefill, the measured costs, drafting and the lossy flags.
- [Qwen4-35B-A3B](qwen4-35b-a3b.md) covers how the pack's formats, heads, and drafting differ from Flash-Next.
- [Mistral 5 Nano](mistral5-nano.md): its formats and its score against Basalt's reference.
- [Prompts read together](joint-reads.md): what waiting prompts share in one chunk, and its rounding.
- [How quality is measured](quality.md): the gate, the BF16 reference, greedy identity and reproduction commands.
