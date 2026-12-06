# Precision

[简体中文](../zh/precision/index.md)

**Adamant:** the Ada port's paths and their validation state are in [Ada execution and validation](ada.md),
which also lists the open Ampere (sm_86) work; the prompt path's block selection has its own page,
[Two-pass block scores](two-pass.md).
Adamant's own measurements are in the [README](../../README.md#measured-on-ada). The pages below describe upstream
Basalt on Blackwell; their setup and numbers are not Adamant results.

Each model has one page for what it computes in and what each rounding costs. The method is shared.

- [Qwen3.8-Flash-Next](qwen38-flash-next.md): stages, prefill, the measured costs, drafting and the lossy flags.
- [Qwen4-35B-A3B](qwen4-35b-a3b.md): what differs from Flash-Next: the pack's formats, the heads, drafting. Measured on Adamant.
- [How quality is measured](quality.md): the gate, the BF16 reference, greedy identity and reproduction commands.
