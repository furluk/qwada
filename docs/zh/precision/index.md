# 精度

[English](../../precision/index.md)

**QwAda：** 本移植的执行路径及其验证状态见 [Ada 的执行与验证](ada.md)，其中也列出 Ampere（sm_86）上未完成的工作。提示词路径的块选择见[两遍块评分](two-pass.md)。
[长上下文预填充与解码](../benchmarks/long-context.md) 记录了 Windows 11 上的开发基准测试。Flash-Next 精度页面包含 Basalt 在 Blackwell 上的历史测量，
Qwen4 精度页面包含该模型在 Adamant 中初次适配时的测量结果。

每个模型一页，说明它以什么精度计算、每种舍入要付出多少代价。方法是共用的。

- [Qwen3.8-Flash-Next](qwen38-flash-next.md)：各阶段、prefill、实测成本、起草与有损标志。
- [Qwen4-35B-A3B](qwen4-35b-a3b.md) 介绍模型包格式、输出头和起草机制与 Flash-Next 的区别。
- [Mistral 5 Nano](mistral5-nano.md)：各部分的格式，以及与 Basalt 参考基准比较的得分。
- [合并读取的提示词](joint-reads.md)：同时等待的提示词在一个块中共用什么，以及舍入的影响。
- [质量如何测量](quality.md)：门槛、BF16 参考基准、贪心一致性与复现命令。
