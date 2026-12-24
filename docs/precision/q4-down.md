# Qwen4 routed Q4_K down projection

[简体中文](../zh/precision/q4-down.md) · [Ada validation](ada.md)

Each 256-thread block computes 32 output rows with eight lanes per row.
For 512 inputs, the verification window bounds the number of entries
per expert. A bound of 2–4 selects a four-entry tile. Larger bounds
select an eight-entry tile for the whole launch, including small groups.
A single-token launch keeps the warp-per-row path. Incomplete output
blocks use the generic kernel.

In the wide variant the block stages Q8_1 activations and integer sums
while the lanes decode four Q4_K weight fragments each. They reuse the
fragments across the tile without a separate L2 prefetch. One lane
stores each destination. A barrier protects reuse of the tile across
both long groups and grid strides. The scale products, FP32 rounding
and XOR reduction order are unchanged.

## Validation

Development checks on an RTX 4090 at 450 W against `45819725`.
Run `native_grouped_parity --exclusive-cuda --iq4-gs` for the focused
check. It rotates packed inputs and destinations through every position
at widths 1–9 for 2,048 outputs. Results matched the reference kernel
bit for bit, including the previous build's hash `980b64e279eb08fc`.
A dequantized CPU dot accumulated in FP64 gave maximum absolute error
1.031060e−6, or 8.267175e−8 of the largest reference magnitude.
The 2,047-output fallback matched the corresponding rows and left the
unused tail untouched.

The full grouped suite includes mixed sizes through 11, nonzero offsets
and short grids. It passed along with `dec_moe_parity --kq` and the
Flash-Next `--glue-down` cases. Compute Sanitizer reported no errors in
memcheck or synccheck on the focused test and no hazards in racecheck
on the first wide launch.

## Kernel measurements

Development A/B on the RTX 4090 at 450 W. A Qwen4 DFlash2 trace with
prompts up to 1,039,867 tokens contained 7,520 layer plans. Only 848 of
110,605 groups exceeded four entries. At width eight, 120 of 160 plans
included such a group. These counts cover all routes before CPU/GPU
placement. The replay puts all sampled groups on the GPU.

The table compares medians of four runs per build in A/B/B/A/B/A/A/B
order. Each run uses 48 distinct layers, 20 warm-up pairs and 40 timed
pairs. Compare the second timing column of each build. The replay passes
the window width as the group bound, as in verification. Each mixed
case uses one trace sample. The shared case routes every token to the
same eight experts. L2 figures count read sectors in cold Nsight Compute
captures of the mixed case.

| Width | Groups | Mixed µs | Shared µs | Mixed L2 sectors |
|---:|---:|---:|---:|---:|
| 2 | 13 | 9.120 → 9.030 | 6.675 → 6.560 | 260,835 → 260,983 |
| 3 | 16 | 11.065 → 10.940 | 7.170 → 7.125 | 324,270 → 323,733 |
| 4 | 19 | 12.590 → 12.510 | 8.370 → 8.295 | 385,422 → 384,973 |
| 5 | 23 | 15.000 → 15.160 | 9.730 → 7.820 | 468,149 → 455,942 |
| 6 | 29 | 18.150 → 18.200 | 10.150 → 9.225 | 581,377 → 573,690 |
| 7 | 30 | 18.675 → 18.620 | 11.445 → 10.110 | 615,338 → 603,228 |
| 8 | 34 | 21.110 → 21.160 | 12.325 → 11.050 | 682,321 → 675,791 |

Reproduce the eight-token cases with the grouped benchmark.

```sh
native_grouped_parity --exclusive-cuda --bench --bench-phase 2 --bench-gu 23 --bench-down 12 --bench-h 2048 --bench-ff 512 --bench-t 8 --bench-gy 24 --bench-sizes 2,6,1,2,7,4,1,2,3,1,3,1,3,1,2,3,1,2,1,2,1,1,2,2,1,1,1,1,1,1,1,1,1,1
```

At width eight the mixed launch executed 7,929,856 → 7,463,936 warp
instructions and read 20.121 → 20.099 MB from DRAM. With all experts
shared, instructions fell 7,585,792 → 5,464,064, L2 reads fell
196,212 → 188,671 sectors and DRAM reads fell 4.785 → 4.764 MB.
A 16-lane prototype increased L2 reads by 20.4% in the shared case.

On sm_89 and sm_86 the narrow and wide variants use 62 and 60 registers
per thread respectively, 4 and 8 KiB of shared memory per block and no
spills. Only sm_89 was run. Parallel `nvcc --time` totals for
`iq_kernels.cu` were 118.56 s and 116.88 s respectively. The sm_89
`dec_moe.cu` build took 248.41 s.

## Verification

Development A/B on the RTX 4090 at 450 W, Qwen4 UD-IQ4_XS, exclusive
CUDA, RAM n-grams, full pinned expert mirror, 10,240 fixed GPU slots,
INT8 KV and 16 workers. Adaptive swaps, PCIe balancing, prompt and
conversation caches and suffix drafting were off.

All 368 output IDs matched across ten short greedy and six seeded
DFlash2 requests in Nsight Systems. The first 113 windows had matching
widths. Within that prefix, the 1,680 eight-token layer calls took
21.120 → 20.720 µs for down and 60.063 → 59.727 µs from the start
of gate/up through the end of the expert combine, both medians.

With a 49,152-token cap, each of DFlash2 and DMTP (minimum probability
0.99) reproduced all 768 greedy tokens from 12 prompts of 14,337–32,767
tokens. This checks the resident configuration. The near-million-token
trace above supplies group sizes only.

## End-to-end measurements

Development `qwada-bench` A/B on the RTX 4090 at 450 W. The context
cap was 32,768. Each drafter ran in A/B/B/A order with seed 47 and two
repetitions per run. The table gives medians of four samples per build.
All structured-output checksums passed. Verification time weights the median at each
width by its share of windows. Passes per second count windows, while tokens per
second count output tokens.

| Drafter | Task | Verify ms | ms/window | Tokens/window | Passes/s | Tokens/s | Change |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen4 DFlash2 | conv | 4.914 → 4.919 | 5.612 → 5.619 | 2.610 → 2.614 | 178.19 → 177.96 | 464.17 → 464.81 | +0.139% |
| Qwen4 DFlash2 | struct | 6.712 → 6.701 | 7.455 → 7.438 | 7.502 → 7.502 | 134.14 → 134.44 | 1,006.04 → 1,008.08 | +0.203% |
| Qwen4 DFlash2 | prose | 4.485 → 4.478 | 5.187 → 5.161 | 1.898 → 1.902 | 192.79 → 193.75 | 364.04 → 366.54 | +0.687% |
| Qwen4 DMTP | conv | 4.626 → 4.630 | 5.141 → 5.186 | 2.248 → 2.246 | 194.52 → 192.88 | 437.32 → 433.62 | -0.845% |
| Qwen4 DMTP | struct | 6.673 → 6.658 | 7.827 → 7.787 | 7.653 → 7.649 | 127.77 → 128.43 | 978.46 → 983.10 | +0.474% |
| Qwen4 DMTP | prose | 4.373 → 4.373 | 4.846 → 4.824 | 1.726 → 1.726 | 206.37 → 207.30 | 354.80 → 356.39 | +0.449% |

In structured output, windows of five or more tokens accounted for
about 98% of DFlash2 and 97% of DMTP windows. The median of each
run's eight-token verification times fell from 6.806 to 6.789 ms for
DFlash2 and from 6.800 to 6.786 ms for DMTP. Throughput ranges
overlapped on every task. The clearest benefit is lower L2 traffic
for wider launches with substantial expert reuse.

Fresh 16,384-token prompt reads used the same runs. This change only
targets grouped verification. Prefill timings serve as a control.

| Drafter | Prompt ms | Tokens/s |
|---|---:|---:|
| Qwen4 DFlash2 | 950.25 → 949.60 | 17,241.8 → 17,253.6 |
| Qwen4 DMTP | 997.50 → 998.55 | 16,425.1 → 16,407.8 |
