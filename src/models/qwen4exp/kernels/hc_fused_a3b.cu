// src/models/qwen4exp/kernels/hc_fused_a3b.cu - the fused hyper-connection read at Qwen4-35B-A3B's widths, a
// translation unit of its own so the two shapes' copies build side by side; hc_fused.cu's entry points call it.
#define Q4_NS q4_a3b
#define Q4_SHAPE basalt::models::qwen4exp::kA3b
#include "hc_fused_body.inc"
