// src/models/mistral5/kernels/vision_steps.cuh - the image encoder's steps behind a product, for the fused kernels and the others.
#pragma once

#include <cuda_runtime.h>

namespace qwada::models::mistral5 {

constexpr int kGateRun = 8;   // the gate|up matrix has this many gates, then their values, and so on

/// Turns (a, b), pair i of a head of hd values in row r, by the 2D rotary table of v_qkv_rope.
__device__ __forceinline__ void v_turn(int r, int gx, int i, int hd, float log2_theta, float& a, float& b) {
    const int quarter = hd / 4;
    const bool down = i < quarter;   // these pairs turn by the grid's row, the others by its column
    const int m = down ? 2 * i : 2 * (i - quarter) + 1;
    const float f = exp2f(-2.f * (float) m / (float) hd * log2_theta);
    float sn, cs;
    sincosf((down ? (float) (r / gx) : (float) (r % gx)) * f, &sn, &cs);
    const float u = a * cs - b * sn;
    b = a * sn + b * cs;
    a = u;
}

__device__ __forceinline__ float v_gated(float gate, float up) { return gate / (1.f + __expf(-gate)) * up; }

}  // namespace qwada::models::mistral5
