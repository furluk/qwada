// src/vision/gelu.cuh - the encoder's activation.
#pragma once

namespace qwada::vision {

__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
}

}  // namespace qwada::vision
