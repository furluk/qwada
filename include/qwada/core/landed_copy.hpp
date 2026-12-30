// include/qwada/core/landed_copy.hpp - a plain copy whose bytes are in place when it returns.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace qwada::core {

/// cudaMemcpy may return before the bytes from pageable memory, or from the card itself, have landed, and kernels on
/// non-blocking streams do not wait for the stream it runs on. This waits.
inline cudaError_t landed_copy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind = cudaMemcpyHostToDevice) {
    const cudaError_t e = cudaMemcpy(dst, src, bytes, kind);
    return e != cudaSuccess ? e : cudaStreamSynchronize(cudaStreamLegacy);
}

}  // namespace qwada::core
