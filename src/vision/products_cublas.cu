// src/vision/products_cublas.cu - see products.hpp.
#include "products.hpp"

#include "gelu.cuh"

namespace qwada::vision {
namespace {
constexpr int E = 1152, D = 72;

__global__ void gelu_k(const float* g, const float* bias, __nv_bfloat16* y, size_t total, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = __float2bfloat16_rn(gelu_tanh(g[i] + bias[i % cols]));
}
__global__ void residual_k(const float* g, const float* bias, float* y, size_t total, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] += g[i] + bias[i % cols];
}
__global__ void plain_k(const float* g, const float* bias, float* y, size_t total, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = g[i] + bias[i % cols];
}

// one block a token: the 16 x 2 x 36 rotary pairs of q and k, then v
__global__ void qkv_k(const float* g, const float* bias, const float* rope, __half* q, __half* k, __half* v, int n, int first) {
    const size_t t = first + blockIdx.x;
    const float* r = g + (size_t) blockIdx.x * 3 * E;
    for (int p = threadIdx.x; p < 3 * E; p += blockDim.x) {
        const int part = p / E, head = p % E / D, c = qkv_column(p) % D, j = c % (D / 2);
        float x = r[p] + bias[p];
        if (part < 2) {
            const int o = p ^ 4;   // the pair's other half
            const float y = r[o] + bias[o], cs = rope[(t * (D / 2) + j) * 2], sn = rope[(t * (D / 2) + j) * 2 + 1];
            x = c < D / 2 ? x * cs - y * sn : y * sn + x * cs;
        }
        (part == 0 ? q : part == 1 ? k : v)[((size_t) head * n + t) * D + c] = __float2half_rn(x);
    }
}

// scratch[rows][cols] = x . w^T
bool product(const Products& p, const __nv_bfloat16* x, const __nv_bfloat16* w, int rows, int cols, int k) {
    const float one = 1.f, zero = 0.f;
    return cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, cols, rows, k, &one, w, CUDA_R_16BF, k, x, CUDA_R_16BF, k, &zero, p.scratch,
                        CUDA_R_32F, cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
}
unsigned blocks(size_t total) { return (unsigned) ((total + 255) / 256); }
}  // namespace

size_t Products::scratch_bytes(size_t rows) { return rows * 4 * E * sizeof(float); }

bool Products::qkv(const __nv_bfloat16* x, const __nv_bfloat16* w, const float* bias, const float* rope, __half* q, __half* k,
                   __half* v, int n, int first, int rows) const {
    if (!product(*this, x, w, rows, 3 * E, E)) return false;
    qkv_k<<<rows, 256, 0, stream>>>(scratch, bias, rope, q, k, v, n, first);
    return cudaGetLastError() == cudaSuccess;
}
bool Products::gelu(const __nv_bfloat16* x, const __nv_bfloat16* w, const float* bias, __nv_bfloat16* y, int rows, int cols, int k) const {
    if (!product(*this, x, w, rows, cols, k)) return false;
    gelu_k<<<blocks((size_t) rows * cols), 256, 0, stream>>>(scratch, bias, y, (size_t) rows * cols, cols);
    return cudaGetLastError() == cudaSuccess;
}
bool Products::residual(const __nv_bfloat16* x, const __nv_bfloat16* w, const float* bias, float* y, int rows, int cols, int k) const {
    if (!product(*this, x, w, rows, cols, k)) return false;
    residual_k<<<blocks((size_t) rows * cols), 256, 0, stream>>>(scratch, bias, y, (size_t) rows * cols, cols);
    return cudaGetLastError() == cudaSuccess;
}
bool Products::plain(const __nv_bfloat16* x, const __nv_bfloat16* w, const float* bias, float* y, int rows, int cols, int k) const {
    if (!product(*this, x, w, rows, cols, k)) return false;
    plain_k<<<blocks((size_t) rows * cols), 256, 0, stream>>>(scratch, bias, y, (size_t) rows * cols, cols);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace qwada::vision
